import contextlib
import copy
import math
import os
import warnings

from rl_games.common import vecenv

from rl_games.algos_torch.moving_mean_std import GeneralizedMovingStats
from rl_games.algos_torch.self_play_manager import SelfPlayManager
from rl_games.algos_torch import optimizers, torch_ext
from rl_games.common import schedulers
from rl_games.common.config_counts import config_count
from rl_games.common.experience import ExperienceBuffer
from rl_games.common.interval_summary_writer import IntervalSummaryWriter
from rl_games.common.diagnostics import DefaultDiagnostics, PpoDiagnostics
from rl_games.algos_torch import model_builder
from rl_games.interfaces.base_algorithm import BaseAlgorithm

import numpy as np
import time
import gymnasium as gym

from datetime import datetime
from tensorboardX import SummaryWriter
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
import torch.distributed as dist

from time import sleep

from rl_games.common import common_losses
from rl_games.triton_kernels import compute_gae


def swap_and_flatten01(arr):
    """
    swap and then flatten axes 0 and 1
    """
    if arr is None:
        return arr
    s = arr.size()
    return arr.transpose(0, 1).reshape(s[0] * s[1], *s[2:])


def _running_stats_totals(m):
    """(count, sum_x, sum_x2) totals equivalent to a RunningMeanStd state."""
    return (m.count.clone(),
            m.running_mean * m.count,
            (m.running_var + m.running_mean ** 2) * m.count)


def seed_stats_sync_snapshot(m):
    """Mark a normalizer's current state as already-shared history.

    Call after loading stats from a checkpoint: the next merge_rank_stats
    will then all-reduce only data accumulated after the load, instead of
    re-summing identical restored totals across ranks (which would inflate
    count by world_size and stiffen the normalizer against new data).
    """
    m._stats_sync_snapshot = tuple(t.clone() for t in _running_stats_totals(m))


def merge_rank_stats(m, all_reduce):
    """Cross-rank merge of one RunningMeanStd via summed moment deltas.

    Merges per-epoch DELTAS against the last merged snapshot: after a merge
    every rank shares identical history, so re-summing full per-rank totals
    would double-weight that shared history each epoch (counts grow
    geometrically and the normalizer freezes). A missing snapshot means the
    module's entire history is rank-local (fresh start) and is merged whole.
    `all_reduce` must SUM the given tensor in place across ranks.

    Numerical note: recovering var from (var + mean^2)*count totals is a
    cancellation hazard when mean^2 >> var. RunningMeanStd registers its
    buffers as float64 (except on MPS, which cannot run a distributed
    backend), where the round-trip is safe to mean^2/var ~ 1e12. If the
    buffer dtype ever changes, this merge must be revisited.
    """
    cur = _running_stats_totals(m)
    prev = getattr(m, '_stats_sync_snapshot', None)
    if prev is None:
        deltas = [c.clone() for c in cur]
        base = [torch.zeros_like(c) for c in cur]
    else:
        deltas = [c - p for c, p in zip(cur, prev)]
        base = prev
    for t in deltas:
        all_reduce(t)
    n = base[0] + deltas[0]
    weighted_mean = base[1] + deltas[1]
    weighted_sq = base[2] + deltas[2]
    m.count.copy_(n)
    m.running_mean.copy_(weighted_mean / n)
    m.running_var.copy_((weighted_sq / n - m.running_mean ** 2).clamp_(min=1e-8))
    m._stats_sync_snapshot = (n.clone(), weighted_mean.clone(), weighted_sq.clone())


STATS_SYNC_MODES = ('pooled', 'broadcast')


def resolve_stats_sync_mode(mode):
    if mode not in STATS_SYNC_MODES:
        raise ValueError(
            f"multi_gpu_sync_stats_mode must be one of {STATS_SYNC_MODES}, got '{mode}'")
    return mode


def _stats_sync_flatten(m):
    """Yield the flat RunningMeanStd modules inside a normalizer.

    Dict-obs models use RunningMeanStdObs: a container of per-key
    RunningMeanStd children with no top-level count/mean/var buffers.
    Both sync modes must operate on the flat children. Duck-typed (not
    isinstance) because the container may be jit-scripted. Child order is
    module insertion order -- identical on every rank, as the collectives
    require.
    """
    if hasattr(m, 'count'):
        return [m]
    inner = getattr(m, 'running_mean_std', None)
    if inner is not None:
        return list(inner.children())
    return []


def broadcast_rank_stats(m, broadcast):
    """Overwrite one RunningMeanStd with rank 0's state.

    The standard DDP treatment of running-stat buffers (broadcast_buffers):
    every rank adopts rank 0's statistics, which estimate the same data
    distribution from 1/world_size of the stream -- unbiased, and all
    ranks are byte-identical after the call. Scaling caveat: estimator
    variance and the within-update-phase drift of rank-local deltas are
    both ~world_size x pooled's (each decays as 1/epoch). Indistinguishable
    at 2 ranks; at 8+ ranks pooled has the better statistical footing.
    Stateless by construction: no snapshot bookkeeping, idempotent, and
    restore paths need no special handling (whatever rank 0 restored is
    simply what every rank uses). `broadcast` must overwrite the given
    tensor in place with rank 0's value.
    """
    broadcast(m.count)
    broadcast(m.running_mean)
    broadcast(m.running_var)


def _rescaled(value, old, new):
    """`value` after its nominal setting changed from old to new: times new/old; new when old is 0."""
    return value * new / old if old > 0 else new


def rescale_actions(low, high, action):
    d = (high - low) / 2.0
    m = (high + low) / 2.0
    scaled_action = action * d + m
    return scaled_action


def print_statistics(print_stats, curr_frames, step_time, step_inference_time, total_time, epoch_num, max_epochs, frame, max_frames):
    if print_stats:
        step_time = max(step_time, 1e-9)
        fps_step = curr_frames / step_time
        fps_step_inference = curr_frames / step_inference_time
        fps_total = curr_frames / total_time

        if max_epochs == -1 and max_frames == -1:
            print(f'fps step: {fps_step:.0f} fps step and policy inference: {fps_step_inference:.0f} fps total: {fps_total:.0f} epoch: {epoch_num:.0f} frames: {frame:.0f}')
        elif max_epochs == -1:
            print(f'fps step: {fps_step:.0f} fps step and policy inference: {fps_step_inference:.0f} fps total: {fps_total:.0f} epoch: {epoch_num:.0f} frames: {frame:.0f}/{max_frames:.0f}')
        elif max_frames == -1:
            print(f'fps step: {fps_step:.0f} fps step and policy inference: {fps_step_inference:.0f} fps total: {fps_total:.0f} epoch: {epoch_num:.0f}/{max_epochs:.0f} frames: {frame:.0f}')
        else:
            print(f'fps step: {fps_step:.0f} fps step and policy inference: {fps_step_inference:.0f} fps total: {fps_total:.0f} epoch: {epoch_num:.0f}/{max_epochs:.0f} frames: {frame:.0f}/{max_frames:.0f}')



def resolve_obs_norm_init_count(value, mini_epochs, batch_size):
    """Resolve `normalize_input_init_count` from the config.

    None (the default) derives one PPO epoch of *counted* samples: the obs
    normalizer updates on every training minibatch (set_train() re-enables
    updates before each minibatch), so its count accrues
    mini_epochs * batch_size per epoch — the derivation matches that
    accounting, not the number of unique frames. If stat updates ever move
    to collection time (one update per rollout), drop the mini_epochs factor
    here or the prior becomes mini_epochs times too heavy. Under multi-GPU
    pooled stats sync the first merge sums every rank's seeded prior, so the
    effective prior weight is exactly one *global* epoch.

    Explicit values are validated: YAML scientific notation may arrive as a
    float or a string (`8.2e4`), so cast via float; anything below 1 is an
    error (a count of 0 or negative silently poisons the running stats).
    """
    if value is None:
        return mini_epochs * batch_size
    try:
        count = int(float(value))
    except (TypeError, ValueError):
        raise ValueError(
            f"normalize_input_init_count must be a number >= 1 or null, got {value!r}")
    if count < 1:
        raise ValueError(
            f"normalize_input_init_count must be >= 1, got {value!r}; "
            "use 1 for the legacy cold start")
    return count


# what ends a PPO train() loop, in the order the loops check them (AlgoObserver.after_train's reason)
EXIT_REASONS = ('score_to_win', 'max_epochs', 'max_frames', 'stop_fn')


class A2CBase(BaseAlgorithm):

    def __init__(self, base_name, params):

        self.config = config = params['config']
        # the LR schedule this run was configured with: the multi-GPU setup below sets
        # lr_schedule None on non-zero ranks (Identity scheduler, LR broadcast from rank 0),
        # so decisions every rank must take alike (the checkpoint restore) read this one
        self._configured_lr_schedule = config.get('lr_schedule')
        pbt_str = ''
        self.population_based_training = config.get('population_based_training', False)
        if self.population_based_training:
            # in PBT, make sure experiment name contains a unique id of the policy within a population
            pbt_str = f'_pbt_{config["pbt_idx"]:02d}'

        # This helps in PBT when we need to restart an experiment with the exact same name, rather than
        # generating a new name with the timestamp every time.
        full_experiment_name = config.get('full_experiment_name', None)
        if full_experiment_name:
            print(f'Exact experiment name requested from command line: {full_experiment_name}')
            self.experiment_name = full_experiment_name
        else:
            self.experiment_name = config['name'] + pbt_str + datetime.now().strftime("_%d-%H-%M-%S")

        self.config = config
        self.algo_observer = config['features']['observer']
        self.algo_observer.before_init(base_name, config, self.experiment_name)
        self.load_networks(params)

        self.multi_gpu = config.get('multi_gpu', False)
        self.multi_gpu_grad_sync = config.get('multi_gpu_grad_sync', 'ddp')
        if self.multi_gpu_grad_sync not in ('ddp', 'flat_allreduce'):
            raise ValueError(
                f"multi_gpu_grad_sync must be 'ddp' or 'flat_allreduce', got '{self.multi_gpu_grad_sync}'")
        self.multi_gpu_scheduler_kl = config.get('multi_gpu_scheduler_kl', 'global')
        if self.multi_gpu_scheduler_kl not in ('global', 'local'):
            raise ValueError(
                f"multi_gpu_scheduler_kl must be 'global' or 'local', got '{self.multi_gpu_scheduler_kl}'")
        self.ddp_find_unused_parameters = config.get('ddp_find_unused_parameters', False)
        self._ddp_model = None
        # cross-rank normalizer sync (see sync_running_stats); opt-out knob
        self.multi_gpu_sync_stats = config.get('multi_gpu_sync_stats', True)
        self.multi_gpu_sync_stats_mode = resolve_stats_sync_mode(
            config.get('multi_gpu_sync_stats_mode', 'pooled'))

        # multi-gpu/multi-node data
        self.local_rank = 0
        self.global_rank = 0
        self.world_size = 1

        self.curr_frames = 0

        if self.multi_gpu:
            # local rank of the GPU in a node
            self.local_rank = int(os.getenv("LOCAL_RANK", "0"))
            # global rank of the GPU
            self.global_rank = int(os.getenv("RANK", "0"))
            # total number of GPUs across all nodes
            self.world_size = int(os.getenv("WORLD_SIZE", "1"))

            torch.cuda.set_device(self.local_rank)
            torch_ext.check_nccl(self.local_rank)
            dist.init_process_group("nccl", rank=self.global_rank, world_size=self.world_size)

            self.device_name = 'cuda:' + str(self.local_rank)
            config['device'] = self.device_name
            if self.global_rank != 0:
                config['print_stats'] = False
                config['lr_schedule'] = None

        self.use_diagnostics = config.get('use_diagnostics', False)

        if self.use_diagnostics and self.global_rank == 0:
            self.diagnostics = PpoDiagnostics()
        else:
            self.diagnostics = DefaultDiagnostics()

        self.network_path = config.get('network_path', "./nn/")
        self.log_path = config.get('log_path', "runs/")
        self.env_config = config.get('env_config', {})
        self.num_actors = config['num_actors']
        self.env_name = config['env_name']

        self.vec_env = None
        self.env_info = config.get('env_info')
        if self.env_info is None:
            self.vec_env = vecenv.create_vec_env(self.env_name, self.num_actors, **self.env_config)
            self.env_info = self.vec_env.get_env_info()
        else:
            self.vec_env = config.get('vec_env', None)

        self.ppo_device = config.get('device', 'cuda:0')
        self.value_size = self.env_info.get('value_size', 1)
        self.observation_space = self.env_info['observation_space']
        self.weight_decay = optimizers.number(config.get('weight_decay', 0.0))  # PyYAML reads 1e-4 as a string
        self.use_action_masks = config.get('use_action_masks', False)
        self.is_train = config.get('is_train', True)

        self.central_value_config = self.config.get('central_value_config', None)
        self.has_central_value = self.central_value_config is not None
        self.truncate_grads = self.config.get('truncate_grads', False)

        if self.has_central_value:
            # Prefer explicit state_space from the env; fall back to observation_space if missing
            self.state_space = self.env_info.get('state_space', None)
            if self.state_space is None:
                self.state_space = self.observation_space
                # Propagate fallback so ExperienceBuffer allocates correctly
                self.env_info['state_space'] = self.state_space
            if type(self.state_space).__name__ == 'Dict':
                self.state_shape = {}
                for k, v in self.state_space.spaces.items():
                    self.state_shape[k] = v.shape
            else:
                self.state_shape = self.state_space.shape

        self.self_play_config = self.config.get('self_play_config', None)
        self.has_self_play_config = self.self_play_config is not None

        self.self_play = config.get('self_play', False)
        self.save_freq = config.get('save_frequency', 0)
        self.save_best_after = config.get('save_best_after', 100)
        self.print_stats = config.get('print_stats', True)
        self.epochs_between_resets = config.get('epochs_between_resets', 0)
        self.rnn_states = None
        self.name = base_name

        # TODO: do we still need it?
        self.ppo = config.get('ppo', True)
        # config_count: a limit written as 1e7 in YAML arrives as a string
        self.max_epochs = config_count(self.config, 'max_epochs', -1)
        self.max_frames = max(config_count(self.config, 'max_frames', -1), config_count(self.config, 'max_steps', -1))

        # Optional user-supplied stop callback: callable(algo) -> bool.
        # Set programmatically (algo.stop_fn = ...) or via config['stop_fn'].
        # See README "Custom stop callback" section.
        self.stop_fn = config.get('stop_fn', None)
        if self.stop_fn is not None and not callable(self.stop_fn):
            raise ValueError(f"'stop_fn' must be callable, got {type(self.stop_fn).__name__}")

        self.is_adaptive_lr = config['lr_schedule'] == 'adaptive'
        self.linear_lr = config['lr_schedule'] == 'linear'
        # adaptive-LR stepping granularity:
        #   'per_minibatch' (default; alias 'legacy' — rl_games' original
        #       stepping, hence the old name; rsl-rl adopted the same
        #       mechanism): update after every minibatch on that minibatch's
        #       KL; needs reliable KL estimates (large minibatches)
        #   'standard': once per mini-epoch on the epoch-mean KL — smoother,
        #       slower to react to on-policy KL swings
        self.schedule_type = config.get('schedule_type', 'per_minibatch')
        if self.schedule_type == 'legacy':
            self.schedule_type = 'per_minibatch'
        # train_epoch branches on the exact value: an unknown one would silently
        # skip every scheduler step (adaptive and linear LR, entropy annealing)
        if self.schedule_type not in ('per_minibatch', 'standard'):
            raise ValueError(
                f"schedule_type must be 'per_minibatch' (alias 'legacy') or 'standard', got '{self.schedule_type}'")

        # scheduler bounds are cast once: YAML 1.1 reads a bare exponent
        # without a dot ('1e-5') as a string. The scheduler and the per-epoch
        # rate stats both use these values.
        self.min_lr = float(config.get('min_lr', 1e-6))
        self.max_lr = float(config.get('max_lr', 1e-3))
        if self.is_adaptive_lr and 'max_lr' not in config and self.global_rank == 0:
            warnings.warn("lr_schedule: adaptive without max_lr: the default ceiling changed from 1e-2 "
                          "to 1e-3 in rl_games 2.0. Set max_lr: 1.0e-2 for the old ceiling.", stacklevel=2)
        if self.is_adaptive_lr and float(config['learning_rate']) > self.max_lr and self.global_rank == 0:
            # an SGD rate under a ceiling made for Adam: where the schedule means to raise the rate, it cuts it
            warnings.warn(f"learning_rate {float(config['learning_rate']):g} is above max_lr {self.max_lr:g}: the "
                          f"adaptive schedule's first raise sets the rate to max_lr. Set max_lr above learning_rate.",
                          stacklevel=2)
        if self.is_adaptive_lr:
            self.kl_threshold = float(config['kl_threshold'])
            self.scheduler = schedulers.AdaptiveScheduler(
                self.kl_threshold,
                min_lr=self.min_lr,
                max_lr=self.max_lr,
                lr_multiplier=float(config.get('lr_multiplier', 1.5)))

        elif self.linear_lr:

            if self.max_epochs == -1 and self.max_frames == -1:
                print("Max epochs and max frames are not set. Linear learning rate schedule can't be used, switching to the contstant (identity) one.")
                self.scheduler = schedulers.IdentityScheduler()
            else:
                use_epochs = True
                max_steps = self.max_epochs

                if self.max_epochs == -1:
                    use_epochs = False
                    max_steps = self.max_frames

                self.scheduler = schedulers.LinearScheduler(float(config['learning_rate']),
                    min_lr=self.min_lr,
                    max_steps=max_steps,
                    use_epochs=use_epochs,
                    apply_to_entropy=config.get('schedule_entropy', False),
                    start_entropy_coef=config.get('entropy_coef'))
        else:
            self.scheduler = schedulers.IdentityScheduler()

        self.e_clip = config['e_clip']
        self.clip_value = config['clip_value']
        self.network = config['network']
        self.rewards_shaper = config['reward_shaper']
        self.num_agents = self.env_info.get('agents', 1)

        # next_step autoreset (envpool, native gymnasium 1.x vector envs): the
        # reset step's row is garbage — action ignored, filler reward, obs is
        # the PREVIOUS episode's terminal obs. Those rows are excluded from
        # losses and advantage normalization via the masks channel; same_step
        # (Isaac-style) and ray paths are unaffected (no mask produced).
        self.autoreset_mode = (self.env_info or {}).get('autoreset_mode', 'same_step')
        self.mask_autoreset_rows = self.autoreset_mode == 'next_step'
        # dones from the previous env step, carried ACROSS rollouts; None until
        # the first step after env_reset (fresh episodes: no pending reset row).
        # self.dones itself can't serve: it is initialized to ones for the RNN
        # fresh-state convention, which would wrongly flag the first row.
        self._autoreset_prev_dones = None
        if self.mask_autoreset_rows and self.num_agents > 1:
            raise ValueError("PPO next_step autoreset masking does not support multi-agent envs; "
                             "wrap the env with a same_step autoreset adapter instead")
        self.horizon_length = config['horizon_length']

        # seq_length is used only with rnn policy and value functions
        if 'seq_len' in config:
            print('WARNING: seq_len is deprecated, use seq_length instead')

        self.seq_length = self.config.get('seq_length', self.config.get('seq_len', 4))
        print('seq_length:', self.seq_length)
        self.bptt_len = self.config.get('bptt_length', self.seq_length) # not used right now; never showed a benefit
        self.zero_rnn_on_done = self.config.get('zero_rnn_on_done', True)

        self.normalize_advantage = config['normalize_advantage']
        self.normalize_rms_advantage = config.get('normalize_rms_advantage', False)
        self.normalize_input = self.config['normalize_input']
        self.normalize_value = self.config.get('normalize_value', False)
        self.truncate_grads = self.config.get('truncate_grads', False)

        if type(self.observation_space).__name__ == 'Dict':
            self.obs_shape = {}
            for k, v in self.observation_space.spaces.items():
                self.obs_shape[k] = v.shape
        else:
            self.obs_shape = self.observation_space.shape

        self.critic_coef = config['critic_coef']
        self.grad_norm = config['grad_norm']
        self.gamma = self.config['gamma']
        self.tau = self.config['tau']

        self.games_to_track = self.config.get('games_to_track', 100)
        print('current training device:', self.ppo_device)
        self.game_rewards = torch_ext.AverageMeter(self.value_size, self.games_to_track).to(self.ppo_device)
        self.game_shaped_rewards = torch_ext.AverageMeter(self.value_size, self.games_to_track).to(self.ppo_device)
        self.game_lengths = torch_ext.AverageMeter(1, self.games_to_track).to(self.ppo_device)
        self.obs = None

        self.batch_size = self.horizon_length * self.num_actors * self.num_agents
        self.batch_size_envs = self.horizon_length * self.num_actors

        # Either minibatch_size_per_env or minibatch_size should be present in a config
        # if both are present, minibatch_size is used
        # otherwise minibatch_size_per_env is used to calculate minibatch_size
        if 'minibatch_size' not in self.config and 'minibatch_size_per_env' not in self.config:
            raise ValueError(
                "Configuration must include either 'minibatch_size' or 'minibatch_size_per_env'. "
                "Neither was found in the provided config."
            )
        self.minibatch_size_per_env = self.config.get('minibatch_size_per_env', 0)
        self.minibatch_size = self.config.get('minibatch_size', self.num_actors * self.minibatch_size_per_env)

        if self.minibatch_size <= 0:
            raise ValueError(
                f"'minibatch_size' must be greater than 0. Calculated value: {self.minibatch_size}. "
                f"Check your configuration: 'num_actors': {self.num_actors}, "
                f"'minibatch_size_per_env': {self.minibatch_size_per_env}."
    )

        self.games_num = self.minibatch_size // self.seq_length # it is used only for current rnn implementation

        self.num_minibatches = self.batch_size // self.minibatch_size
        # Validate that batch size is divisible by minibatch size
        if self.batch_size % self.minibatch_size != 0:
            raise ValueError(
                f"'batch_size' ({self.batch_size}) must be divisible by 'minibatch_size' ({self.minibatch_size}). "
                "Ensure that 'batch_size' is a multiple of 'minibatch_size'."
            )

        self.mini_epochs_num = self.config['mini_epochs']
        # obs-normalizer warm-start: seed the running-stat count so the fresh
        # zero-mean/unit-var prior is not overwritten by the first minibatch.
        # See resolve_obs_norm_init_count for the default derivation and its
        # coupling to the per-minibatch update accounting.
        self.normalize_input_init_count = resolve_obs_norm_init_count(
            self.config.get('normalize_input_init_count', None),
            self.mini_epochs_num, self.batch_size)

        # Off by default: matmuls then run in TF32 (set in torch_runner).
        # bf16 rounds the policy mean by up to 0.4 %, which at small sigma is a
        # KL of 0.01-0.03 per update at any learning rate and noise in the PPO
        # ratio. fp16 rounds 8x finer. Rollouts use the same autocast as the
        # update, so both see the same policy. See docs/CONFIG_PARAMS.md.
        self.amp_dtype = torch_ext.resolve_mixed_precision(
            self.config.get('mixed_precision', False), self.ppo_device)
        self.mixed_precision = self.amp_dtype is not None
        self.scaler = torch_ext.grad_scaler(self.amp_dtype)
        self.step_skipped = False
        self.skipped_steps = 0
        # the scale after the previous step; before the first step get_scale()
        # returns the initial scale without a device sync
        self._last_scale = self.scaler.get_scale() if self.scaler.is_enabled() else None

        self.last_lr = self.config['learning_rate']
        self.frame = 0
        self.update_time = 0
        self.mean_rewards = self.last_mean_rewards = -float('inf')
        self.play_time = 0
        self.epoch_num = 0
        self.curr_frames = 0
        # PBT lineage of the current weights (IsaacGymEnvs format): restored from checkpoints
        # and saved again, so it survives the member's own saves
        self.pbt_history = []
        # a PBT member's identity (policy_idx, params, restart_count, population), set by its
        # observer; checkpoints carry it as 'pbt', and a restore takes the checkpoint's
        self.pbt_state = None
        # allows us to specify a folder where all experiments will reside
        self.train_dir = config.get('train_dir', 'runs')

        # a folder inside of train_dir containing everything related to a particular experiment
        self.experiment_dir = os.path.join(self.train_dir, self.experiment_name)

        # folders inside <train_dir>/<experiment_dir> for a specific purpose
        self.nn_dir = os.path.join(self.experiment_dir, 'nn')
        self.summaries_dir = os.path.join(self.experiment_dir, 'summaries')

        os.makedirs(self.train_dir, exist_ok=True)
        os.makedirs(self.experiment_dir, exist_ok=True)
        os.makedirs(self.nn_dir, exist_ok=True)
        os.makedirs(self.summaries_dir, exist_ok=True)

        self.entropy_coef = self.config['entropy_coef']

        if self.global_rank == 0:
            writer = SummaryWriter(self.summaries_dir)
            if self.population_based_training:
                self.writer = IntervalSummaryWriter(writer, self.config)
            else:
                self.writer = writer
        else:
            self.writer = None

        # Defaults to True (bootstrap value at timeouts).
        self.value_bootstrap = self.config.get('value_bootstrap', True)
        self.use_smooth_clamp = self.config.get('use_smooth_clamp', False)

        if self.use_smooth_clamp:
            self.actor_loss_func = common_losses.smoothed_actor_loss
        else:
            self.actor_loss_func = common_losses.actor_loss

        if self.normalize_advantage and self.normalize_rms_advantage:
            momentum = self.config.get('adv_rms_momentum', 0.5)
            self.advantage_mean_std = GeneralizedMovingStats((1,), decay=momentum).to(self.ppo_device)

        self.is_tensor_obses = False

        self.last_rnn_indices = None
        self.last_state_indices = None

        # self_play
        if self.has_self_play_config:
            print('Initializing SelfPlay Manager')
            self.self_play_manager = SelfPlayManager(self.self_play_config, self.writer)

        # features
        self.algo_observer = config['features']['observer']

        self.soft_aug = config['features'].get('soft_augmentation', None)
        self.aux_loss_dict = {}

    def build_optimizer(self):
        """The config's `optimizer` (a registered name or {name: ..., settings}, see optimizers.py) over the
        model. The default adam is built as before: one param group, weight_decay on every parameter. The
        others decay weight tensors only."""
        spec = self.config.get('optimizer')
        optimizer = optimizers.build_optimizer(spec, self.model, float(self.last_lr), self.weight_decay,
                                               adam_decays_all=True, eps=1e-08, fused=True)
        if not optimizers.is_default(spec) and self.global_rank == 0:
            print(f'PPO optimizer: {optimizers.describe(optimizer, self.weight_decay)}')
        return optimizer

    def trancate_gradients_and_step(self):
        if self.multi_gpu:
            if self.multi_gpu_grad_sync == 'flat_allreduce':
                torch_ext.flat_allreduce_grads(self.model, self.world_size)
            elif self._ddp_model is None:
                raise RuntimeError(
                    "multi-GPU gradient sync runs through DDP: call "
                    "setup_multi_gpu() before training and route the training "
                    "forward through self.train_model(), or set "
                    "multi_gpu_grad_sync: 'flat_allreduce'")
            elif not getattr(self._ddp_model, 'forward_seen', False):
                raise RuntimeError(
                    "the training forward bypassed the DDP wrapper, so this "
                    "step's gradients were never synced across ranks: route "
                    "the training forward through self.train_model() (not "
                    "self.model), or set multi_gpu_grad_sync: 'flat_allreduce'")
        # gradients are synced while still scaled: every rank then sees the
        # same inf/nan and skips the same steps
        if self.truncate_grads:
            self.scaler.unscale_(self.optimizer)
            clip_grad_norm_(self.model.parameters(), self.grad_norm)

        self.scaler.step(self.optimizer)
        self.scaler.update()
        # fp16 skips steps with inf/nan gradients and lowers the scale; a skipped
        # step leaves the policy unchanged, and its KL must not drive the rate.
        # One device sync per step: compare with the scale after the last step.
        if self.scaler.is_enabled():
            scale = self.scaler.get_scale()
            self.step_skipped = scale < self._last_scale
            self._last_scale = scale
            self.skipped_steps += self.step_skipped

        if self._ddp_model is not None:
            self._ddp_model.forward_seen = False

    def inference_model(self):
        """Model for rollout/inference forward passes: always the raw model."""
        return self.model

    def train_model(self):
        """Model for the training forward pass: the DDP wrapper created by
        setup_multi_gpu() when gradients are synced via DDP, the raw model
        otherwise."""
        return self._ddp_model if self._ddp_model is not None else self.model

    def setup_multi_gpu(self):
        """One-time multi-GPU setup at the start of train(): broadcast initial
        weights from rank 0 and wrap the training forward in DDP (unless
        multi_gpu_grad_sync is 'flat_allreduce')."""
        if not self.multi_gpu:
            return
        torch.cuda.set_device(self.local_rank)
        print("====================broadcasting parameters")
        model_params = [self.model.state_dict()]
        if self.has_central_value:
            model_params.append(self.central_value_net.state_dict())
        dist.broadcast_object_list(model_params, 0)
        self.model.load_state_dict(model_params[0])
        if self.has_central_value:
            self.central_value_net.load_state_dict(model_params[1])

        if self.multi_gpu_grad_sync == 'ddp':
            self._ddp_model = torch_ext.wrap_model_ddp(
                self.model, self.ppo_device,
                find_unused_parameters=self.ddp_find_unused_parameters)
            print('Using DistributedDataParallel for gradient sync')
            if self.has_central_value:
                self.central_value_net.setup_train_model()

    def load_networks(self, params):
        builder = model_builder.ModelBuilder()
        self.config['network'] = builder.load(params)
        has_central_value_net = self.config.get('central_value_config') is not  None
        if has_central_value_net:
            print('Adding Central Value Network')
            if 'model' not in params['config']['central_value_config']:
                params['config']['central_value_config']['model'] = {'name': 'central_value'}
            network = builder.load(params['config']['central_value_config'])
            self.config['central_value_config']['network'] = network

    def write_stats(self, total_time, epoch_num, step_time, play_time, update_time, a_losses, c_losses, entropies, kls, last_lr, lr_mul, frame, scaled_time, scaled_play_time, curr_frames):
        # do we need scaled time?
        self.diagnostics.send_info(self.writer)
        self.writer.add_scalar('performance/step_inference_rl_update_fps', curr_frames / scaled_time, frame)
        self.writer.add_scalar('performance/step_inference_fps', curr_frames / scaled_play_time, frame)
        self.writer.add_scalar('performance/step_fps', curr_frames / step_time, frame)
        self.writer.add_scalar('performance/rl_update_time', update_time, frame)
        self.writer.add_scalar('performance/step_inference_time', play_time, frame)
        self.writer.add_scalar('performance/step_time', step_time, frame)
        self.writer.add_scalar('losses/a_loss', torch_ext.mean_list(a_losses).item(), frame)
        self.writer.add_scalar('losses/c_loss', torch_ext.mean_list(c_losses).item(), frame)

        self.writer.add_scalar('losses/entropy', torch_ext.mean_list(entropies).item(), frame)
        for k, v in self.aux_loss_dict.items():
            self.writer.add_scalar('losses/' + k, torch_ext.mean_list(v).item(), frame)
        self.writer.add_scalar('info/last_lr', last_lr * lr_mul, frame)
        if self.scaler.is_enabled():
            self.writer.add_scalar('info/grad_scale', self.scaler.get_scale(), frame)
            self.writer.add_scalar('info/skipped_steps', self.skipped_steps, frame)
            self.skipped_steps = 0
        self.writer.add_scalar('info/lr_mul', lr_mul, frame)
        self.writer.add_scalar('info/e_clip', self.e_clip * lr_mul, frame)
        self.writer.add_scalar('info/kl', torch_ext.mean_list(kls).item(), frame)
        for name, value in getattr(self, 'scheduler_stats', {}).items():
            self.writer.add_scalar('info/' + name, value, frame)
        self.writer.add_scalar('info/epochs', epoch_num, frame)
        self.algo_observer.after_print_stats(frame, epoch_num, total_time)

    def set_eval(self):
        self.model.eval()
        if self.normalize_rms_advantage:
            self.advantage_mean_std.eval()
        if self.epochs_between_resets > 0:
            if self.epoch_num % self.epochs_between_resets == 0:
                self.reset_envs()
                self.init_current_rewards(self.num_agents * self.num_actors, (self.num_agents * self.num_actors, self.value_size))
                print(f"Forcing env reset after {self.epoch_num} epochs")

    def set_train(self):
        self.model.train()
        if self.normalize_rms_advantage:
            self.advantage_mean_std.train()

    def _kl_for_lr_schedule(self, kl):
        """KL fed to the LR scheduler at each scheduler step (per minibatch for
        continuous 'per_minibatch', per mini-epoch for discrete): the cross-rank
        mean ('global'), or rank 0's local estimate ('local', skips one
        collective per step; lr is broadcast from rank 0 either way)."""
        if self.multi_gpu and self.multi_gpu_scheduler_kl == 'global':
            dist.all_reduce(kl, op=dist.ReduceOp.SUM)
            kl /= self.world_size
        return kl

    def update_lr(self, lr):
        if self.multi_gpu:
            # broadcast both schedule outputs from rank 0: non-zero ranks run an
            # Identity scheduler (lr_schedule is forced None there), so their
            # local last_lr/entropy_coef are permanently stale
            sync_tensor = torch.tensor([lr, self.entropy_coef], dtype=torch.float64, device=self.device)
            dist.broadcast(sync_tensor, 0)
            lr = sync_tensor[0].item()
            self.entropy_coef = sync_tensor[1].item()

        self.last_lr = lr
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        # if self.has_central_value:
        #    self.central_value_net.update_lr(lr)

    @property
    def _linear_entropy(self):
        """entropy_coef follows the linear schedule (decided on the config, the same on every rank)."""
        return self._configured_lr_schedule == 'linear' and bool(self.config.get('schedule_entropy', False))

    def _rescaled_lr(self, lr, old_lr, new_lr):
        """The adapted LR `lr` after its nominal value changed from old_lr to new_lr: times new/old,
        within the adaptive bounds (the restore and set_param share the rule)."""
        return min(max(_rescaled(lr, old_lr, new_lr), self.min_lr), self.max_lr)

    def get_action_values(self, obs):
        processed_obs = self._preproc_obs(obs['obs'])
        self.model.eval()
        input_dict = {
            'is_train': False,
            'prev_actions': None,
            'obs': processed_obs,
            'rnn_states': self.rnn_states
        }

        with torch.no_grad(), torch_ext.autocast(self.amp_dtype):
            res_dict = self.inference_model()(input_dict)
            if self.has_central_value:
                states = obs['states']
                input_dict = {
                    'is_train': False,
                    'states': states,
                }
                value = self.get_central_value(input_dict)
                res_dict['values'] = value
        # the value head may come out of autocast in half precision; GAE and
        # the fp32 experience buffer expect fp32
        res_dict['values'] = res_dict['values'].float()
        return res_dict

    def get_values(self, obs):
        with torch.no_grad(), torch_ext.autocast(self.amp_dtype):
            if self.has_central_value:
                states = obs['states']
                self.central_value_net.eval()
                input_dict = {
                    'is_train': False,
                    'states': states,
                    'actions': None,
                    'is_done': self.dones,
                    'update_rnn_states': False,
                }
                value = self.get_central_value(input_dict)
            else:
                self.model.eval()
                processed_obs = self._preproc_obs(obs['obs'])
                input_dict = {
                    'is_train': False,
                    'prev_actions': None,
                    'obs': processed_obs,
                    'rnn_states': self.rnn_states
                }
                result = self.inference_model()(input_dict)
                value = result['values']
            return value.float()

    @property
    def device(self):
        return self.ppo_device

    def reset_envs(self):
        if self.is_rnn:
            self.rnn_states = self.model.get_default_rnn_state()
            self.rnn_states = [s.to(self.ppo_device) for s in self.rnn_states]
        self.obs = self.env_reset()

    def init_tensors(self):
        batch_size = self.num_agents * self.num_actors
        algo_info = {
            'num_actors': self.num_actors,
            'horizon_length': self.horizon_length,
            'has_central_value': self.has_central_value,
            'use_action_masks': self.use_action_masks
        }
        self.experience_buffer = ExperienceBuffer(self.env_info, algo_info, self.ppo_device)

        val_shape = (self.horizon_length, batch_size, self.value_size)
        current_rewards_shape = (batch_size, self.value_size)
        self.init_current_rewards(batch_size, current_rewards_shape)

        if self.is_rnn:
            self.rnn_states = self.model.get_default_rnn_state()
            self.rnn_states = [s.to(self.ppo_device) for s in self.rnn_states]

            total_agents = self.num_agents * self.num_actors
            num_seqs = self.horizon_length // self.seq_length
            if not ((self.horizon_length * total_agents // self.num_minibatches) % self.seq_length == 0):
                raise ValueError(f"Horizon length ({self.horizon_length}) times total agents ({total_agents}) divided by num minibatches ({self.num_minibatches}) must be divisible by sequence length ({self.seq_length})")
            self.mb_rnn_states = [torch.zeros((num_seqs, s.size()[0], total_agents, s.size()[2]), dtype = torch.float32, device=self.ppo_device) for s in self.rnn_states]

    def init_current_rewards(self, batch_size, current_rewards_shape):
        self.current_rewards = torch.zeros(current_rewards_shape, dtype=torch.float32, device=self.ppo_device)
        self.current_shaped_rewards = torch.zeros(current_rewards_shape, dtype=torch.float32, device=self.ppo_device)
        self.current_lengths = torch.zeros(batch_size, dtype=torch.float32, device=self.ppo_device)
        self.dones = torch.ones((batch_size,), dtype=torch.uint8, device=self.ppo_device)

    def init_rnn_from_model(self, model):
        self.is_rnn = self.model.is_rnn()

    def cast_obs(self, obs):
        if isinstance(obs, torch.Tensor):
            self.is_tensor_obses = True
        elif isinstance(obs, np.ndarray):
            assert(obs.dtype != np.int8)
            if obs.dtype == np.uint8:
                obs = torch.ByteTensor(obs).to(self.ppo_device)
            else:
                obs = torch.FloatTensor(obs).to(self.ppo_device)
        return obs

    def obs_to_tensors(self, obs):
        obs_is_dict = isinstance(obs, dict)
        if obs_is_dict:
            upd_obs = {}
            for key, value in obs.items():
                upd_obs[key] = self._obs_to_tensors_internal(value)
        else:
            upd_obs = self.cast_obs(obs)
        if not obs_is_dict or 'obs' not in obs:
            upd_obs = {'obs': upd_obs}
        return upd_obs

    def _obs_to_tensors_internal(self, obs):
        if isinstance(obs, dict):
            upd_obs = {}
            for key, value in obs.items():
                upd_obs[key] = self._obs_to_tensors_internal(value)
        else:
            upd_obs = self.cast_obs(obs)
        return upd_obs

    def preprocess_actions(self, actions):
        if not self.is_tensor_obses:
            actions = actions.cpu().numpy()
        return actions

    def env_step(self, actions):
        actions = self.preprocess_actions(actions)
        obs, rewards, dones, infos = self.vec_env.step(actions)

        if self.is_tensor_obses:
            if self.value_size == 1:
                rewards = rewards.unsqueeze(1)
            return self.obs_to_tensors(obs), rewards.to(self.ppo_device), dones.to(self.ppo_device), infos
        else:
            if self.value_size == 1:
                rewards = np.expand_dims(rewards, axis=1)
            return self.obs_to_tensors(obs), torch.from_numpy(rewards).to(self.ppo_device, dtype=torch.float32), torch.from_numpy(dones).to(self.ppo_device), infos

    def env_reset(self):
        obs = self.vec_env.reset()
        obs = self.obs_to_tensors(obs)
        # a fresh reset invalidates the autoreset tracker: the first row after
        # an explicit reset is always a real step, never a filler reset row
        self._autoreset_prev_dones = None
        return obs

    def discount_values(self, fdones, last_extrinsic_values, mb_fdones, mb_extrinsic_values, mb_rewards):
        return compute_gae(
            mb_rewards, mb_extrinsic_values, mb_fdones,
            last_extrinsic_values, fdones,
            self.gamma, self.tau,
        )

    def clear_stats(self, clean_rewards=True):
        self.game_rewards.clear()
        self.game_shaped_rewards.clear()
        self.game_lengths.clear()
        if clean_rewards:
            self.mean_rewards = self.last_mean_rewards = -float('inf')
        self.algo_observer.after_clear_stats()

    def update_epoch(self):
        pass

    def train(self):
        pass

    def prepare_dataset(self, batch_dict):
        pass

    def _stats_sync_modules(self):
        modules = []
        if self.normalize_input and hasattr(self.model, 'running_mean_std'):
            modules.append(self.model.running_mean_std)
        if self.normalize_value and getattr(self.model, 'value_mean_std', None) is not None:
            modules.append(self.model.value_mean_std)
        if self.has_central_value:
            cv_model = self.central_value_net.model
            if getattr(cv_model, 'running_mean_std', None) is not None:
                modules.append(cv_model.running_mean_std)
            if getattr(cv_model, 'value_mean_std', None) is not None:
                modules.append(cv_model.value_mean_std)
        return [flat for m in modules for flat in _stats_sync_flatten(m)]

    def _seed_stats_sync_snapshots(self):
        """Re-baseline the cross-rank stats sync after loading stats.

        Restored stats are identical on every rank — shared history, not
        fresh per-rank data. Without re-seeding, the first sync would treat
        the full restored totals as disjoint deltas and all-reduce them,
        inflating count by world_size.
        """
        if not self.multi_gpu or not self.multi_gpu_sync_stats:
            return
        if self.multi_gpu_sync_stats_mode == 'broadcast':
            return   # broadcast is stateless: nothing to re-baseline
        for m in self._stats_sync_modules():
            seed_stats_sync_snapshot(m)

    def sync_running_stats(self):
        """Merge per-rank running normalization statistics across ranks.

        Without this every rank's obs/value normalizers drift on their local
        shard, so ranks train subtly different models whose averaged
        gradients conflict — measured as an early-training reward deficit vs
        single-GPU at identical global geometry (envpool Pong, 2 ranks:
        86.9 vs 94.8 mean reward at epoch 2000 before the fix). Moment-based
        parallel merge: mu = sum(n_i mu_i)/N,
        var = sum(n_i (var_i + mu_i^2))/N - mu^2.
        Two modes (`multi_gpu_sync_stats_mode`):
        - 'pooled' (default): moment-based parallel merge of per-epoch
          deltas -- every rank gets statistics of the pooled global stream
          (mu = sum(n_i mu_i)/N, var = sum(n_i (var_i + mu_i^2))/N - mu^2).
        - 'broadcast': every rank adopts rank 0's statistics (standard DDP
          broadcast_buffers semantics) -- stateless and idempotent; rank
          0's shard is an unbiased estimate of the same distribution.
        Disable entirely with `multi_gpu_sync_stats: False`.
        """
        if not self.multi_gpu or not self.multi_gpu_sync_stats:
            return
        if self.multi_gpu_sync_stats_mode == 'broadcast':
            for m in self._stats_sync_modules():
                broadcast_rank_stats(m, lambda t: dist.broadcast(t, src=0))
            return
        for m in self._stats_sync_modules():
            merge_rank_stats(m, lambda t: dist.all_reduce(t, op=dist.ReduceOp.SUM))

    def train_epoch(self):
        self.algo_observer.before_steps()
        self.vec_env.set_train_info(self.frame, self)

    def _sync_exit_reason(self, reason):
        """Rank 0's decision to end train() (None or one of EXIT_REASONS) on every rank: the loop's one
        broadcast per epoch, carrying the reason's index + 1 (0: keep training)."""
        if not self.multi_gpu:
            return reason
        code = torch.tensor(0 if reason is None else EXIT_REASONS.index(reason) + 1, device=self.device).float()
        dist.broadcast(code, 0)
        code = int(code.item())
        return EXIT_REASONS[code - 1] if code else None

    def train_actor_critic(self, obs_dict, opt_step=True):
        pass

    def calc_gradients(self):
        pass

    def get_central_value(self, obs_dict):
        return self.central_value_net.get_value(obs_dict)

    def train_central_value(self):
        return self.central_value_net.train_net()

    def get_full_state_weights(self):
        state = self.get_weights()
        state['epoch'] = self.epoch_num
        state['frame'] = self.frame
        state['optimizer'] = self.optimizer.state_dict()
        if self.scaler.is_enabled():
            state['scaler'] = self.scaler.state_dict()

        if self.has_central_value:
            state['assymetric_vf_nets'] = self.central_value_net.state_dict()
            state['assymetric_vf_optimizer'] = self.central_value_net.optimizer.state_dict()
            if self.central_value_net.scaler.is_enabled():
                state['assymetric_vf_scaler'] = self.central_value_net.scaler.state_dict()

        # last_mean_rewards is the best reward ever achieved (misleading name).
        # Saved so a restart doesn't overwrite the "best ever" checkpoint.
        state['last_mean_rewards'] = self.last_mean_rewards

        if self.vec_env is not None:
            env_state = self.vec_env.get_env_state()
            state['env_state'] = env_state

        # If the config declares a `capability_manifest`, store it in the
        # checkpoint as-is so the metadata travels with the policy.
        # rl_games never interprets its contents.
        capability_manifest = self.config.get('capability_manifest')
        if capability_manifest is not None:
            state['capability_manifest'] = capability_manifest

        # adaptive-LR scheduler state: without these, resume restarts the
        # adaptive walk from the config LR (KL spike after late resumes)
        state['last_lr'] = self.last_lr
        state['entropy_coef'] = self.entropy_coef
        # the values this run was configured with: a restore compares them with its own
        # config to tell a changed hyperparameter (a PBT mutation, an edited resume) from
        # the runtime state above (see _restore_hyperparameters)
        state['config_hparams'] = {'learning_rate': float(self.config['learning_rate']),
                                   'entropy_coef': float(self.config['entropy_coef'])}
        if self.pbt_history:
            state['pbt_history'] = list(self.pbt_history)
        if self.pbt_state:
            state['pbt'] = copy.deepcopy(self.pbt_state)

        return state

    def set_full_state_weights(self, weights, set_epoch=True):

        self.set_weights(weights)
        if set_epoch:
            self.epoch_num = weights['epoch']
            self.frame = weights['frame']

        restore_notes = []
        if self.has_central_value and 'assymetric_vf_nets' not in weights:
            # a checkpoint trained without central_value_config: the actor
            # resumes and the central value network starts untrained
            warnings.warn(
                "the checkpoint has no central value network ('assymetric_vf_nets'): "
                "the actor is restored and the central value network keeps its "
                "initialization. Its values feed the advantages from the first "
                "update, before it has been trained.")
        elif self.has_central_value:
            self.central_value_net.load_state_dict(weights['assymetric_vf_nets'])
            if 'assymetric_vf_optimizer' in weights:
                notes = optimizers.load_state(self.central_value_net.optimizer, weights['assymetric_vf_optimizer'])
                restore_notes += [f'central value: {note}' for note in notes]
            if 'assymetric_vf_scaler' in weights and self.central_value_net.scaler.is_enabled():
                self.central_value_net.scaler.load_state_dict(weights['assymetric_vf_scaler'])
            if set_epoch:
                self.central_value_net.restore_epoch(int(weights['epoch']))

        # the optimizer's settings stay the config's; LR and weight decay are set in _restore_hyperparameters
        notes = optimizers.load_state(self.optimizer, weights['optimizer'])
        # with a central value network two optimizers report: say whose each note is
        restore_notes += [f'learner: {note}' for note in notes] if self.has_central_value else notes
        if restore_notes and self.global_rank == 0:
            print('restore: ' + '; '.join(restore_notes))
        if 'scaler' in weights and self.scaler.is_enabled():
            self.scaler.load_state_dict(weights['scaler'])
            self._last_scale = self.scaler.get_scale()

        self.last_mean_rewards = weights.get('last_mean_rewards', -float('inf'))

        if self.vec_env is not None:
            env_state = weights.get('env_state', None)
            self.vec_env.set_env_state(env_state)

        # Adopt the checkpoint's capability_manifest unless the current config
        # already declares one -- an explicit config value takes precedence.
        if 'capability_manifest' in weights:
            declared = self.config.get('capability_manifest')
            if declared is not None and declared != weights['capability_manifest']:
                print('WARNING: config capability_manifest differs from the '
                      'checkpoint one; keeping the config value')
            else:
                self.config['capability_manifest'] = weights['capability_manifest']

        self._restore_hyperparameters(weights)
        self.pbt_history = list(weights.get('pbt_history', []))
        self.pbt_state = copy.deepcopy(weights.get('pbt'))

        # central-value stats load after set_weights ran; re-seed everything
        self._seed_stats_sync_snapshots()

    def _restore_hyperparameters(self, weights):
        """LR, entropy coefficient and weight decay after the optimizer state was loaded.

        The config is the source of truth for hyperparameters; the checkpoint contributes the
        adaptive LR walk and a linear schedule's position while the config value equals the one
        stored in `config_hparams` (the run's configured values, or a PBT restart's pre-mutation
        values). A changed learning_rate moves the adaptive LR by the same factor, within
        [min_lr, max_lr]. Checkpoints without `config_hparams` keep their runtime values. Works
        for any restart (rl_games' PBT, observers that only pass the mutated values on the
        command line, an edited resume) and decides on the configured schedule, so every rank
        restores the same values (non-zero ranks run with lr_schedule None).
        """
        stored = weights.get('config_hparams') or {}

        def changed(key, value):
            return key in stored and not math.isclose(float(stored[key]), value, rel_tol=1e-9, abs_tol=0.0)

        def replaced(key, value, loaded=None):
            # the checkpoint's values of `key` (the optimizer's param groups as load_state_dict
            # left them, or `loaded`) that the restore replaces with `value`, for the line below
            if loaded is None:
                loaded = [group.get(key) for group in self.optimizer.param_groups]
            old = []
            for current in loaded:
                if current is None or math.isclose(float(current), value, rel_tol=1e-6, abs_tol=0.0):
                    continue
                if float(current) not in old:
                    old.append(float(current))
            return f"{'/'.join(f'{v:g}' for v in old)} -> {value:g}" if old else None

        schedule = self._configured_lr_schedule
        lr_cfg = float(self.config['learning_rate'])
        lr = weights.get('last_lr')
        if lr is None or schedule not in ('adaptive', 'linear'):
            lr = lr_cfg                       # no runtime state (identity), or none saved
        elif schedule == 'adaptive':
            lr = float(lr)
            if changed('learning_rate', lr_cfg):
                lr = self._rescaled_lr(lr, float(stored['learning_rate']), lr_cfg)
        elif changed('learning_rate', lr_cfg):
            # linear: the schedule's value at the checkpoint, times new/old (set_param's rule)
            lr = _rescaled(float(lr), float(stored['learning_rate']), lr_cfg)
        else:
            lr = float(lr)
        self.last_lr = lr
        changes = {'learning_rate': replaced('lr', lr)}
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        ent_cfg = float(self.config['entropy_coef'])
        entropy = weights.get('entropy_coef')
        if entropy is None or not self._linear_entropy:
            entropy = ent_cfg
        elif changed('entropy_coef', ent_cfg):
            entropy = _rescaled(float(entropy), float(stored['entropy_coef']), ent_cfg)
        self.entropy_coef = float(entropy)
        changes['entropy_coef'] = replaced('entropy_coef', self.entropy_coef, [weights.get('entropy_coef')])

        # no runtime state: the config wins over the values load_state_dict put back. The
        # critic's LR is its schedule's value at its epoch (set from the learner's on a restore
        # with set_epoch, see restore_epoch; else its own), from its configured LR
        old_decay = optimizers.set_in_groups(self.optimizer, 'weight_decay', self.weight_decay)
        changes['weight_decay'] = replaced('weight_decay', float(self.weight_decay), old_decay)
        changes = [f"{key} {change}" for key, change in changes.items() if change]
        if changes and self.global_rank == 0:
            # the learner trains with other values than the checkpoint's: say so, once
            print("restore: the config changes the checkpoint's " + ", ".join(changes))
        if self.has_central_value:
            critic = self.central_value_net
            optimizers.set_in_groups(critic.optimizer, 'weight_decay', critic.weight_decay)
            for param_group in critic.optimizer.param_groups:
                param_group['lr'] = critic.lr

    def set_central_value_function_weights(self, weights):
        self.central_value_net.load_state_dict(weights['assymetric_vf_nets'])
        self._seed_stats_sync_snapshots()

    def get_weights(self):
        state = self.get_stats_weights()
        state['model'] = self.model.state_dict()
        return state

    def get_stats_weights(self, model_stats=False):
        state = {}
        if self.normalize_rms_advantage:
            state['advantage_mean_std'] = self.advantage_mean_std.state_dict()
        if self.has_central_value:
            state['central_val_stats'] = self.central_value_net.get_stats_weights(model_stats)
        if model_stats:
            if self.normalize_input:
                state['running_mean_std'] = self.model.running_mean_std.state_dict()
            if self.normalize_value:
                state['reward_mean_std'] = self.model.value_mean_std.state_dict()

        return state

    def set_stats_weights(self, weights):
        if self.normalize_rms_advantage and 'advantage_mean_std' in weights:
            # guard: checkpoints written before this fix don't contain the key
            self.advantage_mean_std.load_state_dict(weights['advantage_mean_std'])
        if self.normalize_input and 'running_mean_std' in weights:
            self.model.running_mean_std.load_state_dict(weights['running_mean_std'])
        if self.normalize_value and 'reward_mean_std' in weights:
            self.model.value_mean_std.load_state_dict(weights['reward_mean_std'])

    def set_weights(self, weights):
        self.model.load_state_dict(weights['model'])
        self.set_stats_weights(weights)
        # restored stats are shared history, not fresh per-rank data
        self._seed_stats_sync_snapshots()

    def check_pbt_support(self):
        """PPO runs under PBT: it calls the observer's `after_steps` once per epoch."""

    def load_state_in_process(self, state):
        """Load `state`, another member's full checkpoint, into the running learner as a restarted
        process would restore it (a PBT transfer in process), on every rank.

        The whole state is loaded (weights, normalizers, optimizer, scaler, central value net):
        ranks given the weights alone would step apart. Compiled models load through the modules
        they wrap (`_uncompiled_models`). The learner keeps its epoch, frame and best reward (it
        writes into its own run directory). What belonged to the old policy starts over: the
        envs, its episodes and the RNN states.
        """
        best = self.last_mean_rewards
        with self._uncompiled_models():
            self.set_full_state_weights(state, set_epoch=False)
        self.last_mean_rewards = best
        self.reset_envs()
        envs = self.num_agents * self.num_actors
        self.init_current_rewards(envs, (envs, self.value_size))
        self.clear_stats(clean_rewards=False)
        if self.has_central_value and self.central_value_net.is_rnn:
            critic = self.central_value_net
            critic.rnn_states = [s.to(critic.ppo_device) for s in critic.model.get_default_rnn_state()]

    @contextlib.contextmanager
    def _uncompiled_models(self):
        """The actor-critic and central value models as the modules torch.compile wraps, for a
        load of checkpoint keys without '_orig_mod.' (`torch_ext.load_checkpoint` strips it), as
        a restarted process restores before the runner compiles. The compiled models share their
        parameters, so they compute with what was loaded."""
        holders = [self] + ([self.central_value_net] if self.has_central_value else [])
        models = [holder.model for holder in holders]
        for holder, model in zip(holders, models):
            holder.model = getattr(model, "_orig_mod", model)
        try:
            yield
        finally:
            for holder, model in zip(holders, models):
                holder.model = model

    # the config keys set_param changes in a running learner ('mini_epochs' also as mini_epochs_num)
    SET_PARAMS = ('learning_rate', 'entropy_coef', 'weight_decay', 'kl_threshold', 'mini_epochs', 'grad_norm',
                  'critic_coef', 'bounds_loss_coef', 'gamma', 'tau', 'e_clip')

    def get_param(self, param_name):
        if param_name == 'learning_rate':
            return self.last_lr
        if param_name in self.SET_PARAMS or param_name == 'mini_epochs_num':
            return getattr(self, 'mini_epochs_num' if param_name == 'mini_epochs' else param_name)
        raise NotImplementedError(f"Can't get param {param_name}")

    def set_param(self, param_name, param_value):
        """Change a hyperparameter of the running learner with its config key's meaning, and the config
        value with it (the next checkpoint's `config_hparams`). Keys: SET_PARAMS.

        Multi-GPU: call it on every rank with the same value. It runs no collective and decides on the
        configured LR schedule, so every rank changes the same values; ranks that step with different
        values desynchronize the DDP replicas for good, and a different mini_epochs hangs them.

        learning_rate: the LR under the identity schedule. Under linear, the schedule's start (rank 0
        runs it), and the current LR times new/old until its next step. Under adaptive, the adapted
        LR times new/old within [min_lr, max_lr], as a checkpoint restore does. entropy_coef under a
        linear entropy schedule: its start, and the current value times new/old. An old value of 0
        takes the new one.
        """
        key = 'mini_epochs' if param_name == 'mini_epochs_num' else param_name
        if key not in self.SET_PARAMS:
            raise NotImplementedError(
                f"Can't set param {param_name!r}; set_param supports {', '.join(self.SET_PARAMS)}")
        if key == 'learning_rate':
            new, old = float(param_value), float(self.config['learning_rate'])
            lr = new
            if self._configured_lr_schedule == 'adaptive':
                lr = self._rescaled_lr(self.last_lr, old, new)
            elif self._configured_lr_schedule == 'linear':
                lr = _rescaled(self.last_lr, old, new)
                if isinstance(self.scheduler, schedulers.LinearScheduler):
                    self.scheduler.start_lr = new
            self.config['learning_rate'] = new
            self.last_lr = lr
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
        elif key == 'entropy_coef':
            new, old = float(param_value), float(self.config['entropy_coef'])
            self.entropy_coef = _rescaled(self.entropy_coef, old, new) if self._linear_entropy else new
            self.config['entropy_coef'] = new
            if getattr(self.scheduler, 'apply_to_entropy', False):
                self.scheduler.start_entropy_coef = new
        elif key == 'weight_decay':
            self.weight_decay = self.config['weight_decay'] = float(param_value)
            optimizers.set_in_groups(self.optimizer, 'weight_decay', self.weight_decay)
        elif key == 'kl_threshold':
            # kept on every rank; only rank 0 runs an adaptive scheduler
            self.kl_threshold = self.config['kl_threshold'] = float(param_value)
            if isinstance(self.scheduler, schedulers.AdaptiveScheduler):
                self.scheduler.kl_threshold = self.kl_threshold
        else:
            # read at use time; mini_epochs is an int, every other value a float (YAML may hold ints)
            value = int(param_value) if key == 'mini_epochs' else float(param_value)
            setattr(self, 'mini_epochs_num' if key == 'mini_epochs' else key, value)
            self.config[key] = value

    def _preproc_obs(self, obs_batch):
        if type(obs_batch) is dict:
            obs_batch = copy.copy(obs_batch)
            for k, v in obs_batch.items():
                if v.dtype == torch.uint8:
                    obs_batch[k] = v.float() / 255.0
                else:
                    obs_batch[k] = v
        else:
            if obs_batch.dtype == torch.uint8:
                obs_batch = obs_batch.float() / 255.0
        return obs_batch

    def play_steps(self):
        update_list = self.update_list

        step_time = 0.0
        if self.mask_autoreset_rows:
            mb_valid = torch.ones(
                (self.horizon_length, self.num_actors * self.num_agents),
                dtype=torch.float32, device=self.ppo_device)

        for n in range(self.horizon_length):
            if self.use_action_masks:
                masks = self.vec_env.get_action_masks()
                res_dict = self.get_masked_action_values(self.obs, masks)
            else:
                res_dict = self.get_action_values(self.obs)
            self.experience_buffer.update_data('obses', n, self.obs['obs'])
            self.experience_buffer.update_data('dones', n, self.dones)
            if self.mask_autoreset_rows:
                prev_dones = self._autoreset_prev_dones
                if prev_dones is None:
                    prev_dones = torch.zeros_like(self.dones)
                mb_valid[n] = 1.0 - prev_dones.float()

            for k in update_list:
                self.experience_buffer.update_data(k, n, res_dict[k])
            if self.has_central_value:
                self.experience_buffer.update_data('states', n, self.obs['states'])

            step_time_start = time.perf_counter()
            self.obs, rewards, self.dones, infos = self.env_step(res_dict['actions'])
            if self.mask_autoreset_rows:
                self._autoreset_prev_dones = self.dones.clone()
            step_time_end = time.perf_counter()

            step_time += (step_time_end - step_time_start)

            shaped_rewards = self.rewards_shaper(rewards)
            if self.value_bootstrap and 'time_outs' in infos:
                shaped_rewards.add_(self.gamma * res_dict['values'] * self.cast_obs(infos['time_outs']).unsqueeze(1).float())

            self.experience_buffer.update_data('rewards', n, shaped_rewards)

            if self.mask_autoreset_rows:
                # rows whose previous step ended an episode are reset steps:
                # keep filler rewards/lengths out of the episode stats
                live_rows = mb_valid[n]
                self.current_rewards.add_(rewards * live_rows.unsqueeze(1))
                self.current_shaped_rewards.add_(shaped_rewards * live_rows.unsqueeze(1))
                self.current_lengths.add_(live_rows)
            else:
                self.current_rewards.add_(rewards)
                self.current_shaped_rewards.add_(shaped_rewards)
                self.current_lengths.add_(1)

            all_done_indices = self.dones.nonzero(as_tuple=False)
            env_done_indices = all_done_indices[::self.num_agents]

            self.game_rewards.update(self.current_rewards[env_done_indices])
            self.game_shaped_rewards.update(self.current_shaped_rewards[env_done_indices])
            self.game_lengths.update(self.current_lengths[env_done_indices])
            self.algo_observer.process_infos(infos, env_done_indices)

            not_dones_unsq = (1.0 - self.dones.float()).unsqueeze(1)

            self.current_rewards.mul_(not_dones_unsq)
            self.current_shaped_rewards.mul_(not_dones_unsq)
            self.current_lengths.mul_(not_dones_unsq.squeeze(1))

        last_values = self.get_values(self.obs)

        fdones = self.dones.float()
        mb_fdones = self.experience_buffer.tensor_dict['dones'].float()
        mb_values = self.experience_buffer.tensor_dict['values']
        mb_rewards = self.experience_buffer.tensor_dict['rewards']
        mb_advs = self.discount_values(fdones, last_values, mb_fdones, mb_values, mb_rewards)
        mb_returns = mb_advs + mb_values

        batch_dict = self.experience_buffer.get_transformed_list(swap_and_flatten01, self.tensor_list)
        batch_dict['returns'] = swap_and_flatten01(mb_returns)
        batch_dict['played_frames'] = self.batch_size
        batch_dict['step_time'] = step_time
        if self.mask_autoreset_rows:
            batch_dict['rnn_masks'] = swap_and_flatten01(mb_valid)

        return batch_dict

    def play_steps_rnn(self):
        update_list = self.update_list
        mb_rnn_states = self.mb_rnn_states
        step_time = 0.0
        if self.mask_autoreset_rows:
            mb_valid = torch.ones(
                (self.horizon_length, self.num_actors * self.num_agents),
                dtype=torch.float32, device=self.ppo_device)

        for n in range(self.horizon_length):
            if n % self.seq_length == 0:
                for s, mb_s in zip(self.rnn_states, mb_rnn_states):
                    mb_s[n // self.seq_length, :, :, :] = s

            if self.has_central_value:
                self.central_value_net.pre_step_rnn(n)

            if self.use_action_masks:
                masks = self.vec_env.get_action_masks()
                res_dict = self.get_masked_action_values(self.obs, masks)
            else:
                res_dict = self.get_action_values(self.obs)

            self.rnn_states = res_dict['rnn_states']
            self.experience_buffer.update_data('obses', n, self.obs['obs'])
            self.experience_buffer.update_data('dones', n, self.dones.byte())
            if self.mask_autoreset_rows:
                prev_dones = self._autoreset_prev_dones
                if prev_dones is None:
                    prev_dones = torch.zeros_like(self.dones)
                mb_valid[n] = 1.0 - prev_dones.float()
                if self.zero_rnn_on_done:
                    # this row is a filler reset row for envs with prev_dones:
                    # its forward pass just absorbed the dead episode's terminal
                    # obs into the freshly zeroed state — re-zero so the first
                    # real row of the new episode starts from a clean state
                    reset_idx = prev_dones.nonzero(as_tuple=False)
                    if len(reset_idx) > 0:
                        for s in self.rnn_states:
                            s[:, reset_idx, :] = 0
                        if self.has_central_value:
                            # get_action_values advanced the central critic's
                            # states on the same filler obs — re-zero them too
                            self.central_value_net.post_step_rnn(reset_idx)

            for k in update_list:
                self.experience_buffer.update_data(k, n, res_dict[k])
            if self.has_central_value:
                self.experience_buffer.update_data('states', n, self.obs['states'])

            step_time_start = time.perf_counter()
            self.obs, rewards, self.dones, infos = self.env_step(res_dict['actions'])
            if self.mask_autoreset_rows:
                self._autoreset_prev_dones = self.dones.clone()
            step_time_end = time.perf_counter()

            step_time += (step_time_end - step_time_start)

            shaped_rewards = self.rewards_shaper(rewards)

            if self.value_bootstrap and 'time_outs' in infos:
                shaped_rewards.add_(self.gamma * res_dict['values'] * self.cast_obs(infos['time_outs']).unsqueeze(1).float())

            self.experience_buffer.update_data('rewards', n, shaped_rewards)

            if self.mask_autoreset_rows:
                # rows whose previous step ended an episode are reset steps:
                # keep filler rewards/lengths out of the episode stats
                live_rows = mb_valid[n]
                self.current_rewards.add_(rewards * live_rows.unsqueeze(1))
                self.current_shaped_rewards.add_(shaped_rewards * live_rows.unsqueeze(1))
                self.current_lengths.add_(live_rows)
            else:
                self.current_rewards.add_(rewards)
                self.current_shaped_rewards.add_(shaped_rewards)
                self.current_lengths.add_(1)
            all_done_indices = self.dones.nonzero(as_tuple=False)
            env_done_indices = all_done_indices[::self.num_agents]

            if len(all_done_indices) > 0:
                if self.zero_rnn_on_done:
                    for s in self.rnn_states:
                        s[:, all_done_indices, :] = 0
                if self.has_central_value:
                    self.central_value_net.post_step_rnn(all_done_indices)

            self.game_rewards.update(self.current_rewards[env_done_indices])
            self.game_shaped_rewards.update(self.current_shaped_rewards[env_done_indices])
            self.game_lengths.update(self.current_lengths[env_done_indices])
            self.algo_observer.process_infos(infos, env_done_indices)

            not_dones_unsq = (1.0 - self.dones.float()).unsqueeze(1)

            self.current_rewards.mul_(not_dones_unsq)
            self.current_shaped_rewards.mul_(not_dones_unsq)
            self.current_lengths.mul_(not_dones_unsq.squeeze(1))

        last_values = self.get_values(self.obs)

        fdones = self.dones.float()
        mb_fdones = self.experience_buffer.tensor_dict['dones'].float()

        mb_values = self.experience_buffer.tensor_dict['values']
        mb_rewards = self.experience_buffer.tensor_dict['rewards']
        mb_advs = self.discount_values(fdones, last_values, mb_fdones, mb_values, mb_rewards)
        mb_returns = mb_advs + mb_values
        batch_dict = self.experience_buffer.get_transformed_list(swap_and_flatten01, self.tensor_list)

        batch_dict['returns'] = swap_and_flatten01(mb_returns)
        batch_dict['played_frames'] = self.batch_size
        if self.mask_autoreset_rows:
            batch_dict['rnn_masks'] = swap_and_flatten01(mb_valid)
            if self.zero_rnn_on_done:
                # batch 'dones' feeds ONLY the RNN state-reset path at train
                # time (GAE above consumed the pure buffer copy): also fire the
                # reset ENTERING the first real row after a filler reset row,
                # mirroring the rollout-side re-zero of the absorbed state
                rnn_dones = self.experience_buffer.tensor_dict['dones'].clone()
                garbage = (mb_valid == 0.0)
                rnn_dones[1:] = torch.maximum(
                    rnn_dones[1:], garbage[:-1].to(rnn_dones.dtype))
                batch_dict['dones'] = swap_and_flatten01(rnn_dones)
        states = []
        for mb_s in mb_rnn_states:
            t_size = mb_s.size()[0] * mb_s.size()[2]
            h_size = mb_s.size()[3]
            states.append(mb_s.permute(1, 2, 0, 3).reshape(-1, t_size, h_size))

        batch_dict['rnn_states'] = states
        batch_dict['step_time'] = step_time

        return batch_dict


class DiscreteA2CBase(A2CBase):

    def __init__(self, base_name, params):
        A2CBase.__init__(self, base_name, params)
        if self.config.get('kl_schedule_source', 'reference') != 'reference':
            raise ValueError("kl_schedule_source='optimizer_step' currently requires a continuous policy")

        batch_size = self.num_agents * self.num_actors
        action_space = self.env_info['action_space']
        action_space_type = type(action_space).__name__
        if action_space_type == 'Discrete':
            self.actions_shape = (self.horizon_length, batch_size)
            self.actions_num = action_space.n
            self.is_multi_discrete = False
        elif action_space_type == 'Tuple':
            self.actions_shape = (self.horizon_length, batch_size, len(action_space))
            self.actions_num = [action.n for action in action_space]
            self.is_multi_discrete = True
        else:
            raise ValueError(f"Unsupported action space type for DiscreteA2CBase: {type(action_space)}")
        self.is_discrete = True

    def init_tensors(self):
        A2CBase.init_tensors(self)
        self.update_list = ['actions', 'neglogpacs', 'values']
        if self.use_action_masks:
            self.update_list += ['action_masks']
        self.tensor_list = self.update_list + ['obses', 'states', 'dones']

    def train_epoch(self):
        super().train_epoch()

        self.set_eval()
        play_time_start = time.perf_counter()

        with torch.no_grad():
            if self.is_rnn:
                batch_dict = self.play_steps_rnn()
            else:
                batch_dict = self.play_steps()

        self.set_train()

        play_time_end = time.perf_counter()
        update_time_start = time.perf_counter()
        rnn_masks = batch_dict.get('rnn_masks', None)

        self.curr_frames = batch_dict.pop('played_frames')
        self.prepare_dataset(batch_dict)
        self.algo_observer.after_steps()

        a_losses = []
        c_losses = []
        entropies = []
        kls = []
        if self.has_central_value:
            self.train_central_value()

        for mini_ep in range(0, self.mini_epochs_num):
            ep_kls = []
            stepped_kls = []  # KLs of the steps the optimizer took (fp16 skips some)
            self.dataset.apply_permutation()
            for i in range(len(self.dataset)):
                a_loss, c_loss, entropy, kl, last_lr, lr_mul = self.train_actor_critic(self.dataset[i])
                a_losses.append(a_loss)
                c_losses.append(c_loss)
                ep_kls.append(kl)
                if not self.step_skipped:
                    stepped_kls.append(kl)
                entropies.append(entropy)

            # honors multi_gpu_scheduler_kl: 'global' (default) all-reduces the
            # mean KL exactly as before; 'local' steps on rank 0's estimate and
            # skips the collective (lr is broadcast from rank 0 either way, so
            # ranks stay consistent; the logged KL is then rank 0's local mean)
            # every rank skips the same steps, so the branch and its
            # collectives stay aligned across ranks
            av_kls = self._kl_for_lr_schedule(torch_ext.mean_list(stepped_kls or ep_kls))
            if stepped_kls:
                self.last_lr, self.entropy_coef = self.scheduler.update(self.last_lr, self.entropy_coef, self.epoch_num, self.frame, av_kls.item())
                self.update_lr(self.last_lr)
            kls.append(av_kls)
            self.diagnostics.mini_epoch(self, mini_ep)
            if self.normalize_input:
                self.model.running_mean_std.eval() # don't need to update statistics more than one miniepoch

        self.sync_running_stats()
        update_time_end = time.perf_counter()
        play_time = play_time_end - play_time_start
        update_time = update_time_end - update_time_start
        total_time = update_time_end - play_time_start

        return batch_dict['step_time'], play_time, update_time, total_time, a_losses, c_losses, entropies, kls, last_lr, lr_mul

    def prepare_dataset(self, batch_dict):
        rnn_masks = batch_dict.get('rnn_masks', None)
        returns = batch_dict['returns']
        values = batch_dict['values']
        actions = batch_dict['actions']
        neglogpacs = batch_dict['neglogpacs']
        dones = batch_dict['dones']
        rnn_states = batch_dict.get('rnn_states', None)

        obses = batch_dict['obses']
        advantages = returns - values

        if self.normalize_value:
            if rnn_masks is not None:
                # autoreset filler rows carry meaningless returns (their GAE
                # delta uses a bogus value target): update the normalizer's
                # statistics from valid rows only, then normalize everything
                valid = rnn_masks.bool()
                self.value_mean_std.update_stats(values[valid])
                self.value_mean_std.update_stats(returns[valid])
                self.value_mean_std.eval()
                values = self.value_mean_std(values)
                returns = self.value_mean_std(returns)
            else:
                self.value_mean_std.update_stats(values)
                self.value_mean_std.update_stats(returns)
                self.value_mean_std.eval()
                # Old predictions and targets must share the final statistics,
                # especially when value clipping compares their differences.
                values = self.value_mean_std(values)
                returns = self.value_mean_std(returns)

        advantages = torch.sum(advantages, axis=1)

        if self.normalize_advantage:
            if rnn_masks is not None:
                if self.normalize_rms_advantage:
                    advantages = self.advantage_mean_std(advantages, mask=rnn_masks)
                else:
                    advantages = torch_ext.normalization_with_masks(advantages, rnn_masks)
            else:
                if self.normalize_rms_advantage:
                    advantages = self.advantage_mean_std(advantages)
                else:
                    advantages = common_losses.normalize_advantage(advantages)

        dataset_dict = {}
        dataset_dict['old_values'] = values
        dataset_dict['old_logp_actions'] = neglogpacs
        dataset_dict['advantages'] = advantages
        dataset_dict['returns'] = returns
        dataset_dict['actions'] = actions
        dataset_dict['obs'] = obses
        dataset_dict['dones'] = dones
        dataset_dict['rnn_states'] = rnn_states
        dataset_dict['rnn_masks'] = rnn_masks

        if self.use_action_masks:
            dataset_dict['action_masks'] = batch_dict['action_masks']

        self.dataset.update_values_dict(dataset_dict)
        if self.has_central_value:
            dataset_dict = {}
            dataset_dict['old_values'] = values
            dataset_dict['advantages'] = advantages
            dataset_dict['returns'] = returns
            dataset_dict['actions'] = actions
            dataset_dict['dones'] = dones
            dataset_dict['obs'] = batch_dict['states']
            dataset_dict['rnn_masks'] = rnn_masks
            self.central_value_net.update_dataset(dataset_dict)

    def train(self):
        self.init_tensors()
        self.mean_rewards = -float('inf')  # last_mean_rewards (best-ever watermark) is deliberately NOT reset here
        start_time = time.perf_counter()
        total_time = 0
        rep_count = 0

        self.obs = self.env_reset()

        self.setup_multi_gpu()

        while True:
            epoch_num = self.update_epoch()
            step_time, play_time, update_time, sum_time, a_losses, c_losses, entropies, kls, last_lr, lr_mul = self.train_epoch()

            # cleaning memory to optimize space
            self.dataset.update_values_dict(None)
            total_time += sum_time
            curr_frames = self.curr_frames * self.world_size if self.multi_gpu else self.curr_frames
            self.frame += curr_frames
            exit_reason = None

            if self.global_rank == 0:
                self.diagnostics.epoch(self, current_epoch=epoch_num)
                scaled_time = self.num_agents * sum_time
                scaled_play_time = self.num_agents * play_time

                frame = self.frame // self.num_agents

                print_statistics(self.print_stats, curr_frames, step_time, scaled_play_time, scaled_time, 
                                epoch_num, self.max_epochs, frame, self.max_frames)

                self.write_stats(total_time, epoch_num, step_time, play_time, update_time,
                                a_losses, c_losses, entropies, kls, last_lr, lr_mul, frame, 
                                scaled_time, scaled_play_time, curr_frames)

                self.algo_observer.after_print_stats(frame, epoch_num, total_time)

                if self.game_rewards.current_size > 0:
                    mean_rewards = self.game_rewards.get_mean()
                    mean_shaped_rewards = self.game_shaped_rewards.get_mean()
                    mean_lengths = self.game_lengths.get_mean()
                    self.mean_rewards = mean_rewards[0]

                    for i in range(self.value_size):
                        rewards_name = 'rewards' if i == 0 else 'rewards{0}'.format(i)
                        self.writer.add_scalar(rewards_name + '/step'.format(i), mean_rewards[i], frame)
                        self.writer.add_scalar(rewards_name + '/iter'.format(i), mean_rewards[i], epoch_num)
                        self.writer.add_scalar(rewards_name + '/time'.format(i), mean_rewards[i], total_time)
                        self.writer.add_scalar('shaped_' + rewards_name + '/step'.format(i), mean_shaped_rewards[i], frame)
                        self.writer.add_scalar('shaped_' + rewards_name + '/iter'.format(i), mean_shaped_rewards[i], epoch_num)
                        self.writer.add_scalar('shaped_' + rewards_name + '/time'.format(i), mean_shaped_rewards[i], total_time)

                    self.writer.add_scalar('episode_lengths/step', mean_lengths, frame)
                    self.writer.add_scalar('episode_lengths/iter', mean_lengths, epoch_num)
                    self.writer.add_scalar('episode_lengths/time', mean_lengths, total_time)

                    if self.has_self_play_config:
                        self.self_play_manager.update(self)

                    # removed equal signs (i.e. "rew=") from the checkpoint name since it messes with hydra CLI parsing
                    checkpoint_name = self.config['name'] + '_ep_' + str(epoch_num) + '_rew_' + str(mean_rewards[0])

                    if self.save_freq > 0:
                        if epoch_num % self.save_freq == 0:
                            self.save(os.path.join(self.nn_dir, 'last_' + checkpoint_name))

                    if mean_rewards[0] > self.last_mean_rewards and epoch_num >= self.save_best_after:
                        print('saving next best rewards: ', mean_rewards)
                        self.last_mean_rewards = mean_rewards[0]
                        self.save(os.path.join(self.nn_dir, self.config['name']))

                        if 'score_to_win' in self.config:
                            if self.last_mean_rewards > self.config['score_to_win']:
                                print('Maximum reward achieved. Network won!')
                                self.save(os.path.join(self.nn_dir, checkpoint_name))
                                exit_reason = 'score_to_win'

                if epoch_num >= self.max_epochs and self.max_epochs != -1:
                    if self.game_rewards.current_size == 0:
                        print('WARNING: Max epochs reached before any env terminated at least once')
                        mean_rewards = -np.inf

                    self.save(os.path.join(self.nn_dir, 'last_' + self.config['name'] + '_ep_' + str(epoch_num) \
                        + '_rew_' + str(mean_rewards).replace('[', '_').replace(']', '_')))
                    print('MAX EPOCHS NUM!')
                    exit_reason = exit_reason or 'max_epochs'

                if self.frame >= self.max_frames and self.max_frames != -1:
                    if self.game_rewards.current_size == 0:
                        print('WARNING: Max frames reached before any env terminated at least once')
                        mean_rewards = -np.inf

                    self.save(os.path.join(self.nn_dir, 'last_' + self.config['name'] + '_frame_' + str(self.frame) \
                        + '_rew_' + str(mean_rewards).replace('[', '_').replace(']', '_')))
                    print('MAX FRAMES NUM!')
                    exit_reason = exit_reason or 'max_frames'

                if exit_reason is None and self.stop_fn is not None and self.stop_fn(self):
                    self.save(os.path.join(self.nn_dir, 'last_' + self.config['name'] + '_custom_stop_ep_' + str(epoch_num)))
                    print('Custom stop callback returned True. Stopping training.')
                    exit_reason = 'stop_fn'

                update_time = 0

            exit_reason = self._sync_exit_reason(exit_reason)
            if exit_reason is not None:
                self.algo_observer.after_train(exit_reason)
                return self.last_mean_rewards, epoch_num


class ContinuousA2CBase(A2CBase):

    def __init__(self, base_name, params):
        A2CBase.__init__(self, base_name, params)

        # Preserve the historical moving KL reference by default. The rollout
        # option measures total drift against the policy that collected the
        # batch, matching the reference used by PPO's likelihood ratio.
        self.kl_reference = self.config.get('kl_reference', 'previous_mini_epoch')
        if self.kl_reference not in ('previous_mini_epoch', 'rollout'):
            raise ValueError(
                f"kl_reference must be 'previous_mini_epoch' or 'rollout', got '{self.kl_reference}'")

        # The historical signal measures drift BEFORE the optimizer step,
        # against either the rollout or the preceding mini-epoch. An optional
        # matched pre/post forward measures the actual optimizer step instead.
        self.kl_schedule_source = self.config.get('kl_schedule_source', 'reference')
        if self.kl_schedule_source not in ('reference', 'optimizer_step'):
            raise ValueError(
                "kl_schedule_source must be 'reference' or 'optimizer_step', "
                f"got '{self.kl_schedule_source}'")

        self.is_discrete = False
        action_space = self.env_info['action_space']
        self.actions_num = action_space.shape[0]
        self.bounds_loss_coef = self.config.get('bounds_loss_coef', None)

        self.clip_actions = self.config.get('clip_actions', True)

        # todo introduce device instead of cuda()
        self.actions_low = torch.from_numpy(action_space.low.copy()).float().to(self.ppo_device)
        self.actions_high = torch.from_numpy(action_space.high.copy()).float().to(self.ppo_device)

    def preprocess_actions(self, actions):
        if self.clip_actions:
            clamped_actions = torch.clamp(actions, -1.0, 1.0)
            rescaled_actions = rescale_actions(self.actions_low, self.actions_high, clamped_actions)
        else:
            rescaled_actions = actions

        if not self.is_tensor_obses:
            rescaled_actions = rescaled_actions.cpu().numpy()

        return rescaled_actions

    def init_tensors(self):
        A2CBase.init_tensors(self)
        self.update_list = ['actions', 'neglogpacs', 'values', 'mus', 'sigmas']
        self.tensor_list = self.update_list + ['obses', 'states', 'dones']

    def train_epoch(self):
        super().train_epoch()

        self.set_eval()
        play_time_start = time.perf_counter()
        with torch.no_grad():
            if self.is_rnn:
                batch_dict = self.play_steps_rnn()
            else:
                batch_dict = self.play_steps()

        play_time_end = time.perf_counter()
        update_time_start = time.perf_counter()
        rnn_masks = batch_dict.get('rnn_masks', None)

        self.set_train()
        self.curr_frames = batch_dict.pop('played_frames')
        self.prepare_dataset(batch_dict)
        self.algo_observer.after_steps()
        if self.has_central_value:
            self.train_central_value()

        a_losses = []
        c_losses = []
        b_losses = []
        entropies = []
        kls = []

        schedule_kls = []
        applied_lrs = []
        for mini_ep in range(0, self.mini_epochs_num):
            ep_kls = []
            ep_schedule_kls = []
            stepped_kls = []  # reference KLs of the steps the optimizer took (fp16 skips some)
            for i in range(len(self.dataset)):
                a_loss, c_loss, entropy, kl, last_lr, lr_mul, cmu, csigma, b_loss = self.train_actor_critic(self.dataset[i])
                a_losses.append(a_loss)
                c_losses.append(c_loss)
                ep_kls.append(kl)
                # Keep info/kl's historical reference semantics. The signal
                # driving adaptation is logged separately, as are ALL rates
                # actually used, rather than just the final minibatch's rate.
                schedule_kl = getattr(self, 'kl_schedule_value', kl)
                applied_lrs.append(last_lr * lr_mul)
                entropies.append(entropy)
                if self.bounds_loss_coef is not None:
                    b_losses.append(b_loss)

                if self.kl_reference == 'previous_mini_epoch':
                    self.dataset.update_mu_sigma(cmu, csigma)
                if self.step_skipped:
                    continue
                stepped_kls.append(kl)
                if self.schedule_type == 'per_minibatch':
                    av_kls = self._kl_for_lr_schedule(schedule_kl.clone())
                    ep_schedule_kls.append(av_kls)
                    self.last_lr, self.entropy_coef = self.scheduler.update(self.last_lr, self.entropy_coef, self.epoch_num, self.frame, av_kls.item())
                    self.update_lr(self.last_lr)
                else:
                    ep_schedule_kls.append(schedule_kl)

            av_kls = torch_ext.mean_list(ep_kls)
            if self.multi_gpu:
                dist.all_reduce(av_kls, op=dist.ReduceOp.SUM)
                av_kls /= self.world_size
            # every rank skips the same steps, so the branches and their
            # collectives stay aligned across ranks
            if self.schedule_type == 'standard' and stepped_kls:
                if self.kl_schedule_source != 'reference':
                    schedule_kl = self._kl_for_lr_schedule(torch_ext.mean_list(ep_schedule_kls))
                elif len(stepped_kls) == len(ep_kls):
                    schedule_kl = av_kls
                else:
                    schedule_kl = torch_ext.mean_list(stepped_kls)
                    if self.multi_gpu:
                        dist.all_reduce(schedule_kl, op=dist.ReduceOp.SUM)
                        schedule_kl /= self.world_size
                self.last_lr, self.entropy_coef = self.scheduler.update(self.last_lr, self.entropy_coef, self.epoch_num, self.frame, schedule_kl.item())
                self.update_lr(self.last_lr)
                schedule_kls.append(schedule_kl)
            elif ep_schedule_kls:
                schedule_kls.append(torch_ext.mean_list(ep_schedule_kls))

            kls.append(av_kls)
            self.diagnostics.mini_epoch(self, mini_ep)
            if self.normalize_input:
                self.model.running_mean_std.eval() # don't need to update statistics more than one miniepoch

        self.sync_running_stats()
        min_lr, max_lr = self.min_lr, self.max_lr
        self.scheduler_stats = {
            'scheduler_kl': torch_ext.mean_list(schedule_kls).item() if schedule_kls else float('nan'),
            'lr_mean': sum(applied_lrs) / len(applied_lrs),
            'lr_min': min(applied_lrs),
            'lr_max': max(applied_lrs),
            'lr_at_min_fraction': sum(abs(lr - min_lr) <= 1e-12 for lr in applied_lrs) / len(applied_lrs),
            'lr_at_max_fraction': sum(abs(lr - max_lr) <= 1e-12 for lr in applied_lrs) / len(applied_lrs),
        }
        update_time_end = time.perf_counter()
        play_time = play_time_end - play_time_start
        update_time = update_time_end - update_time_start
        total_time = update_time_end - play_time_start

        return batch_dict['step_time'], play_time, update_time, total_time, a_losses, c_losses, b_losses, entropies, kls, last_lr, lr_mul

    def prepare_dataset(self, batch_dict):
        obses = batch_dict['obses']
        returns = batch_dict['returns']
        dones = batch_dict['dones']
        values = batch_dict['values']
        actions = batch_dict['actions']
        neglogpacs = batch_dict['neglogpacs']
        mus = batch_dict['mus']
        sigmas = batch_dict['sigmas']
        rnn_states = batch_dict.get('rnn_states', None)
        rnn_masks = batch_dict.get('rnn_masks', None)

        advantages = returns - values

        if self.normalize_value:
            if self.config.get('freeze_critic', False):
                self.value_mean_std.eval()
                values = self.value_mean_std(values)
                returns = self.value_mean_std(returns)
            elif rnn_masks is not None:
                # autoreset filler rows carry meaningless returns (their GAE
                # delta uses a bogus value target): update the normalizer's
                # statistics from valid rows only, then normalize everything
                valid = rnn_masks.bool()
                self.value_mean_std.update_stats(values[valid])
                self.value_mean_std.update_stats(returns[valid])
                self.value_mean_std.eval()
                values = self.value_mean_std(values)
                returns = self.value_mean_std(returns)
            else:
                self.value_mean_std.update_stats(values)
                self.value_mean_std.update_stats(returns)
                self.value_mean_std.eval()
                # Use the same final statistics for old predictions and targets.
                values = self.value_mean_std(values)
                returns = self.value_mean_std(returns)

        advantages = torch.sum(advantages, axis=1)

        if self.normalize_advantage:
            if rnn_masks is not None:
                if self.normalize_rms_advantage:
                    advantages = self.advantage_mean_std(advantages, mask=rnn_masks)
                else:
                    advantages = torch_ext.normalization_with_masks(advantages, rnn_masks)
            else:
                if self.normalize_rms_advantage:
                    advantages = self.advantage_mean_std(advantages)
                else:
                    advantages = common_losses.normalize_advantage(advantages)

        dataset_dict = {}
        dataset_dict['old_values'] = values
        dataset_dict['old_logp_actions'] = neglogpacs
        dataset_dict['advantages'] = advantages
        dataset_dict['returns'] = returns
        dataset_dict['actions'] = actions
        dataset_dict['obs'] = obses
        dataset_dict['dones'] = dones
        dataset_dict['rnn_states'] = rnn_states
        dataset_dict['rnn_masks'] = rnn_masks
        dataset_dict['mu'] = mus
        dataset_dict['sigma'] = sigmas

        self.dataset.update_values_dict(dataset_dict)

        if self.has_central_value:
            dataset_dict = {}
            dataset_dict['old_values'] = values
            dataset_dict['advantages'] = advantages
            dataset_dict['returns'] = returns
            dataset_dict['actions'] = actions
            dataset_dict['obs'] = batch_dict['states']
            dataset_dict['dones'] = dones
            dataset_dict['rnn_masks'] = rnn_masks
            self.central_value_net.update_dataset(dataset_dict)

    def train(self):
        self.init_tensors()
        start_time = time.perf_counter()
        total_time = 0
        rep_count = 0
        self.obs = self.env_reset()
        self.curr_frames = self.batch_size_envs

        self.setup_multi_gpu()

        while True:
            epoch_num = self.update_epoch()
            step_time, play_time, update_time, sum_time, a_losses, c_losses, b_losses, entropies, kls, last_lr, lr_mul = self.train_epoch()
            total_time += sum_time
            curr_frames = self.curr_frames * self.world_size if self.multi_gpu else self.curr_frames
            self.frame += curr_frames
            frame = self.frame // self.num_agents

            # cleaning memory to optimize space
            self.dataset.update_values_dict(None)
            exit_reason = None

            if self.global_rank == 0:
                self.diagnostics.epoch(self, current_epoch=epoch_num)
                # do we need scaled_time?
                scaled_time = self.num_agents * sum_time
                scaled_play_time = self.num_agents * play_time

                print_statistics(self.print_stats, curr_frames, step_time, scaled_play_time, scaled_time, 
                                epoch_num, self.max_epochs, frame, self.max_frames)

                self.write_stats(total_time, epoch_num, step_time, play_time, update_time,
                                a_losses, c_losses, entropies, kls, last_lr, lr_mul, frame,
                                scaled_time, scaled_play_time, curr_frames)

                if len(b_losses) > 0:
                    self.writer.add_scalar('losses/bounds_loss', torch_ext.mean_list(b_losses).item(), frame)

                if self.game_rewards.current_size > 0:
                    mean_rewards = self.game_rewards.get_mean()
                    mean_shaped_rewards = self.game_shaped_rewards.get_mean()
                    mean_lengths = self.game_lengths.get_mean()
                    self.mean_rewards = mean_rewards[0]

                    for i in range(self.value_size):
                        rewards_name = 'rewards' if i == 0 else 'rewards{0}'.format(i)
                        self.writer.add_scalar(rewards_name + '/step'.format(i), mean_rewards[i], frame)
                        self.writer.add_scalar(rewards_name + '/iter'.format(i), mean_rewards[i], epoch_num)
                        self.writer.add_scalar(rewards_name + '/time'.format(i), mean_rewards[i], total_time)
                        self.writer.add_scalar('shaped_' + rewards_name + '/step'.format(i), mean_shaped_rewards[i], frame)
                        self.writer.add_scalar('shaped_' + rewards_name + '/iter'.format(i), mean_shaped_rewards[i], epoch_num)
                        self.writer.add_scalar('shaped_' + rewards_name + '/time'.format(i), mean_shaped_rewards[i], total_time)

                    self.writer.add_scalar('episode_lengths/step', mean_lengths, frame)
                    self.writer.add_scalar('episode_lengths/iter', mean_lengths, epoch_num)
                    self.writer.add_scalar('episode_lengths/time', mean_lengths, total_time)

                    if self.has_self_play_config:
                        self.self_play_manager.update(self)

                    checkpoint_name = self.config['name'] + '_ep_' + str(epoch_num) + '_rew_' + str(mean_rewards[0])

                    if self.save_freq > 0:
                        if epoch_num % self.save_freq == 0:
                            self.save(os.path.join(self.nn_dir, 'last_' + checkpoint_name))

                    if mean_rewards[0] > self.last_mean_rewards and epoch_num >= self.save_best_after:
                        print('saving next best rewards: ', mean_rewards)
                        self.last_mean_rewards = mean_rewards[0]
                        self.save(os.path.join(self.nn_dir, self.config['name']))

                        if 'score_to_win' in self.config:
                            if self.last_mean_rewards > self.config['score_to_win']:
                                print('Maximum reward achieved. Network won!')
                                self.save(os.path.join(self.nn_dir, checkpoint_name))
                                exit_reason = 'score_to_win'

                if epoch_num >= self.max_epochs and self.max_epochs != -1:
                    if self.game_rewards.current_size == 0:
                        print('WARNING: Max epochs reached before any env terminated at least once')
                        mean_rewards = -np.inf

                    self.save(os.path.join(self.nn_dir, 'last_' + self.config['name'] + '_ep_' + str(epoch_num) \
                        + '_rew_' + str(mean_rewards).replace('[', '_').replace(']', '_')))
                    print('MAX EPOCHS NUM!')
                    exit_reason = exit_reason or 'max_epochs'

                if self.frame >= self.max_frames and self.max_frames != -1:
                    if self.game_rewards.current_size == 0:
                        print('WARNING: Max frames reached before any env terminated at least once')
                        mean_rewards = -np.inf

                    self.save(os.path.join(self.nn_dir, 'last_' + self.config['name'] + '_frame_' + str(self.frame) \
                        + '_rew_' + str(mean_rewards).replace('[', '_').replace(']', '_')))
                    print('MAX FRAMES NUM!')
                    exit_reason = exit_reason or 'max_frames'

                if exit_reason is None and self.stop_fn is not None and self.stop_fn(self):
                    self.save(os.path.join(self.nn_dir, 'last_' + self.config['name'] + '_custom_stop_ep_' + str(epoch_num)))
                    print('Custom stop callback returned True. Stopping training.')
                    exit_reason = 'stop_fn'

                update_time = 0

            exit_reason = self._sync_exit_reason(exit_reason)
            if exit_reason is not None:
                self.algo_observer.after_train(exit_reason)
                return self.last_mean_rewards, epoch_num
