"""AMP (adversarial motion priors) on rl_games' PPO: the discriminator loop of MimicKit.

Reference: github.com/xbpeng/MimicKit, `mimickit/learning/amp_agent.py`. The policy side is `A2CAgent`;
this class adds what MimicKit's `AMPAgent` adds to its PPO agent:

  rollout      the env's discriminator observation of every step is kept (`infos['disc_obs']`)
  reward       task_reward_weight * task + disc_reward_weight * style, style = -log(1 - D) * scale
  after PPO    reference windows are fetched, some agent rows go to a replay buffer, the discriminator takes
               its own optimizer steps (cross entropy, gradient penalty on both sides, logit regularisation),
               and the discriminator's observation normalizer is updated

What the environment has to provide:

  env_info['disc_obs_space']        gym Box of shape (D,)
  infos['disc_obs']                 [num_actors * num_agents, D] at every step, rows as the observation rows:
                                    the window ending at the state the step produced, before any reset
  vec_env.fetch_disc_obs_demo(n)    [n, D] reference windows

Beside MimicKit's loop the class has what a run that starts from a trained policy needed (all off by default):
the policy held still after a restore while the critic catches up (`restore_warmup_epochs`), a share of every
step for the actor and for `skills_actor`'s head (`controller_lr_scale`, `controller_inputs`,
`controller_hold_epochs`, `head_lr_scale`), and the readout `grad_agreement`.

Settings are the dict `config['amp']`, see `AMP_DEFAULTS`.
"""

import math
import time

import torch

from rl_games.algos_torch import a2c_continuous
from rl_games.algos_torch.amp import Discriminator, DiscReplayBuffer, disc_loss, disc_reward
from rl_games.algos_torch.running_mean_std import RunningMeanStd
from rl_games.common.held_noise import hold_noise, lasting_noise

# MimicKit's data/agents/amp_task_humanoid_agent.yaml
AMP_DEFAULTS = {
    'disc_units': [1024, 512],
    'disc_optimizer': 'sgd',          # 'sgd' (momentum 0.9) or 'adam' (AdamW)
    'disc_learning_rate': 2.5e-4,
    'disc_weight_decay': 1e-4,
    'disc_epochs': 2,
    'disc_minibatch_size': None,      # None: the PPO minibatch size
    'disc_buffer_size': 200000,       # replay of past agent rows
    'disc_replay_samples': 1000,      # rows of each rollout that go to the replay once it is full
    'disc_logit_reg': 0.01,
    'disc_grad_penalty': 5.0,
    'disc_reward_scale': 2.0,
    'task_reward_weight': 0.5,
    'disc_reward_weight': 0.5,
    # {to, start_frame, frames}: from `start_frame`, over `frames` frames, the style weight goes in a straight line
    # from `disc_reward_weight` to `to`. None: it stays.
    'disc_reward_schedule': None,
    # rl_games' `fixed_sigma: True` is one std per action that is still trained. True here stops training it,
    # which is MimicKit's `actor_std_type: FIXED` (the std stays at its `sigma_init`).
    'freeze_sigma': False,
    # MimicKit's `norm_adv_clip` (4.0 there): normalised advantages are clamped to +- this. Without it one rare
    # huge reward (a goal) can own an update and wreck the policy. None: no clamp, as rl_games' PPO.
    'norm_adv_clip': None,
    # The steps an actor keeps its random numbers for, each actor at its own time (`common.held_noise`): a try that
    # lasts long enough for something to come of it. An action still comes with its own probability, as if its noise
    # were new, which pushes the policy along noise its observation gives away: `noise_keep` does not. 1: every step
    # draws anew.
    'noise_hold': 1,
    # Noise that fades instead: the share of its noise an actor keeps from step to step (`common.held_noise`,
    # `lasting_noise`). PPO sees only what each step adds (the policy's sigma); the std in play is
    # sigma / sqrt(1 - noise_keep^2). 0: off.
    'noise_keep': 0.0,
    # Epochs after a restore in which the policy does not train (its learning rate is 0) while rollouts go on
    # and the discriminator and its replay train. A restored run starts with every env freshly reset and an
    # empty replay, a state distribution the run never trains on otherwise, and the first policy updates on it
    # can be huge. Give it at least one episode's worth of epochs. 0: train at once.
    'restore_warmup_epochs': 0,
    # For a run that starts from a pretrained controller: every optimiser step of the actor's weights
    # (`actor_mlp`, `mu`) is this share of the full step (0 freezes them; 1: off). The critic and the
    # discriminator take the full step. With `controller_inputs: n` the first layer's columns from input n on
    # (inputs the controller did not have) take the full step too. For Adam without weight decay this is a
    # learning rate per weight. With a shared trunk the critic's trunk is the actor's and is scaled with it.
    'controller_lr_scale': 1.0,
    'controller_inputs': None,
    # In the run's first epochs (counted as rl_games counts them: a restore carries the count on) the same weights
    # take no step at all, and `controller_lr_scale` after that. For a run whose critic and discriminator are new:
    # they learn what the pretrained actor is worth before their first guesses can move it. 0: no hold.
    'controller_hold_epochs': 0,
    # The same for the head of the network `skills_actor` (`high_mlp`, `high_out`: what names the skill): the share
    # of every step it takes. With a team network beside it (`skills.team_units`) the head can be kept nearly
    # still while the new network takes the full step. 1: off.
    'head_lr_scale': 1.0,
    # A readout, no effect on training. While a restored policy is held (`restore_warmup_epochs`) its weights do not
    # move, so the gradients of an epoch's minibatches (different envs) estimate one and the same gradient. Their
    # mean cosine, by part of the policy (`actor`: actor_mlp and mu; `head`: skills_actor's head), is written to
    # `info/grad_agreement_<part>` and printed: near 0 the steps are noise, and a tuned policy is walked downhill.
    'grad_agreement': False,
}

# The parts of a policy the settings above name, by the prefix of their weights' names (`skills_actor` has the
# head that names the skill and the team network).
GRAD_PARTS = {'actor': ('a2c_network.actor_mlp.', 'a2c_network.mu.'), 'head': ('a2c_network.high_',),
              'team': ('a2c_network.team_',)}


def mean_cosine(vectors):
    """The mean cosine over all pairs of these vectors; None for fewer than two or with a zero vector among them."""
    if len(vectors) < 2:
        return None
    rows = torch.stack([v.flatten().double() for v in vectors])
    norms = rows.norm(dim=-1)
    if bool((norms == 0).any()):
        return None
    cos = (rows / norms[:, None]) @ (rows / norms[:, None]).T
    n = len(vectors)
    return float((cos.sum() - cos.diagonal().sum()) / (n * (n - 1)))

DISC_INFO_KEYS = ('disc_loss', 'disc_grad_penalty', 'disc_agent_acc', 'disc_demo_acc', 'disc_agent_logit',
                  'disc_demo_logit', 'disc_logit_loss')


class AMPAgent(a2c_continuous.A2CAgent):

    def __init__(self, base_name, params):
        config = params['config']
        if config.get('multi_gpu', False):
            raise NotImplementedError('amp_continuous does not support multi_gpu yet')
        amp = dict(config.get('amp') or {})
        unknown = sorted(set(amp) - set(AMP_DEFAULTS))
        if unknown:
            raise ValueError(f"unknown amp settings {unknown}; known: {sorted(AMP_DEFAULTS)}")
        self.amp_config = {**AMP_DEFAULTS, **amp}

        super().__init__(base_name, params)

        if self.mask_autoreset_rows:
            raise NotImplementedError('amp_continuous needs an env that resets within the step (same_step autoreset)')
        if self.value_size != 1:
            raise NotImplementedError('amp_continuous supports a single value head')
        disc_obs_space = self.env_info.get('disc_obs_space')
        if disc_obs_space is None:
            raise ValueError("amp_continuous needs env_info['disc_obs_space'] (the discriminator observation space)")
        if not hasattr(self.vec_env, 'fetch_disc_obs_demo'):
            raise ValueError('amp_continuous needs vec_env.fetch_disc_obs_demo(n) (reference observation windows)')
        self.disc_obs_dim = int(disc_obs_space.shape[0])
        if self.amp_config['freeze_sigma']:
            sigma = getattr(self.model.a2c_network, 'sigma', None)
            if not isinstance(sigma, torch.nn.Parameter):
                raise ValueError('amp freeze_sigma needs a state-independent sigma (network fixed_sigma: True)')
            sigma.requires_grad_(False)

        cfg = self.amp_config
        self.task_reward_weight = float(cfg['task_reward_weight'])
        self.disc_reward_weight = float(cfg['disc_reward_weight'])
        self.disc_reward_schedule = self._checked_disc_reward_schedule(cfg['disc_reward_schedule'])
        self.disc_reward_scale = float(cfg['disc_reward_scale'])
        self.disc_epochs = int(cfg['disc_epochs'])
        self.disc_minibatch_size = int(cfg['disc_minibatch_size'] or self.minibatch_size)
        self.disc_replay_samples = int(cfg['disc_replay_samples'])

        self.disc = Discriminator(self.disc_obs_dim, cfg['disc_units']).to(self.ppo_device)
        self.disc_obs_norm = RunningMeanStd((self.disc_obs_dim,)).to(self.ppo_device)
        self.disc_obs_norm.eval()
        lr, weight_decay = float(cfg['disc_learning_rate']), float(cfg['disc_weight_decay'])
        if cfg['disc_optimizer'] == 'sgd':
            self.disc_optimizer = torch.optim.SGD(self.disc.parameters(), lr, momentum=0.9, weight_decay=weight_decay)
        elif cfg['disc_optimizer'] == 'adam':
            self.disc_optimizer = torch.optim.AdamW(self.disc.parameters(), lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"amp disc_optimizer must be 'sgd' or 'adam', got {cfg['disc_optimizer']!r}")
        self.disc_replay = DiscReplayBuffer(cfg['disc_buffer_size'], self.disc_obs_dim, self.ppo_device)
        self.disc_stats = {}
        self._controller_hold = int(cfg['controller_hold_epochs'])
        if self._controller_hold < 0:
            raise ValueError(f"amp controller_hold_epochs is 0 or more; got {cfg['controller_hold_epochs']}")
        self._controller_steps = self._controller_step_scales(float(cfg['controller_lr_scale']))
        self._controller_held_steps = self._controller_step_scales(0.0) if self._controller_hold else []
        self._head_steps = self._head_step_scales(float(cfg['head_lr_scale']))
        self._warmup_left = 0            # epochs still to hold the policy after a restore
        self.grad_agreement, self._grad_samples = {}, None      # see `grad_agreement` in the defaults
        self._holding_policy = False
        self._rollout_step = 0
        if int(cfg['noise_hold']) != 1:
            hold_noise(self, cfg['noise_hold'])
        if float(cfg['noise_keep']) != 0.0:
            if int(cfg['noise_hold']) != 1:
                raise ValueError('noise_keep and noise_hold are two ways to let noise last: set one of them')
            lasting_noise(self, cfg['noise_keep'])

    # ------------------------------------------------------------------ rollout

    def init_tensors(self):
        super().init_tensors()
        rows = self.num_actors * self.num_agents
        self.mb_disc_obs = torch.zeros((self.horizon_length, rows, self.disc_obs_dim), device=self.ppo_device)
        self.mb_time_outs = torch.zeros((self.horizon_length, rows, 1), device=self.ppo_device)

    def play_steps(self):
        self._rollout_step = 0
        return super().play_steps()

    def play_steps_rnn(self):
        self._rollout_step = 0
        return super().play_steps_rnn()

    def env_step(self, actions):
        obs, rewards, dones, infos = super().env_step(actions)
        n = self._rollout_step
        self._rollout_step += 1
        if n < self.horizon_length:
            if 'disc_obs' not in infos:
                raise ValueError("amp_continuous needs infos['disc_obs'] from every env step")
            disc_obs = torch.as_tensor(infos['disc_obs'], dtype=torch.float32, device=self.ppo_device)
            expected = tuple(self.mb_disc_obs.shape[1:])
            if tuple(disc_obs.shape) != expected:
                raise ValueError(f"infos['disc_obs'] has shape {tuple(disc_obs.shape)}, expected {expected}")
            self.mb_disc_obs[n] = disc_obs
            if 'time_outs' in infos:
                self.mb_time_outs[n] = self.cast_obs(infos['time_outs']).float().reshape(-1, 1)
            else:
                self.mb_time_outs[n] = 0.0
        return obs, rewards, dones, infos

    def style_reward(self, disc_obs):
        """Style reward of raw discriminator observations `[..., D]`, as `[..., 1]`."""
        with torch.no_grad():
            flat = disc_obs.reshape(-1, self.disc_obs_dim).to(self.ppo_device, torch.float32)
            reward = disc_reward(self.disc(self._normalize(flat)), self.disc_reward_scale)
        return reward.reshape(*disc_obs.shape[:-1], 1)

    def _normalize(self, disc_obs):
        return self.disc_obs_norm(disc_obs).float()

    @staticmethod
    def _checked_disc_reward_schedule(schedule):
        if not schedule:
            return None
        schedule = dict(schedule)
        unknown, missing = set(schedule) - {'to', 'start_frame', 'frames'}, {'to', 'start_frame', 'frames'} - set(schedule)
        if unknown or missing:
            raise ValueError(f'amp disc_reward_schedule needs to, start_frame and frames, and nothing else; '
                             f'unknown {sorted(unknown)}, missing {sorted(missing)}')
        if int(schedule['frames']) <= 0:
            raise ValueError(f"amp disc_reward_schedule: frames must be 1 or more, got {schedule['frames']}")
        if float(schedule['to']) < 0:
            raise ValueError(f"amp disc_reward_schedule: to (the style weight at the end) must be 0 or more, got {schedule['to']}")
        return {'to': float(schedule['to']), 'start_frame': int(schedule['start_frame']), 'frames': int(schedule['frames'])}

    def style_weight(self):
        """The style reward's weight at this frame: `disc_reward_weight`, moved along `disc_reward_schedule`."""
        schedule = self.disc_reward_schedule
        if not schedule:
            return self.disc_reward_weight
        share = min(1.0, max(0.0, (self.frame - schedule['start_frame']) / schedule['frames']))
        return self.disc_reward_weight + share * (schedule['to'] - self.disc_reward_weight)

    def discount_values(self, fdones, last_extrinsic_values, mb_fdones, mb_extrinsic_values, mb_rewards):
        # both rollout paths call this once, with the rollout's rewards, right before GAE
        bad_rows = (~torch.isfinite(self.mb_disc_obs)).any(dim=-1).sum().item()
        if bad_rows:
            raise ValueError(f"infos['disc_obs'] had non-finite values in {bad_rows} of "
                             f"{self.mb_disc_obs.shape[0] * self.mb_disc_obs.shape[1]} rows of the rollout")
        style = self.style_reward(self.mb_disc_obs)
        self._style_mean, self._style_std = style.mean(), style.std()
        # the rollout already added the time-limit bootstrap to the stored rewards: keep it out of the blend
        boot = self.gamma * mb_extrinsic_values * self.mb_time_outs if self.value_bootstrap else 0.0
        mb_rewards = self.task_reward_weight * (mb_rewards - boot) + self.style_weight() * style + self.extra_rewards() + boot
        return super().discount_values(fdones, last_extrinsic_values, mb_fdones, mb_extrinsic_values, mb_rewards)

    def extra_rewards(self):
        """What a subclass adds to the rollout's reward (`[T, rows, 1]`, already weighted). AMP: nothing."""
        return 0.0

    # ------------------------------------------------------------------ update

    def prepare_dataset(self, batch_dict):
        super().prepare_dataset(batch_dict)
        clip = self.amp_config['norm_adv_clip']
        if clip is not None:
            self.dataset.values_dict['advantages'].clamp_(-float(clip), float(clip))

    def _part_weights(self, part):
        """[(name, weight)] of a part of the policy (`GRAD_PARTS`), named as in a model that is not compiled."""
        named = ((name.replace('_orig_mod.', ''), weight) for name, weight in self.model.named_parameters())
        return [(name, weight) for name, weight in named if name.startswith(GRAD_PARTS[part])]

    def _controller_step_scales(self, scale):
        """[(weight, share)] for `controller_lr_scale` and `controller_hold_epochs`: the actor's weights and the share
        of a step each takes at this `scale` (a number, or for the first layer a tensor with 1 at the columns of the
        new inputs)."""
        inputs = self.amp_config['controller_inputs']
        if scale < 0:
            raise ValueError(f'amp controller_lr_scale is 0 or more; got {scale}')
        if scale == 1.0:
            return []
        first, out = 'a2c_network.actor_mlp.0.weight', []
        for name, weight in self._part_weights('actor'):
            share = scale
            if name == first and inputs is not None:
                if not 0 < int(inputs) <= weight.shape[1]:
                    raise ValueError(f'amp controller_inputs counts the observation numbers the controller read, 1 to {weight.shape[1]}; got {inputs}')
                share = torch.full_like(weight, scale)
                share[:, int(inputs):] = 1.0
            out.append((weight, share))
        if not out:
            raise ValueError('amp controller_lr_scale found no actor weights (a2c_network.actor_mlp, a2c_network.mu) in the model')
        return out

    def _head_step_scales(self, scale):
        """[(weight, share)] for `head_lr_scale`: the weights of the head that names the skill."""
        if scale < 0:
            raise ValueError(f'amp head_lr_scale is 0 or more; got {scale}')
        if scale == 1.0:
            return []
        out = [(weight, scale) for _, weight in self._part_weights('head')]
        if not out:
            raise ValueError('amp head_lr_scale found no head (a2c_network.high_mlp, a2c_network.high_out) in the model: '
                             'it is for the network skills_actor')
        return out

    def trancate_gradients_and_step(self):
        if self._grad_samples is not None:
            self._sample_gradients()
        held = self._controller_hold > 0 and self.epoch_num <= self._controller_hold
        steps = (self._controller_held_steps if held else self._controller_steps) + self._head_steps
        if not steps:
            return super().trancate_gradients_and_step()
        before = [weight.detach().clone() for weight, _ in steps]
        super().trancate_gradients_and_step()
        with torch.no_grad():
            for (weight, share), old in zip(steps, before):
                weight.copy_(old + share * (weight - old))

    def _sample_gradients(self):
        """Keep this minibatch's gradient by part of the policy, for the epoch's first pass over the rollout (the
        later passes see the same minibatches at the same weights)."""
        for part in GRAD_PARTS:
            kept = self._grad_samples.setdefault(part, [])
            if len(kept) >= self.num_minibatches:
                continue
            grads = [weight.grad.flatten() for _, weight in self._part_weights(part) if weight.grad is not None]
            if grads:
                kept.append(torch.cat(grads).detach().clone())

    def update_lr(self, lr):
        super().update_lr(lr)
        if self._holding_policy:
            for group in self.optimizer.param_groups:
                group['lr'] = 0.0

    def train_epoch(self):
        hold = self._warmup_left > 0
        if hold:
            self._warmup_left -= 1
            lr = self.last_lr
            self._holding_policy = True
            self.update_lr(lr)
        self._grad_samples = {} if hold and self.amp_config['grad_agreement'] else None
        result = list(super().train_epoch())
        self.grad_agreement = {}
        if self._grad_samples is not None:
            read = {part: mean_cosine(kept) for part, kept in self._grad_samples.items()}
            self.grad_agreement = {part: value for part, value in read.items() if value is not None}
            self._grad_samples = None
            print('grad agreement between minibatches (policy held): '
                  + ', '.join(f'{part} {value:+.4f}' for part, value in self.grad_agreement.items()))
        if hold:
            self._holding_policy = False
            self.update_lr(lr)             # also undoes what a schedule made of a KL of 0
        start = time.perf_counter()
        self._update_disc()
        spent = time.perf_counter() - start
        result[2] += spent        # update_time
        result[3] += spent        # total_time
        return tuple(result)

    def _update_disc(self):
        agent_obs = self.mb_disc_obs.reshape(-1, self.disc_obs_dim)
        n = agent_obs.shape[0]
        demo_obs = torch.as_tensor(self.vec_env.fetch_disc_obs_demo(n), dtype=torch.float32, device=self.ppo_device)
        if tuple(demo_obs.shape) != (n, self.disc_obs_dim):
            raise ValueError(f"fetch_disc_obs_demo({n}) returned shape {tuple(demo_obs.shape)}, "
                             f"expected {(n, self.disc_obs_dim)}")
        bad_rows = (~torch.isfinite(demo_obs)).any(dim=-1).sum().item()
        if bad_rows:
            raise ValueError(f"fetch_disc_obs_demo({n}) returned non-finite values in {bad_rows} rows")

        if self.disc_replay.is_full():
            keep = torch.randperm(n, device=self.ppo_device)[:min(n, self.disc_replay_samples)]
            self.disc_replay.push(agent_obs[keep])
        else:
            self.disc_replay.push(agent_obs)

        batch = min(self.disc_minibatch_size, n)
        sums = {key: torch.zeros((), device=self.ppo_device) for key in DISC_INFO_KEYS}
        steps = 0
        self.disc.train()
        for _ in range(self.disc_epochs):
            order = torch.randperm(n, device=self.ppo_device)
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                agent_rows = torch.cat([agent_obs[idx], self.disc_replay.sample(idx.shape[0])], dim=0)
                loss, info = disc_loss(self.disc, self._normalize(agent_rows), self._normalize(demo_obs[idx]),
                                       self.amp_config['disc_grad_penalty'], self.amp_config['disc_logit_reg'])
                self.disc_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.disc_optimizer.step()
                sums['disc_loss'] += loss.detach()
                for key, value in info.items():
                    sums[key] += value
                steps += 1
        assert steps == math.ceil(n / batch) * self.disc_epochs

        # once per epoch and after the model update, as MimicKit does: the first rollout is scored unnormalised
        self.disc_obs_norm.train()
        with torch.no_grad():
            self.disc_obs_norm(agent_obs)
            self.disc_obs_norm(demo_obs)
        self.disc_obs_norm.eval()

        self.disc_stats = {key: (value / steps).item() for key, value in sums.items()}
        self.disc_stats['disc_reward_mean'] = self._style_mean.item()
        self.disc_stats['disc_reward_std'] = self._style_std.item()
        self.disc_stats['disc_reward_weight'] = self.style_weight()

    def write_stats(self, total_time, epoch_num, step_time, play_time, update_time, a_losses, c_losses, entropies,
                    kls, last_lr, lr_mul, frame, scaled_time, scaled_play_time, curr_frames):
        super().write_stats(total_time, epoch_num, step_time, play_time, update_time, a_losses, c_losses, entropies,
                            kls, last_lr, lr_mul, frame, scaled_time, scaled_play_time, curr_frames)
        for key, value in self.disc_stats.items():
            tag = 'losses/disc_loss' if key == 'disc_loss' else 'amp/' + key
            self.writer.add_scalar(tag, value, frame)
        for part, value in self.grad_agreement.items():
            self.writer.add_scalar(f'info/grad_agreement_{part}', value, frame)

    # ------------------------------------------------------------------ checkpoints

    def get_full_state_weights(self):
        state = super().get_full_state_weights()
        # the replay buffer is not saved (MimicKit does not either): it refills within a few rollouts
        state['amp'] = {
            'disc': self.disc.state_dict(),
            'disc_optimizer': self.disc_optimizer.state_dict(),
            'disc_obs_norm': self.disc_obs_norm.state_dict(),
        }
        return state

    def set_full_state_weights(self, weights, set_epoch=True):
        super().set_full_state_weights(weights, set_epoch=set_epoch)
        self._warmup_left = int(self.amp_config['restore_warmup_epochs'])
        amp = weights.get('amp')
        if amp is None:
            print('WARNING: the checkpoint has no AMP state (a plain PPO checkpoint?): the discriminator starts fresh')
            return
        self.disc.load_state_dict(amp['disc'])
        self.disc_optimizer.load_state_dict(amp['disc_optimizer'])
        self.disc_obs_norm.load_state_dict(amp['disc_obs_norm'])
