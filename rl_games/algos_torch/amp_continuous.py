"""AMP (adversarial motion priors) on rl_games' PPO: the discriminator loop of MimicKit.

Reference: github.com/xbpeng/MimicKit, `mimickit/learning/amp_agent.py`. The policy side is `A2CAgent`,
untouched; this class adds what MimicKit's `AMPAgent` adds to its PPO agent:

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

Settings are the dict `config['amp']`, see `AMP_DEFAULTS`.
"""

import math
import time

import torch

from rl_games.algos_torch import a2c_continuous
from rl_games.algos_torch.amp import Discriminator, DiscReplayBuffer, disc_loss, disc_reward
from rl_games.algos_torch.running_mean_std import RunningMeanStd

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
    # rl_games' `fixed_sigma: True` is one std per action that is still trained. True here stops training it,
    # which is MimicKit's `actor_std_type: FIXED` (the std stays at its `sigma_init`).
    'freeze_sigma': False,
}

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
        self._rollout_step = 0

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
        mb_rewards = self.task_reward_weight * (mb_rewards - boot) + self.disc_reward_weight * style + boot
        return super().discount_values(fdones, last_extrinsic_values, mb_fdones, mb_extrinsic_values, mb_rewards)

    # ------------------------------------------------------------------ update

    def train_epoch(self):
        result = list(super().train_epoch())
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

    def write_stats(self, total_time, epoch_num, step_time, play_time, update_time, a_losses, c_losses, entropies,
                    kls, last_lr, lr_mul, frame, scaled_time, scaled_play_time, curr_frames):
        super().write_stats(total_time, epoch_num, step_time, play_time, update_time, a_losses, c_losses, entropies,
                            kls, last_lr, lr_mul, frame, scaled_time, scaled_play_time, curr_frames)
        for key, value in self.disc_stats.items():
            tag = 'losses/disc_loss' if key == 'disc_loss' else 'amp/' + key
            self.writer.add_scalar(tag, value, frame)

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
        amp = weights.get('amp')
        if amp is None:
            print('WARNING: the checkpoint has no AMP state (a plain PPO checkpoint?): the discriminator starts fresh')
            return
        self.disc.load_state_dict(amp['disc'])
        self.disc_optimizer.load_state_dict(amp['disc_optimizer'])
        self.disc_obs_norm.load_state_dict(amp['disc_obs_norm'])
