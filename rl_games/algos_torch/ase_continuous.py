"""ASE (adversarial skill embeddings) on the AMP agent: MimicKit's `ase_agent.py`.

The policy is conditioned on a latent skill vector `z` (a unit vector). On top of AMP's style reward it is paid a
skill reward when an encoder can tell from the motion which `z` it was given, so that different latents become
different behaviours, all of them in the style of the reference motion. A diversity loss keeps the actor from
ignoring `z`. With `task_reward_weight: 0` this trains a repertoire of skills that knows no task; a second policy
that outputs `z` can then be trained on a task.

Unlike MimicKit, the latent lives in the environment, so that the network, the player and every tool see one
observation. On top of what `amp_continuous` asks of the environment:

  env_info['latent_dim']    L: the last L numbers of `obs` are the latent the next action is chosen under (the
                            critic's `states`, if any, should hold it too, anywhere); the env draws a new one when it likes (MimicKit: every 0 to 5 s, and at a reset)
  infos['latents']          [num_actors * num_agents, L]: the latent the step's action was chosen under

Settings are the dict `config['ase']`, see `ASE_DEFAULTS`; AMP's are still `config['amp']`.
"""

import time

import torch

from rl_games.algos_torch import ase
from rl_games.algos_torch.amp_continuous import AMPAgent

# MimicKit's data/agents/ase_humanoid_agent.yaml
ASE_DEFAULTS = {
    'enc_units': [1024, 1024],
    'enc_learning_rate': 5e-5,        # Adam
    'enc_epochs': 2,
    'enc_minibatch_size': None,       # None: the discriminator's
    'enc_reward_weight': 0.5,         # reward = task_reward_weight * task + disc_reward_weight * style + this * skill
    'diversity_weight': 0.01,         # 0: no diversity loss
    'diversity_target': 1.0,
}


class ASEAgent(AMPAgent):

    def __init__(self, base_name, params):
        settings = dict(params['config'].get('ase') or {})
        unknown = sorted(set(settings) - set(ASE_DEFAULTS))
        if unknown:
            raise ValueError(f"unknown ase settings {unknown}; known: {sorted(ASE_DEFAULTS)}")
        self.ase_config = {**ASE_DEFAULTS, **settings}

        super().__init__(base_name, params)

        if self.is_rnn:
            raise NotImplementedError('ase_continuous does not support a recurrent policy')
        latent_dim = self.env_info.get('latent_dim')
        if not latent_dim:
            raise ValueError("ase_continuous needs env_info['latent_dim'] (the last numbers of the observation are the latent)")
        self.latent_dim = int(latent_dim)
        if not 0 < self.latent_dim < self.obs_shape[0]:
            raise ValueError(f"env_info['latent_dim'] is {latent_dim}, the observation has {self.obs_shape[0]} numbers")

        cfg = self.ase_config
        self.enc_reward_weight = float(cfg['enc_reward_weight'])
        self.diversity_weight = float(cfg['diversity_weight'])
        self.enc_epochs = int(cfg['enc_epochs'])
        self.enc_minibatch_size = int(cfg['enc_minibatch_size'] or self.disc_minibatch_size)
        self.enc = ase.Encoder(self.disc_obs_dim, cfg['enc_units'], self.latent_dim).to(self.ppo_device)
        self.enc_optimizer = torch.optim.Adam(self.enc.parameters(), float(cfg['enc_learning_rate']))
        self.ase_stats = {}

    # ------------------------------------------------------------------ rollout

    def init_tensors(self):
        super().init_tensors()
        rows = self.num_actors * self.num_agents
        self.mb_latents = torch.zeros((self.horizon_length, rows, self.latent_dim), device=self.ppo_device)

    def env_step(self, actions):
        n = self._rollout_step
        obs, rewards, dones, infos = super().env_step(actions)
        if n < self.horizon_length:
            if 'latents' not in infos:
                raise ValueError("ase_continuous needs infos['latents'] from every env step")
            latents = torch.as_tensor(infos['latents'], dtype=torch.float32, device=self.ppo_device)
            expected = tuple(self.mb_latents.shape[1:])
            if tuple(latents.shape) != expected:
                raise ValueError(f"infos['latents'] has shape {tuple(latents.shape)}, expected {expected}")
            self.mb_latents[n] = latents
        return obs, rewards, dones, infos

    def skill_reward(self, disc_obs, latents):
        """Skill reward of raw discriminator observations `[..., D]` under the latents `[..., L]`, as `[..., 1]`."""
        with torch.no_grad():
            flat = disc_obs.reshape(-1, self.disc_obs_dim).to(self.ppo_device, torch.float32)
            z = latents.reshape(-1, self.latent_dim).to(self.ppo_device, torch.float32)
            reward = ase.skill_reward(z, self.enc(self._normalize(flat)))
        return reward.reshape(*disc_obs.shape[:-1], 1)

    def extra_rewards(self):
        skill = self.skill_reward(self.mb_disc_obs, self.mb_latents)
        self._skill_mean, self._skill_std = skill.mean(), skill.std()
        return self.enc_reward_weight * skill

    # ------------------------------------------------------------------ update

    def extra_losses(self, obs_batch, mu, rnn_masks):
        if self.diversity_weight == 0:
            return {}
        latents = obs_batch[:, -self.latent_dim:]
        new_latents = ase.sample_latents(obs_batch.shape[0], self.latent_dim, obs_batch.device)
        new_obs = torch.cat([obs_batch[:, :-self.latent_dim], new_latents], dim=-1)
        normalizer = getattr(self.model, 'running_mean_std', None)
        counting = normalizer is not None and normalizer.training
        if counting:
            normalizer.eval()               # a second pass over the same rows: not new data for the normaliser
        try:
            new_mu = self.model.a2c_network({'obs': self.model.norm_obs(new_obs), 'is_train': True})[0]
        finally:
            if counting:
                normalizer.train()
        loss = ase.diversity_loss(mu, new_mu, latents, new_latents, float(self.ase_config['diversity_target']))
        return {'diversity_loss': self.diversity_weight * loss}

    def train_epoch(self):
        result = list(super().train_epoch())
        start = time.perf_counter()
        self._update_enc()
        spent = time.perf_counter() - start
        result[2] += spent        # update_time
        result[3] += spent        # total_time
        return tuple(result)

    def _update_enc(self):
        obs = self.mb_disc_obs.reshape(-1, self.disc_obs_dim)
        latents = self.mb_latents.reshape(-1, self.latent_dim)
        n = obs.shape[0]
        batch = min(self.enc_minibatch_size, n)
        total, steps = torch.zeros((), device=self.ppo_device), 0
        self.enc.train()
        for _ in range(self.enc_epochs):
            order = torch.randperm(n, device=self.ppo_device)
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                loss = ase.enc_loss(latents[idx], self.enc(self._normalize(obs[idx])))
                self.enc_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.enc_optimizer.step()
                total += loss.detach()
                steps += 1
        self.enc.eval()
        self.ase_stats = {'enc_loss': (total / steps).item(), 'enc_reward_mean': self._skill_mean.item(),
                          'enc_reward_std': self._skill_std.item()}

    def write_stats(self, total_time, epoch_num, step_time, play_time, update_time, a_losses, c_losses, entropies,
                    kls, last_lr, lr_mul, frame, scaled_time, scaled_play_time, curr_frames):
        super().write_stats(total_time, epoch_num, step_time, play_time, update_time, a_losses, c_losses, entropies,
                            kls, last_lr, lr_mul, frame, scaled_time, scaled_play_time, curr_frames)
        for key, value in self.ase_stats.items():
            self.writer.add_scalar('ase/' + key, value, frame)

    # ------------------------------------------------------------------ checkpoints

    def get_full_state_weights(self):
        state = super().get_full_state_weights()
        state['ase'] = {'enc': self.enc.state_dict(), 'enc_optimizer': self.enc_optimizer.state_dict()}
        return state

    def set_full_state_weights(self, weights, set_epoch=True):
        super().set_full_state_weights(weights, set_epoch=set_epoch)
        saved = weights.get('ase')
        if saved is None:
            print('WARNING: the checkpoint has no ASE state (an AMP or PPO checkpoint?): the encoder starts fresh')
            return
        self.enc.load_state_dict(saved['enc'])
        self.enc_optimizer.load_state_dict(saved['enc_optimizer'])
