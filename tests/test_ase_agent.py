"""The ASE agent (rl_games/algos_torch/ase_continuous.py): MimicKit's skill embeddings on the AMP agent.

The fake env of the AMP tests, with the ASE protocol on top: `latent_dim` in the env info, the latent as the
last numbers of the observation, and in `infos['latents']` the latent each action was chosen under.
"""

import numpy as np
import pytest
import torch
from gymnasium import spaces

from rl_games.algos_torch import ase
from rl_games.triton_kernels import compute_gae
from tests.test_amp_agent import FakeAMPVecEnv, _AMPEnvAdapter, _rollout, _train, SMALL_AMP, NUM_ENVS, HORIZON, ROLLOUT, DISC_DIM
from tests.test_ppo_masking import _ppo_params
from tests.test_sac_correctness import EP_LEN, OBS_DIM

LATENT = DISC_DIM
SMALL_ASE = {'enc_units': [16], 'enc_minibatch_size': ROLLOUT}


class FakeASEVecEnv(FakeAMPVecEnv):
    """A new latent every `hold` steps and at a reset. The discriminator's observation of a step is the latent
    the step's action was chosen under: an encoder can read it off."""

    hold = 2

    def __init__(self, num_envs, ep_len=EP_LEN):
        super().__init__(num_envs, ep_len)
        self.rng = np.random.default_rng(3)
        self.latents = self._draw(num_envs)
        self.age = np.zeros(num_envs, dtype=np.int64)

    def _draw(self, n):
        z = self.rng.normal(size=(n, LATENT)).astype(np.float32)
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    def reset(self):
        obs = super().reset()
        self.latents, self.age[:] = self._draw(self.num_envs), 0
        return np.concatenate([obs, self.latents], axis=1)

    def step(self, actions):
        used = self.latents.copy()
        obs, rewards, dones, infos = super().step(actions)
        self.age += 1
        new = (self.age >= self.hold) | (dones > 0)
        self.latents[new], self.age[new] = self._draw(int(new.sum())), 0
        infos['latents'] = self.reported(used)
        infos['disc_obs'] = used.copy()
        return np.concatenate([obs, self.latents], axis=1), rewards, dones, infos

    def reported(self, used):
        return used

    def fetch_disc_obs_demo(self, n):
        return torch.nn.functional.normalize(torch.randn(n, DISC_DIM), dim=-1)

    def get_env_info(self):
        info = super().get_env_info()
        info['observation_space'] = spaces.Box(-np.inf, np.inf, (OBS_DIM + LATENT,), dtype=np.float32)
        info['latent_dim'] = LATENT
        return info


class NoLatentsEnv(FakeASEVecEnv):
    def step(self, actions):
        obs, rewards, dones, infos = super().step(actions)
        del infos['latents']
        return obs, rewards, dones, infos


class WideLatentsEnv(FakeASEVecEnv):
    def reported(self, used):
        return np.concatenate([used, used[:, :1]], axis=1)


def make_ase_agent(env_cls=FakeASEVecEnv, seed=7, amp=None, ase_settings=None, env_info=None, rnn=False, **config_overrides):
    from rl_games.torch_runner import Runner
    torch.manual_seed(seed)
    np.random.seed(seed)
    fake = env_cls(NUM_ENVS, EP_LEN)
    params = _ppo_params(num_envs=NUM_ENVS, env_info=env_info if env_info is not None else fake.get_env_info(), rnn=rnn, **config_overrides)
    params['algo']['name'] = 'ase_continuous'
    params['config']['amp'] = {**SMALL_AMP, **(amp or {})}
    params['config']['ase'] = {**SMALL_ASE, **(ase_settings or {})}
    params['seed'] = seed
    runner = Runner()
    runner.load({'params': params})
    runner.params['config']['vec_env'] = _AMPEnvAdapter(fake)
    agent = runner.algo_factory.create(runner.algo_name, base_name='test_ase', params=runner.params)
    return agent, fake


def test_latents_are_unit_vectors_of_the_asked_size():
    z = ase.sample_latents(1000, 8, 'cpu')
    assert z.shape == (1000, 8)
    torch.testing.assert_close(z.norm(dim=-1), torch.ones(1000))
    assert z.mean(dim=0).abs().max() < 0.1, 'spread over the sphere'


def test_skill_reward_is_how_well_the_encoder_points_at_the_latent():
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    predicted = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.6, 0.8]])
    torch.testing.assert_close(ase.skill_reward(z, predicted), torch.tensor([1.0, 0.0, 0.8]))


def test_diversity_loss_asks_actions_to_differ_as_the_latents_do():
    z, other = torch.tensor([[1.0, 0.0]]), torch.tensor([[-1.0, 0.0]])              # opposite latents: distance 1
    mu = torch.zeros(1, 3)
    same = ase.diversity_loss(mu, mu, z, other, target=1.0)
    torch.testing.assert_close(same, torch.tensor(1.0), rtol=0, atol=1e-4)             # the same action for opposite latents
    apart = ase.diversity_loss(mu, torch.ones(1, 3), z, other, target=1.0)          # mean squared difference 1
    torch.testing.assert_close(apart, torch.tensor(0.0), rtol=0, atol=1e-4)
    far = ase.diversity_loss(mu, torch.full((1, 3), 2.0), z, other, target=1.0)     # mean squared difference 4
    torch.testing.assert_close(far, torch.tensor(9.0), rtol=0, atol=1e-3)


def test_encoder_gives_unit_vectors():
    enc = ase.Encoder(DISC_DIM, [16], 5)
    out = enc(torch.randn(7, DISC_DIM))
    assert out.shape == (7, 5)
    torch.testing.assert_close(out.norm(dim=-1), torch.ones(7))


def test_rollout_keeps_the_latent_each_action_was_chosen_under():
    agent, _ = make_ase_agent()
    _rollout(agent)
    seen = agent.experience_buffer.tensor_dict['obses'][..., -LATENT:]              # what the policy was shown
    assert agent.mb_latents.shape == (HORIZON, NUM_ENVS, LATENT)
    torch.testing.assert_close(agent.mb_latents, seen)
    assert (agent.mb_latents[0] != agent.mb_latents[FakeASEVecEnv.hold]).any(), 'the fake changes its latents'


def test_reward_is_task_plus_style_plus_skill():
    agent, _ = make_ase_agent(amp={'task_reward_weight': 0.2, 'disc_reward_weight': 0.5}, ase_settings={'enc_reward_weight': 0.3})
    batch = _rollout(agent)
    buf = agent.experience_buffer.tensor_dict
    mb_values, mb_dones = buf['values'], buf['dones'].float()
    style, skill = agent.style_reward(agent.mb_disc_obs), agent.skill_reward(agent.mb_disc_obs, agent.mb_latents)
    assert skill.shape == style.shape and skill.abs().mean() > 1e-3 and (skill >= 0).all()
    with torch.no_grad():
        predicted = agent.enc(agent._normalize(agent.mb_disc_obs.reshape(-1, DISC_DIM)))
    torch.testing.assert_close(skill.reshape(-1), ase.skill_reward(agent.mb_latents.reshape(-1, LATENT), predicted))
    rewards = 0.2 * torch.ones(HORIZON, NUM_ENVS, 1) + 0.5 * style + 0.3 * skill
    with torch.no_grad():
        last_values = agent.get_values(agent.obs)
    advs = compute_gae(rewards, mb_values, mb_dones, last_values, agent.dones.float(), agent.gamma, agent.tau)
    expected = (advs + mb_values).transpose(0, 1).reshape(ROLLOUT, 1)
    torch.testing.assert_close(batch['returns'], expected, rtol=1e-5, atol=1e-6)


def test_the_encoder_learns_to_read_a_latent_the_window_shows():
    agent, _ = make_ase_agent(ase_settings={'enc_learning_rate': 1e-2, 'enc_units': [32], 'enc_epochs': 4})
    _train(agent, 1)
    first = agent.ase_stats['enc_reward_mean']
    _train(agent, 40)
    assert agent.ase_stats['enc_reward_mean'] > max(0.8, first + 0.2), (first, agent.ase_stats)
    assert agent.ase_stats['enc_loss'] < -0.8


def test_the_actor_update_carries_the_diversity_loss_only_when_it_is_weighted():
    on, _ = make_ase_agent(ase_settings={'diversity_weight': 0.01}, normalize_input=True)
    off, _ = make_ase_agent(ase_settings={'diversity_weight': 0.0}, normalize_input=True)
    _train(on, 1)
    _train(off, 1)
    assert 'diversity_loss' in on.aux_loss_dict and 'diversity_loss' not in off.aux_loss_dict
    assert float(on.aux_loss_dict['diversity_loss'][0]) > 0
    assert on.model.running_mean_std.count == off.model.running_mean_std.count, 'the second forward pass is not counted'
    weights = lambda a: torch.cat([p.detach().flatten() for p in a.model.parameters()])
    assert not torch.allclose(weights(on), weights(off)), 'the loss reached the weights'


def test_checkpoint_roundtrip_keeps_the_skill_reward(tmp_path):
    agent, _ = make_ase_agent(seed=1)
    _train(agent, 2)
    x, z = torch.randn(10, DISC_DIM), ase.sample_latents(10, LATENT, 'cpu')
    before = agent.skill_reward(x, z)
    agent.save(str(tmp_path / 'ckpt'))
    other, _ = make_ase_agent(seed=99)
    assert not torch.allclose(other.skill_reward(x, z), before)
    other.restore(str(tmp_path / 'ckpt.pth'))
    torch.testing.assert_close(other.skill_reward(x, z), before)
    steps = lambda a: [s['step'] for s in a.enc_optimizer.state_dict()['state'].values()]
    assert steps(other) == steps(agent) and len(steps(agent)) > 0
    agent.writer.close()
    other.writer.close()


def test_what_the_env_must_provide_is_checked():
    info = FakeASEVecEnv(NUM_ENVS, EP_LEN).get_env_info()
    del info['latent_dim']
    with pytest.raises(ValueError, match='latent_dim'):
        make_ase_agent(env_info=info)
    agent, _ = make_ase_agent(env_cls=NoLatentsEnv)
    with pytest.raises(ValueError, match="infos\\['latents'\\]"):
        _rollout(agent)
    agent, _ = make_ase_agent(env_cls=WideLatentsEnv)
    with pytest.raises(ValueError, match=r'\(4, 5\).*\(4, 4\)'):
        _rollout(agent)


def test_settings_are_checked():
    with pytest.raises(ValueError, match='enc_reward_wieght'):
        make_ase_agent(ase_settings={'enc_reward_wieght': 0.5})
    with pytest.raises(NotImplementedError, match='recurrent'):
        make_ase_agent(rnn=True)
