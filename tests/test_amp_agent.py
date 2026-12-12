"""The AMP agent (rl_games/algos_torch/amp_continuous.py): MimicKit's discriminator loop on rl_games' PPO.

Fake environments from the SAC/PPO correctness suites, extended with the AMP protocol: `disc_obs_space` in
the env info, `disc_obs` in the step infos, `fetch_disc_obs_demo(n)`.
"""

import math

import numpy as np
import pytest
import torch
from gymnasium import spaces

from rl_games.algos_torch.amp import disc_reward
from rl_games.triton_kernels import compute_gae
from tests.test_ppo_masking import _ppo_params, _TorchEnvAdapter, make_ppo_agent
from tests.test_sac_correctness import SameStepFakeVecEnv, EP_LEN, OBS_DIM, ACT_DIM

DISC_DIM = 4
NUM_ENVS = 4
HORIZON = 3 * EP_LEN
ROLLOUT = NUM_ENVS * HORIZON


class FakeAMPVecEnv(SameStepFakeVecEnv):
    """disc_obs of a step = [env id, step in episode after the step, episode before any reset, 1]."""

    demo_mean = 2.0

    def step(self, actions):
        t_after, episode = self.t + 1, self.episode.copy()
        obs, rewards, dones, infos = super().step(actions)
        infos['disc_obs'] = self.disc_obs_of(t_after, episode)
        return obs, rewards, dones, infos

    def disc_obs_of(self, t_after, episode):
        return np.stack([np.arange(self.num_envs), t_after, episode, np.ones(self.num_envs)], axis=1).astype(np.float32)

    def fetch_disc_obs_demo(self, n):
        return self.demo_mean + 0.1 * torch.randn(n, DISC_DIM)

    def get_env_info(self):
        info = super().get_env_info()
        info['disc_obs_space'] = spaces.Box(-np.inf, np.inf, (DISC_DIM,), dtype=np.float32)
        return info


class _AMPEnvAdapter(_TorchEnvAdapter):
    def fetch_disc_obs_demo(self, n):
        return self.fake.fetch_disc_obs_demo(n)

    def set_train_info(self, *args, **kwargs):
        pass


SMALL_AMP = {'disc_units': [16], 'disc_minibatch_size': ROLLOUT, 'disc_buffer_size': 64}


def make_amp_agent(env_cls=FakeAMPVecEnv, num_envs=NUM_ENVS, rnn=False, seed=7, amp=None, adapter=_AMPEnvAdapter,
                   env_info=None, network=None, **config_overrides):
    from rl_games.torch_runner import Runner
    torch.manual_seed(seed)
    np.random.seed(seed)
    fake = env_cls(num_envs, EP_LEN)
    params = _ppo_params(num_envs=num_envs, env_info=env_info if env_info is not None else fake.get_env_info(),
                         rnn=rnn, **config_overrides)
    params['algo']['name'] = 'amp_continuous'
    params['config']['amp'] = {**SMALL_AMP, **(amp or {})}
    if network is not None:
        params['network'] = network(params['network'])
    params['seed'] = seed
    runner = Runner()
    runner.load({'params': params})
    runner.params['config']['vec_env'] = adapter(fake)
    agent = runner.algo_factory.create(runner.algo_name, base_name='test_amp', params=runner.params)
    return agent, fake


def _rollout(agent):
    agent.init_tensors()
    agent.obs = agent.env_reset()
    with torch.no_grad():
        return agent.play_steps_rnn() if agent.is_rnn else agent.play_steps()


def _expected_disc_obs():
    """What FakeAMPVecEnv sent at rollout step t for env e, as [T, N, D]."""
    out = torch.zeros(HORIZON, NUM_ENVS, DISC_DIM)
    for t in range(HORIZON):
        for e in range(NUM_ENVS):
            out[t, e] = torch.tensor([e, t % EP_LEN + 1, t // EP_LEN, 1.0])
    return out


def test_rollout_stores_disc_obs_per_step():
    agent, _ = make_amp_agent()
    _rollout(agent)
    # includes the steps that ended an episode: their row is the terminal one (t == EP_LEN), not a reset row
    assert torch.equal(agent.mb_disc_obs.cpu(), _expected_disc_obs())
    assert (agent.mb_disc_obs[EP_LEN - 1, :, 1] == EP_LEN).all()


def test_rnn_rollout_stores_disc_obs():
    agent, _ = make_amp_agent(rnn=True)
    assert agent.is_rnn
    _rollout(agent)
    assert torch.equal(agent.mb_disc_obs.cpu(), _expected_disc_obs())


def test_style_reward_is_normalised_logit_reward_times_scale():
    agent, _ = make_amp_agent(amp={'disc_reward_scale': 3.0})
    x = torch.randn(6, DISC_DIM)
    with torch.no_grad():
        agent.disc_obs_norm.eval()
        expected = disc_reward(agent.disc(agent.disc_obs_norm(x)), 3.0)
    torch.testing.assert_close(agent.style_reward(x), expected)
    assert agent.style_reward(torch.randn(5, 3, DISC_DIM)).shape == (5, 3, 1)


@pytest.mark.parametrize('rnn', [False, True])
def test_reward_blend_matches_manual_gae(rnn):
    agent, _ = make_amp_agent(rnn=rnn, value_bootstrap=True, amp={'task_reward_weight': 0.3, 'disc_reward_weight': 0.7})
    batch = _rollout(agent)
    buf = agent.experience_buffer.tensor_dict
    mb_values, mb_dones = buf['values'], buf['dones'].float()
    style = agent.style_reward(agent.mb_disc_obs)
    assert style.abs().mean() > 1e-3
    task = torch.ones(HORIZON, NUM_ENVS, 1)
    time_out = torch.zeros(HORIZON, NUM_ENVS, 1)
    time_out[EP_LEN - 1::EP_LEN] = 1.0                    # the fake truncates every EP_LEN-th step
    rewards = 0.3 * task + 0.7 * style + agent.gamma * mb_values * time_out
    with torch.no_grad():
        last_values = agent.get_values(agent.obs)
    advs = compute_gae(rewards, mb_values, mb_dones, last_values, agent.dones.float(), agent.gamma, agent.tau)
    expected_returns = (advs + mb_values).transpose(0, 1).reshape(ROLLOUT, 1)
    torch.testing.assert_close(batch['returns'], expected_returns, rtol=1e-5, atol=1e-6)


def test_episode_stats_are_task_reward_only():
    agent, _ = make_amp_agent(amp={'task_reward_weight': 0.1, 'disc_reward_weight': 0.9})
    _rollout(agent)
    assert agent.game_rewards.get_mean().item() == pytest.approx(float(EP_LEN))


def test_train_epoch_updates_disc_only_through_its_optimizer():
    agent, _ = make_amp_agent(amp={'disc_minibatch_size': ROLLOUT // 2 - 1, 'disc_epochs': 2})
    agent.init_tensors()
    agent.obs = agent.env_reset()
    before = [p.detach().clone() for p in agent.disc.parameters()]
    steps = []
    original_step = agent.disc_optimizer.step
    agent.disc_optimizer.step = lambda *a, **k: (steps.append(1), original_step(*a, **k))[1]
    agent.train_epoch()
    assert len(steps) == math.ceil(ROLLOUT / (ROLLOUT // 2 - 1)) * 2 == 6
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.disc.parameters()))
    policy_ids = {id(p) for group in agent.optimizer.param_groups for p in group['params']}
    assert policy_ids.isdisjoint({id(p) for p in agent.disc.parameters()})
    for key in ('disc_loss', 'disc_reward_mean', 'disc_reward_std', 'disc_agent_acc', 'disc_demo_acc',
                'disc_agent_logit', 'disc_demo_logit', 'disc_grad_penalty', 'disc_logit_loss'):
        assert math.isfinite(agent.disc_stats[key]), key
    agent.writer.close()


def test_replay_fill_then_subsample():
    agent, _ = make_amp_agent(amp={'disc_buffer_size': ROLLOUT * 3 // 2, 'disc_replay_samples': 5})
    agent.init_tensors()
    agent.obs = agent.env_reset()
    pushed, lengths = [], []
    original_push = agent.disc_replay.push
    agent.disc_replay.push = lambda rows: (pushed.append(rows.shape[0]), original_push(rows))[1]
    for _ in range(3):
        agent.train_epoch()
        lengths.append(len(agent.disc_replay))
    assert pushed == [ROLLOUT, ROLLOUT, 5]                # everything until the buffer is full, then a few
    assert lengths == [ROLLOUT, ROLLOUT * 3 // 2, ROLLOUT * 3 // 2]
    agent.writer.close()


def _train(agent, epochs):
    agent.init_tensors()
    agent.obs = agent.env_reset()
    for _ in range(epochs):
        agent.train_epoch()


def test_checkpoint_roundtrip_keeps_style_reward(tmp_path):
    agent, _ = make_amp_agent(seed=1)
    _train(agent, 2)
    x = torch.randn(10, DISC_DIM) + 1.0
    before = agent.style_reward(x)
    agent.save(str(tmp_path / 'ckpt'))

    other, _ = make_amp_agent(seed=99)
    assert not torch.allclose(other.style_reward(x), before)
    other.restore(str(tmp_path / 'ckpt.pth'))
    torch.testing.assert_close(other.style_reward(x), before)
    momentum = lambda a: [s['momentum_buffer'] for s in a.disc_optimizer.state_dict()['state'].values()]
    assert len(momentum(other)) == len(momentum(agent)) > 0
    for a, b in zip(momentum(agent), momentum(other)):
        torch.testing.assert_close(a, b)
    agent.writer.close()
    other.writer.close()


def test_restore_checkpoint_without_amp_key(tmp_path, capsys):
    plain, _ = make_ppo_agent(env_cls=SameStepFakeVecEnv, num_envs=NUM_ENVS, seed=5)
    plain.save(str(tmp_path / 'plain'))
    agent, _ = make_amp_agent(seed=6)
    disc_before = [p.detach().clone() for p in agent.disc.parameters()]
    agent.restore(str(tmp_path / 'plain.pth'))
    for a, b in zip(plain.model.state_dict().values(), agent.model.state_dict().values()):
        torch.testing.assert_close(a, b)
    assert all(torch.equal(a, b) for a, b in zip(disc_before, agent.disc.parameters()))
    assert 'discriminator starts fresh' in capsys.readouterr().out
    plain.writer.close()
    agent.writer.close()


class NoDiscObsEnv(FakeAMPVecEnv):
    def step(self, actions):
        obs, rewards, dones, infos = super().step(actions)
        del infos['disc_obs']
        return obs, rewards, dones, infos


class WideDiscObsEnv(FakeAMPVecEnv):
    def disc_obs_of(self, t_after, episode):
        return np.zeros((self.num_envs, DISC_DIM + 1), dtype=np.float32)


class NanDiscObsEnv(FakeAMPVecEnv):
    def disc_obs_of(self, t_after, episode):
        out = super().disc_obs_of(t_after, episode)
        out[1, 2] = np.nan
        return out


def test_env_without_disc_obs_space_is_rejected():
    info = FakeAMPVecEnv(NUM_ENVS, EP_LEN).get_env_info()
    del info['disc_obs_space']
    with pytest.raises(ValueError, match='disc_obs_space'):
        make_amp_agent(env_info=info)


def test_env_without_demo_fetch_is_rejected():
    with pytest.raises(ValueError, match='fetch_disc_obs_demo'):
        make_amp_agent(adapter=_TorchEnvAdapter)


def test_missing_disc_obs_in_infos_raises():
    agent, _ = make_amp_agent(env_cls=NoDiscObsEnv)
    with pytest.raises(ValueError, match="infos\\['disc_obs'\\]"):
        _rollout(agent)


def test_misshapen_disc_obs_raises():
    agent, _ = make_amp_agent(env_cls=WideDiscObsEnv)
    with pytest.raises(ValueError, match=r'\(4, 5\).*\(4, 4\)'):
        _rollout(agent)


def test_non_finite_disc_obs_raises():
    agent, _ = make_amp_agent(env_cls=NanDiscObsEnv)
    with pytest.raises(ValueError, match='non-finite'):
        _rollout(agent)


def test_unknown_amp_setting_raises():
    with pytest.raises(ValueError, match='disc_learning_rat'):
        make_amp_agent(amp={'disc_learning_rat': 1e-3})


def test_multi_gpu_not_supported():
    with pytest.raises(NotImplementedError, match='multi_gpu'):
        make_amp_agent(multi_gpu=True)


class ActionEchoEnv(FakeAMPVecEnv):
    """The discriminator sees the action that was just taken; the reference "motion" is actions near 0.5."""

    def step(self, actions):
        obs, rewards, dones, infos = SameStepFakeVecEnv.step(self, actions)
        infos['disc_obs'] = np.asarray(actions, dtype=np.float32)
        return obs * 0.0, rewards, dones, infos

    def reset(self):
        return super().reset() * 0.0

    def fetch_disc_obs_demo(self, n):
        return 0.5 + 0.05 * torch.randn(n, ACT_DIM)

    def get_env_info(self):
        info = super().get_env_info()
        info['disc_obs_space'] = spaces.Box(-np.inf, np.inf, (ACT_DIM,), dtype=np.float32)
        return info


def test_discriminator_separates_and_policy_follows_style():
    def narrow_sigma(network):
        network['space']['continuous']['sigma_init']['val'] = math.log(0.3)
        return network

    num_envs, horizon = 32, 16
    agent, _ = make_amp_agent(
        env_cls=ActionEchoEnv, num_envs=num_envs, network=narrow_sigma, horizon_length=horizon,
        minibatch_size=num_envs * horizon, mini_epochs=4, learning_rate=3e-3,
        amp={'disc_units': [32], 'disc_minibatch_size': 256, 'disc_buffer_size': 4096, 'disc_learning_rate': 1e-2,
             'task_reward_weight': 0.0, 'disc_reward_weight': 1.0})
    agent.init_tensors()
    agent.obs = agent.env_reset()

    def mean_action():
        with torch.no_grad():
            return agent.get_action_values(agent.obs)['mus'].mean().item()

    assert abs(mean_action()) < 0.1
    agent.train_epoch()
    first_reward = agent.disc_stats['disc_reward_mean']
    for _ in range(149):
        agent.train_epoch()
    assert agent.disc_stats['disc_reward_mean'] > first_reward
    assert abs(mean_action() - 0.5) < 0.15
    agent.writer.close()


def test_next_step_autoreset_env_is_rejected():
    info = FakeAMPVecEnv(NUM_ENVS, EP_LEN).get_env_info()
    info['autoreset_mode'] = 'next_step'
    with pytest.raises(NotImplementedError, match='same_step'):
        make_amp_agent(env_info=info)


def _sigma(agent):
    return agent.model.a2c_network.sigma


def test_freeze_sigma_keeps_the_action_std():
    # rl_games' `fixed_sigma` is one learnable std per action; MimicKit's FIXED std is not trained at all
    agent, _ = make_amp_agent(learning_rate=1e-2, amp={'freeze_sigma': True})
    before = _sigma(agent).detach().clone()
    _train(agent, 3)
    assert not _sigma(agent).requires_grad
    assert torch.equal(_sigma(agent), before)
    agent.writer.close()

    learned, _ = make_amp_agent(learning_rate=1e-2)
    before = _sigma(learned).detach().clone()
    _train(learned, 3)
    assert not torch.equal(_sigma(learned), before)
    learned.writer.close()


def test_freeze_sigma_needs_a_state_independent_sigma():
    def state_dependent(network):
        network['space']['continuous']['fixed_sigma'] = False
        return network

    with pytest.raises(ValueError, match='fixed_sigma'):
        make_amp_agent(network=state_dependent, amp={'freeze_sigma': True})


def test_disc_batch_is_rollout_rows_plus_as_many_replay_rows(monkeypatch):
    from rl_games.algos_torch import amp_continuous
    agent, _ = make_amp_agent(amp={'disc_buffer_size': ROLLOUT, 'disc_replay_samples': 1, 'disc_epochs': 1})
    _train(agent, 1)
    assert agent.disc_replay.is_full()
    agent.disc_replay.data[:] = 777.0                   # mark what is in the replay
    agent._normalize = lambda rows: rows                 # so the loss sees the raw rows
    seen = []
    original = amp_continuous.disc_loss
    monkeypatch.setattr(amp_continuous, 'disc_loss',
                        lambda disc, a, d, *args: (seen.append((a.clone(), d.clone())), original(disc, a, d, *args))[1])
    agent.train_epoch()
    agent_rows, demo_rows = seen[0]
    n = demo_rows.shape[0]
    assert n == ROLLOUT and agent_rows.shape[0] == 2 * n
    marked = (agent_rows == 777.0).all(dim=1)
    assert not marked[:n].any()                          # the rollout's own rows
    assert marked[n:].float().mean() > 0.8               # replay rows (one slot was just overwritten)
    assert (demo_rows.mean(dim=0) - FakeAMPVecEnv.demo_mean).abs().max() < 0.2
    agent.writer.close()


def test_normalizer_takes_the_rollout_and_the_demo_rows_once_per_epoch():
    agent, _ = make_amp_agent()
    assert agent.disc_obs_norm.count.item() == 1 and not agent.disc_obs_norm.training
    _train(agent, 1)
    assert agent.disc_obs_norm.count.item() == 1 + 2 * ROLLOUT
    assert not agent.disc_obs_norm.training
    # feature 3 is 1.0 in every agent row and about 2.0 in every demo row
    assert agent.disc_obs_norm.running_mean[3].item() == pytest.approx(1.5, abs=0.05)
    agent.writer.close()


class NanDemoEnv(FakeAMPVecEnv):
    def fetch_disc_obs_demo(self, n):
        out = super().fetch_disc_obs_demo(n)
        out[0, 0] = float('nan')
        return out


def test_non_finite_demo_rows_raise():
    agent, _ = make_amp_agent(env_cls=NanDemoEnv)
    agent.init_tensors()
    agent.obs = agent.env_reset()
    with pytest.raises(ValueError, match='fetch_disc_obs_demo.*non-finite'):
        agent.train_epoch()
    assert agent.disc_obs_norm.count.item() == 1        # nothing reached the normalizer
    agent.writer.close()
