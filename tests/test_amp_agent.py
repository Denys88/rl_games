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
from tests.test_sac_correctness import SameStepFakeVecEnv, EP_LEN, ACT_DIM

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


@pytest.mark.parametrize('clip', [None, 4.0])
def test_norm_adv_clip_bounds_the_advantage_of_a_rare_huge_reward(clip):
    """MimicKit's `norm_adv_clip`: one step that pays a thousand times the others must not own the update."""
    agent, _ = make_amp_agent(amp={'norm_adv_clip': clip})
    batch = _rollout(agent)
    batch['returns'][5] += 1000.0
    agent.prepare_dataset(batch)
    advantages = agent.dataset.values_dict['advantages']
    if clip is None:
        assert advantages.abs().max() > 5.0, 'without the clip the outlier stands'
    else:
        assert advantages.abs().max() <= clip and (advantages.abs() == clip).sum() >= 1
        assert advantages.abs().median() > 0.01, 'the other steps keep their advantages'


def test_restore_warmup_epochs_hold_the_policy_while_the_discriminator_trains(tmp_path):
    """A restored run starts with every env freshly reset and an empty replay: its first updates were up to 600
    times the usual size (KL 12.9 in one epoch) and wiped out a learned skill. During the warm-up the policy
    does not move; the discriminator and its replay catch up."""
    agent, _ = make_amp_agent(seed=1)
    _train(agent, 2)
    agent.save(str(tmp_path / 'ckpt'))

    other, _ = make_amp_agent(seed=99, amp={'restore_warmup_epochs': 2})
    other.restore(str(tmp_path / 'ckpt.pth'))
    other.init_tensors()
    other.obs = other.env_reset()
    policy = [p.detach().clone() for p in other.model.parameters()]
    disc = [p.detach().clone() for p in other.disc.parameters()]
    lr = other.last_lr
    assert lr > 0
    for _ in range(2):
        other.train_epoch()
        assert all(torch.equal(a, b) for a, b in zip(policy, other.model.parameters())), 'the policy is held'
    assert any(not torch.equal(a, b) for a, b in zip(disc, other.disc.parameters())), 'the discriminator trains'
    other.train_epoch()
    assert any(not torch.equal(a, b) for a, b in zip(policy, other.model.parameters())), 'then the policy trains again'
    assert other.last_lr == lr and all(group['lr'] == lr for group in other.optimizer.param_groups)

    fresh, _ = make_amp_agent(seed=3, amp={'restore_warmup_epochs': 2})
    start = [p.detach().clone() for p in fresh.model.parameters()]
    _train(fresh, 1)
    assert any(not torch.equal(a, b) for a, b in zip(start, fresh.model.parameters())), 'a run from scratch trains at once'
    for a in (agent, other, fresh):
        a.writer.close()


CONTROLLER = ('a2c_network.actor_mlp.0.bias', 'a2c_network.mu.weight', 'a2c_network.mu.bias')
FIRST = 'a2c_network.actor_mlp.0.weight'


def test_controller_lr_scale_shrinks_the_actors_step_but_not_the_new_columns():
    """The 2v2 run starts from the solo controller: its weights learn at a tenth of the rate, the first layer's
    columns for the inputs that are new (from `controller_inputs` on) and the critic at the full rate."""
    agent, _ = make_amp_agent(seed=1, amp={'controller_lr_scale': 0.1, 'controller_inputs': 3})
    params = dict(agent.model.named_parameters())
    before = {name: p.detach().clone() for name, p in params.items()}
    agent.optimizer.zero_grad()
    sum(p.sum() for p in params.values() if p.requires_grad).backward()        # every gradient is 1: Adam's first step is lr
    agent.trancate_gradients_and_step()
    moved = {name: params[name].detach() - before[name] for name in params}
    lr = agent.last_lr
    near = lambda tensor, step: torch.allclose(tensor, torch.full_like(tensor, step), atol=3e-7)
    assert near(moved[FIRST][:, 3:], -lr) and near(moved[FIRST][:, :3], -0.1 * lr)
    assert all(near(moved[name], -0.1 * lr) for name in CONTROLLER)
    assert near(moved['a2c_network.value.weight'], -lr) and near(moved['a2c_network.value.bias'], -lr)
    agent.writer.close()


def test_controller_lr_scale_zero_freezes_the_controller_through_training():
    agent, _ = make_amp_agent(seed=1, amp={'controller_lr_scale': 0.0, 'controller_inputs': 1})
    params = dict(agent.model.named_parameters())
    before = {name: p.detach().clone() for name, p in params.items()}
    disc = [p.detach().clone() for p in agent.disc.parameters()]
    _train(agent, 2)
    assert all(torch.equal(params[name], before[name]) for name in CONTROLLER)
    # (the fake env's last observation number is always 0: that column has no gradient and stays in any case)
    assert torch.equal(params[FIRST][:, :1], before[FIRST][:, :1]) and not torch.equal(params[FIRST][:, 1:], before[FIRST][:, 1:])
    assert not torch.equal(params['a2c_network.value.weight'], before['a2c_network.value.weight']), 'the critic learns'
    assert any(not torch.equal(a, b) for a, b in zip(disc, agent.disc.parameters())), 'and so does the discriminator'
    agent.writer.close()


def test_controller_hold_epochs_keeps_the_controller_still_at_first_and_trains_it_after():
    """A run on pretrained skills with a new critic and a new discriminator: the skills take no step in the run's
    first epochs, while those two learn what they are worth, and are trained after that."""
    agent, _ = make_amp_agent(seed=1, amp={'controller_hold_epochs': 2})
    params = dict(agent.model.named_parameters())
    before = {name: p.detach().clone() for name, p in params.items()}
    agent.init_tensors()
    agent.obs = agent.env_reset()
    for _ in range(2):
        agent.update_epoch()
        agent.train_epoch()
    assert all(torch.equal(params[name], before[name]) for name in CONTROLLER + (FIRST,))
    assert not torch.equal(params['a2c_network.value.weight'], before['a2c_network.value.weight']), 'the critic learns meanwhile'
    agent.update_epoch()
    agent.train_epoch()
    assert all(not torch.equal(params[name], before[name]) for name in CONTROLLER)
    agent.writer.close()


def test_controller_hold_epochs_leaves_the_new_columns_training_and_gives_way_to_the_scale():
    agent, _ = make_amp_agent(seed=1, amp={'controller_hold_epochs': 1, 'controller_lr_scale': 0.1, 'controller_inputs': 3})
    params = dict(agent.model.named_parameters())
    lr = agent.last_lr
    near = lambda tensor, step: torch.allclose(tensor, torch.full_like(tensor, step), atol=3e-7)

    def one_step():
        before = {name: p.detach().clone() for name, p in params.items()}
        agent.optimizer.zero_grad()
        sum(p.sum() for p in params.values() if p.requires_grad).backward()    # every gradient is 1: Adam's step is lr
        agent.trancate_gradients_and_step()
        return {name: params[name].detach() - before[name] for name in params}

    agent.update_epoch()                            # the run's first epoch: held
    moved = one_step()
    assert near(moved[FIRST][:, 3:], -lr) and near(moved[FIRST][:, :3], 0.0)
    assert all(near(moved[name], 0.0) for name in CONTROLLER)
    assert near(moved['a2c_network.value.weight'], -lr)
    agent.update_epoch()                            # the second: the scale
    moved = one_step()
    assert near(moved[FIRST][:, 3:], -lr) and near(moved[FIRST][:, :3], -0.1 * lr)
    assert all(near(moved[name], -0.1 * lr) for name in CONTROLLER)
    agent.writer.close()


def test_controller_settings_are_checked():
    with pytest.raises(ValueError, match='controller_lr_scale'):
        make_amp_agent(amp={'controller_lr_scale': -0.1})
    with pytest.raises(ValueError, match='controller_inputs'):
        make_amp_agent(amp={'controller_lr_scale': 0.1, 'controller_inputs': 9})          # the observation is 4 wide
    with pytest.raises(ValueError, match='controller_hold_epochs'):
        make_amp_agent(amp={'controller_hold_epochs': -1})
    agent, _ = make_amp_agent(seed=1)
    assert agent._controller_steps == [], 'by default every weight takes the whole step'
    agent.writer.close()


def test_disc_reward_schedule_fades_the_style_weight_with_the_frames():
    agent, _ = make_amp_agent(amp={'task_reward_weight': 1.0, 'disc_reward_weight': 0.3,
                                   'disc_reward_schedule': {'to': 0.1, 'start_frame': 1000, 'frames': 2000}})
    for frame, weight in ((0, 0.3), (1000, 0.3), (2000, 0.2), (3000, 0.1), (9000, 0.1)):
        agent.frame = frame
        assert agent.style_weight() == pytest.approx(weight), frame
    plain, _ = make_amp_agent(amp={'disc_reward_weight': 0.3})
    plain.frame = 10 ** 9
    assert plain.style_weight() == 0.3, 'no schedule: the weight of the config, whatever the frame'


def test_the_rollout_is_paid_with_the_scheduled_style_weight():
    amp = {'task_reward_weight': 1.0, 'disc_reward_weight': 0.3}
    scheduled, _ = make_amp_agent(amp={**amp, 'disc_reward_schedule': {'to': 0.1, 'start_frame': 0, 'frames': 100}})
    constant, _ = make_amp_agent(amp={**amp, 'disc_reward_weight': 0.1})
    start, _ = make_amp_agent(amp=amp)
    scheduled.frame = 5000                                  # past the schedule's end
    returns = [_rollout(agent)['returns'] for agent in (scheduled, constant, start)]
    torch.testing.assert_close(returns[0], returns[1])
    assert (returns[0] - returns[2]).abs().max() > 1e-3, 'the style weight matters to these returns'
    _train(scheduled, 1)
    assert scheduled.disc_stats['disc_reward_weight'] == pytest.approx(0.1), 'logged with the other amp numbers'


def test_disc_reward_schedule_is_checked():
    for schedule, word in (({'to': 0.1, 'start_frame': 0, 'frames': 100, 'until': 3}, 'until'), ({'to': 0.1, 'start_frame': 0, 'frames': 0}, 'frames'),
                           ({'to': -0.1, 'start_frame': 0, 'frames': 100}, 'to'), ({'start_frame': 0, 'frames': 100}, 'to')):
        with pytest.raises(ValueError, match=word):
            make_amp_agent(amp={'disc_reward_schedule': schedule})


def test_mean_cosine_of_gradients():
    from rl_games.algos_torch.amp_continuous import mean_cosine
    a, b = torch.tensor([1.0, 0.0, 2.0]), torch.tensor([0.0, 3.0, 0.0])
    assert mean_cosine([a, 2 * a]) == pytest.approx(1.0)
    assert mean_cosine([a, a, -a]) == pytest.approx(-1 / 3)
    assert mean_cosine([a, b]) == pytest.approx(0.0)
    assert mean_cosine([a]) is None and mean_cosine([a, torch.zeros(3)]) is None


def test_grad_agreement_is_read_while_the_policy_is_held(tmp_path):
    """Is there a gradient to follow? While a restored policy is held its weights do not move, so the gradients of
    an epoch's minibatches (different envs) are estimates of one and the same gradient: their mean cosine is how
    much of a step is signal. Runs g1a7-g1a18 (14 Dec) walked a good head downhill on noise; this reads it in a
    minute. Once the policy trains nothing is read."""
    agent, _ = make_amp_agent(seed=1, num_envs=8, minibatch_size=ROLLOUT)       # 8 envs: two minibatches an epoch
    _train(agent, 1)
    agent.save(str(tmp_path / 'ckpt'))
    other, _ = make_amp_agent(seed=5, num_envs=8, minibatch_size=ROLLOUT, amp={'restore_warmup_epochs': 2, 'grad_agreement': True})
    assert other.grad_agreement == {}
    other.restore(str(tmp_path / 'ckpt.pth'))
    other.init_tensors()
    other.obs = other.env_reset()
    other.train_epoch()
    read = dict(other.grad_agreement)
    assert set(read) == {'actor'} and -1.0 <= read['actor'] <= 1.0
    other.train_epoch()
    other.train_epoch()                                         # the policy trains: nothing is read
    assert other.grad_agreement == {}
    plain, _ = make_amp_agent(seed=5, num_envs=8, minibatch_size=ROLLOUT, amp={'restore_warmup_epochs': 2})
    plain.restore(str(tmp_path / 'ckpt.pth'))
    _train(plain, 1)
    assert plain.grad_agreement == {}
    for a in (agent, other, plain):
        a.writer.close()


def _skills_with_a_team(network):
    """The network `skills_actor` with a team network (`team_units`) for the fake env: 4 observation numbers."""
    return {'name': 'skills_actor', 'separate': True, 'space': network['space'],
            'mlp': {'units': [16, 8], 'activation': 'relu', 'initializer': {'name': 'default'}},
            'skills': {'proprio_dim': 2, 'latent_dim': 3, 'high_units': [12], 'team_units': [10]}}


def test_head_lr_scale_shrinks_the_heads_step_and_the_team_network_takes_the_whole_of_it():
    """2v2 on a head from the solo drills: the head breaks under a step large enough to learn from, so it and the
    skills take a share of every step (`head_lr_scale`, `controller_lr_scale`) while the team network beside the
    head, new, takes all of it."""
    agent, _ = make_amp_agent(seed=1, network=_skills_with_a_team, normalize_input=False,
                              amp={'head_lr_scale': 0.1, 'controller_lr_scale': 0.2})
    params = dict(agent.model.named_parameters())
    before = {name: p.detach().clone() for name, p in params.items()}
    agent.optimizer.zero_grad()
    sum(p.sum() for p in params.values() if p.requires_grad).backward()        # every gradient is 1: Adam's first step is lr
    agent.trancate_gradients_and_step()
    moved = {name: params[name].detach() - before[name] for name in params}
    lr = agent.last_lr
    near = lambda tensor, step: torch.allclose(tensor, torch.full_like(tensor, step), atol=3e-7)
    head = [name for name in params if name.startswith(('a2c_network.high_mlp.', 'a2c_network.high_out.'))]
    team = [name for name in params if name.startswith('a2c_network.team_')]
    skills = [name for name in params if name.startswith(('a2c_network.actor_mlp.', 'a2c_network.mu.'))]
    assert len(head) == 4 and len(team) == 6 and len(skills) == 6
    assert all(near(moved[name], -0.1 * lr) for name in head)
    assert all(near(moved[name], -lr) for name in team)
    assert all(near(moved[name], -0.2 * lr) for name in skills)
    assert near(moved['a2c_network.value.weight'], -lr)
    agent.writer.close()

    with pytest.raises(ValueError, match='head_lr_scale'):
        make_amp_agent(network=_skills_with_a_team, normalize_input=False, amp={'head_lr_scale': -0.1})
    with pytest.raises(ValueError, match='head_lr_scale found no head'):
        make_amp_agent(amp={'head_lr_scale': 0.1})                              # a plain actor has no head


def test_grad_agreement_reads_the_team_network_as_a_part_of_its_own(tmp_path):
    agent, _ = make_amp_agent(seed=1, num_envs=8, minibatch_size=ROLLOUT, network=_skills_with_a_team, normalize_input=False)
    _train(agent, 1)
    agent.save(str(tmp_path / 'ckpt'))
    other, _ = make_amp_agent(seed=5, num_envs=8, minibatch_size=ROLLOUT, network=_skills_with_a_team, normalize_input=False,
                              amp={'restore_warmup_epochs': 2, 'grad_agreement': True})
    other.restore(str(tmp_path / 'ckpt.pth'))
    other.init_tensors()
    other.obs = other.env_reset()
    other.train_epoch()
    assert set(other.grad_agreement) == {'actor', 'head', 'team'}
    for a in (agent, other):
        a.writer.close()


def test_noise_hold_keeps_each_actors_random_try_for_that_many_steps():
    """`amp.noise_hold`: a try lasts, so that something can come of it before the next one takes it back."""
    def noise(amp):
        agent, _ = make_amp_agent(amp=amp)
        _rollout(agent)
        store = agent.experience_buffer.tensor_dict
        expected = -torch.distributions.Normal(store['mus'], store['sigmas']).log_prob(store['actions']).sum(dim=-1)
        assert torch.allclose(store['neglogpacs'].reshape(expected.shape), expected, atol=1e-4)
        return (store['actions'] - store['mus']) / store['sigmas']

    held = noise({'noise_hold': 4})                                         # (steps, actors, actions)
    fresh = ((held[1:] - held[:-1]).abs() > 1e-4).any(dim=-1)
    for actor in range(held.shape[1]):
        at = fresh[:, actor].nonzero().squeeze(-1).tolist()
        assert at and at[0] < 4 and all(later - before == 4 for before, later in zip(at, at[1:]))
    every = noise({})
    assert ((every[1:] - every[:-1]).abs() > 1e-4).any(dim=-1).all(), 'by default every step draws anew'
    with pytest.raises(ValueError, match='noise_hold'):
        make_amp_agent(amp={'noise_hold': 0})


class ActionsKeptEnv(FakeAMPVecEnv):
    """Keeps the actions it was given."""

    def step(self, actions):
        self.given = [*getattr(self, 'given', []), torch.as_tensor(np.asarray(actions)).clone()]
        return super().step(actions)


def test_noise_keep_lets_noise_last_and_scores_only_what_each_step_adds():
    """`amp.noise_keep`: the env plays noise that fades slowly, PPO sees only the new part of every step. A policy that
    is scored for noise it can read off the robot's pose is pushed along that noise whatever the game pays."""
    envs, keep = 512, 0.9
    agent, fake = make_amp_agent(env_cls=ActionsKeptEnv, num_envs=envs, minibatch_size=envs * HORIZON,
                                 clip_actions=False, amp={'noise_keep': keep})
    for _ in range(4):                                                      # the noise goes on from rollout to rollout
        _rollout(agent)
    store = agent.experience_buffer.tensor_dict
    mus, sigmas, actions = (store[k].reshape(HORIZON, envs, ACT_DIM).cpu() for k in ('mus', 'sigmas', 'actions'))
    new = (actions - mus) / sigmas
    played = (torch.stack(fake.given[-HORIZON:]).reshape(mus.shape) - mus) / sigmas
    expected = -torch.distributions.Normal(mus, sigmas).log_prob(actions).sum(dim=-1)
    assert torch.allclose(store['neglogpacs'].cpu().reshape(expected.shape), expected, atol=1e-4)
    torch.testing.assert_close(played[1:], keep * played[:-1] + new[1:], rtol=1e-3, atol=1e-3)
    assert abs((new[1:] * played[:-1]).mean()) < 0.05, 'what a step adds knows nothing of the noise before it'
    assert abs(new.std() - 1.0) < 0.05
    assert abs(played.std() * (1.0 - keep ** 2) ** 0.5 - 1.0) < 0.08        # so sigma / sqrt(1 - keep^2) is played


def test_noise_keep_is_a_share_and_goes_without_noise_hold():
    for amp in ({'noise_keep': 1.0}, {'noise_keep': -0.1}, {'noise_keep': 0.9, 'noise_hold': 5}):
        with pytest.raises(ValueError, match='noise_keep'):
            make_amp_agent(amp=amp)
    agent, fake = make_amp_agent(env_cls=ActionsKeptEnv, clip_actions=False)             # by default the env plays what PPO is told
    _rollout(agent)
    given = torch.stack(fake.given).reshape(HORIZON, NUM_ENVS, ACT_DIM)
    torch.testing.assert_close(given, agent.experience_buffer.tensor_dict['actions'].cpu().reshape(given.shape))
