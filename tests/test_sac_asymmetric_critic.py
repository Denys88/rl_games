"""SAC with `asymmetric_critic: True`: the critic reads the env's `states` as well, the policy only `obs`."""
import copy
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from rl_games.algos_torch import model_builder, network_builder
from rl_games.algos_torch.players import SACPlayer
from rl_games.common import env_configurations
from rl_games.common.ivecenv import IVecEnv
from rl_games.torch_runner import Runner

OBS, STATES, ACTIONS = 4, 3, 2
NETWORKS = {
    'plain': {'name': 'soft_actor_critic', 'separate': True, 'log_std_bounds': [-5, 1],
              'mlp': {'units': [16, 16], 'activation': 'relu', 'initializer': {'name': 'default'}}},
    'flash': {'name': 'flash_sac', 'actor': {'units': 16, 'blocks': 1},
              'critic': {'units': 16, 'blocks': 1, 'num_bins': 21, 'v_min': -5.0, 'v_max': 5.0}},
}


class TwoViews(IVecEnv):
    """Every number in `obs` and `states` is different, and every env has its own episode length."""

    def __init__(self, num_envs, final_observation=True, states=True):
        self.num_envs, self.final_observation, self.with_states = num_envs, final_observation, states
        self.t = torch.zeros(num_envs)
        self.returned, self.final = [], []

    def get_env_info(self):
        info = {'observation_space': gym.spaces.Box(-np.inf, np.inf, (OBS,), np.float32),
                'action_space': gym.spaces.Box(-1, 1, (ACTIONS,), np.float32)}
        if self.with_states:
            info['state_space'] = gym.spaces.Box(-np.inf, np.inf, (STATES,), np.float32)
        return info

    def view(self, columns, first):
        env = torch.arange(self.num_envs).unsqueeze(1)
        return (first + torch.arange(columns) + 10 * env + 100 * self.t.unsqueeze(1)) / 1000

    def views(self):
        obs = {'obs': self.view(OBS, 0), 'states': self.view(STATES, OBS)}
        return obs if self.with_states else obs['obs']

    def reset(self):
        self.t[:] = 0
        self.returned.append(self.views())
        return self.returned[-1]

    def step(self, actions):
        assert actions.shape == (self.num_envs, ACTIONS)
        self.t += 1
        late = self.t >= 3 + torch.arange(self.num_envs) % 3
        infos = {'time_outs': late.clone()}
        self.final.append((late.clone(), self.views()))
        if self.final_observation:
            infos['final_observation'] = self.views()
        self.t[late] = 0
        self.returned.append(self.views())
        return self.returned[-1], torch.ones(self.num_envs), late.float(), infos


class OneEnv(gym.Env):
    """Registered with an `env_creator`, as docs/HOW_TO_RL_GAMES.md says: a training runs several of it, --play runs one."""
    use_central_value = True
    observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS,), np.float32)
    state_space = gym.spaces.Box(-np.inf, np.inf, (STATES,), np.float32)

    def __init__(self, actions=ACTIONS):
        self.action_space = gym.spaces.Box(-1, 1, (actions,), np.float32)

    def views(self):
        return {'obs': np.full(OBS, self.t / 10, np.float32), 'state': np.full(STATES, self.t, np.float32)}

    def reset(self, seed=None, options=None):
        self.t = 0
        return self.views(), {}

    def step(self, action):
        assert action.shape == self.action_space.shape
        self.t += 1
        return self.views(), 1.0, False, self.t == 5, {}


def params_for(env, network, **config):
    return {
        'seed': 3, 'algo': {'name': 'sac'}, 'model': {'name': 'soft_actor_critic'},
        'network': {**NETWORKS[network], **config.pop('more_network', {})},
        'config': {
            'name': 'two_views', 'env_name': 'two-views', 'device': 'cpu', 'device_name': 'cpu',
            'num_actors': env.num_envs, 'env_info': env.get_env_info(), 'reward_shaper': {},
            'asymmetric_critic': True, 'gamma': 0.99, 'critic_tau': 0.01, 'init_alpha': 0.1, 'learnable_temperature': True,
            'actor_lr': 1e-3, 'critic_lr': 1e-3, 'alpha_lr': 1e-3, 'batch_size': 16, 'num_steps_per_episode': 6,
            'num_updates_per_step': 1, 'num_warmup_steps': 1, 'replay_buffer_size': 1000, 'max_epochs': 3,
            'print_stats': False, 'save_best_after': 10 ** 6, 'save_frequency': 0, **config}}


def trained_agent(tmp_path, env, network, **config):
    runner = Runner()
    runner.load({'params': params_for(env, network, train_dir=str(tmp_path), **config)})
    runner.params['config']['vec_env'] = env
    agent = runner.algo_factory.create('sac', base_name='two_views', params=runner.params)
    agent.train()
    return agent


def joined(views):
    return torch.cat([views['obs'], views['states']], dim=-1)


@pytest.mark.parametrize('normalize_input', [False, True])
@pytest.mark.parametrize('network', NETWORKS)
def test_states_change_the_value_and_not_the_action(tmp_path, network, normalize_input):
    agent = trained_agent(tmp_path, TwoViews(6), network, normalize_input=normalize_input)
    net = agent.model.sac_network
    agent.set_eval()
    views = {'obs': torch.randn(8, OBS), 'states': torch.randn(8, STATES)}
    others = {'obs': views['obs'], 'states': torch.randn(8, STATES)}
    a, b = (agent.preproc_obs(joined(v)) for v in (views, others))

    torch.testing.assert_close(net.actor(a).mean, net.actor(b).mean, rtol=0, atol=0)
    action = net.actor(a).mean
    assert not torch.allclose(net.critic(a, action)[0], net.critic(b, action)[0])
    first = next(m for name, m in net.actor.named_parameters() if 'weight' in name and m.dim() == 2)
    assert first.shape[-1] == OBS


@pytest.mark.parametrize('final_observation', [False, True])
@pytest.mark.parametrize('memory_efficient', [False, True])
def test_the_replay_holds_both_views_of_the_same_step(tmp_path, memory_efficient, final_observation):
    env = TwoViews(6, final_observation)
    agent = trained_agent(tmp_path, env, 'flash', replay_memory_efficient=memory_efficient)
    batch = agent.replay_buffer.sample_batch(512)
    returned = torch.stack([joined(v) for v in env.returned])
    before = {tuple(row.tolist()): (step, e) for step, views in enumerate(returned) for e, row in enumerate(views)}
    assert batch['obs'].shape[-1] == OBS + STATES
    late_rows = 0
    for obs, next_obs, truncated in zip(batch['obs'], batch['next_obs'], batch['truncated']):
        offset = obs[1] - obs[0]
        torch.testing.assert_close(obs, obs[0] + offset * torch.arange(OBS + STATES), rtol=0, atol=1e-5)   # one step, one env
        e = before[tuple(obs.tolist())][1]
        want = obs if truncated and not final_observation else obs + 0.1
        torch.testing.assert_close(next_obs, want, rtol=0, atol=1e-5, msg=lambda m: f'env {e}, time-out {bool(truncated)}: {m}')
        late_rows += int(truncated)
    assert late_rows > 20


@pytest.mark.parametrize('normalize_input', [False, True])
@pytest.mark.parametrize('network', NETWORKS)
def test_the_player_needs_only_the_obs(tmp_path, network, normalize_input):
    env = TwoViews(6)
    agent = trained_agent(tmp_path, env, network, normalize_input=normalize_input)
    agent.save(str(tmp_path / 'policy'))
    params = params_for(env, network, normalize_input=normalize_input)
    params['config']['vec_env'] = env
    player = SACPlayer(params)
    player.restore(str(tmp_path / 'policy.pth'))

    agent.set_eval()
    views = env.reset()
    obs = player.env_reset(env)
    assert obs.shape == (6, OBS)
    player.get_batch_size(obs, 1)
    torch.testing.assert_close(player.get_action(obs, is_deterministic=True), agent.act(joined(views), None, sample=False))


@pytest.mark.parametrize('change, message', [
    (dict(env=dict(states=False)), 'state_space'),
    (dict(config=dict(replay_obs_compactor='a:b', replay_memory_efficient=True)), 'replay_obs_compactor'),
    (dict(config=dict(more_network=dict(obs_window=dict(size=2, steps=2)))), 'obs_window'),
])
def test_what_does_not_work_says_so(tmp_path, change, message):
    env = TwoViews(6, **change.get('env', {}))
    with pytest.raises(ValueError, match=f'asymmetric_critic.*{message}'):
        trained_agent(tmp_path, env, 'flash', **change.get('config', {}))


def test_several_agents_an_env_say_so(tmp_path):
    env = TwoViews(6)
    info = env.get_env_info
    env.get_env_info = lambda: {**info(), 'agents': 2}
    with pytest.raises(ValueError, match='asymmetric_critic.*agents'):
        trained_agent(tmp_path, env, 'flash')


@pytest.mark.parametrize('asymmetric_critic', [False, True])
@pytest.mark.parametrize('actions', [1, 2])
def test_the_runner_trains_and_plays_an_env_from_its_creator(tmp_path, monkeypatch, asymmetric_critic, actions):
    # --play makes one env with the env_creator. Its info comes from another function than in training.
    monkeypatch.setitem(env_configurations.configurations, 'one-env',
                        {'vecenv_type': 'GYMNASIUM', 'env_creator': lambda **_: OneEnv(actions)})
    params = params_for(TwoViews(4), 'plain', env_name='one-env', asymmetric_critic=asymmetric_critic, max_steps=10,
                        train_dir=str(tmp_path), full_experiment_name='run', player={'games_num': 2})
    del params['config']['env_info']

    def run(**args):
        runner = Runner()
        runner.load({'params': copy.deepcopy(params)})
        runner.run(args)
    run(train=True, play=False)
    policy, = (tmp_path / 'run' / 'nn').glob('*.pth')
    run(train=False, play=True, checkpoint=str(policy))


@pytest.mark.parametrize('env', [
    OneEnv(), gym.Wrapper(OneEnv()),
    # Isaac Lab: the wrapper reports the space of one env, the env inside has a row for every env
    SimpleNamespace(observation_space=OneEnv.observation_space, action_space=OneEnv().action_space, state_space=OneEnv.state_space,
                    unwrapped=SimpleNamespace(state_space=gym.spaces.Box(-np.inf, np.inf, (1, STATES), np.float32))),
], ids=['own', 'wrapped', 'isaac_lab'])
def test_env_info_of_a_single_env_has_the_state_space(env):
    assert env_configurations.get_env_info(env)['state_space'] == OneEnv.state_space


def test_env_info_of_an_env_without_states_has_no_state_space():
    assert 'state_space' not in env_configurations.get_env_info(gym.make('Pendulum-v1'))


def test_a_network_whose_actor_would_read_the_states_is_refused(tmp_path, monkeypatch):
    class OwnNetwork(network_builder.SACBuilder.Network):
        def __init__(self, params, **kwargs):
            kwargs.pop('actor_obs_dim')  # written before asymmetric_critic existed: the actor gets obs_dim, which has the states
            super().__init__(params, **kwargs)

    class OwnBuilder(network_builder.SACBuilder):
        def build(self, name, **kwargs):
            return OwnNetwork(self.params, **kwargs)

    monkeypatch.setitem(NETWORKS, 'own', {**NETWORKS['plain'], 'name': 'own_sac'})
    model_builder.register_network('own_sac', lambda **_: OwnBuilder())
    with pytest.raises(ValueError, match='asymmetric_critic.*actor_obs_dim'):
        trained_agent(tmp_path, TwoViews(6), 'own')


@pytest.mark.parametrize('returned', [lambda views: views['obs'], lambda views: {'obs': views['obs']}], ids=['tensor', 'dict'])
def test_an_env_that_reports_states_and_returns_none_says_so(tmp_path, returned):
    env = TwoViews(6)
    views = env.views
    env.views = lambda: returned(views())
    with pytest.raises(ValueError, match='asymmetric_critic.*states'):
        trained_agent(tmp_path, env, 'plain')


@pytest.mark.parametrize('space', ['observation_space', 'state_space'])
@pytest.mark.parametrize('kind', ['dict', 'image'])
def test_spaces_that_are_not_flat_say_so(tmp_path, space, kind):
    env = TwoViews(6)
    info = env.get_env_info()
    info[space] = gym.spaces.Dict({'a': info[space]}) if kind == 'dict' else gym.spaces.Box(0, 1, (3, 8, 8), np.float32)
    env.get_env_info = lambda: info
    with pytest.raises(ValueError, match='asymmetric_critic needs flat obs and states'):
        trained_agent(tmp_path, env, 'plain')
