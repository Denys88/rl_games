"""Shipped configs start: the env and the network each one names exist, and its env can be stepped.

CI has no ale_py, Box2D, minigrid or StarCraft II, so those envs are covered here by stand-ins or skipped.
"""

import glob
import importlib.util
import os
import re
import sys
import types

import gymnasium as gym
import numpy as np
import pytest
import torch
import yaml

import rl_games.torch_runner  # noqa: F401 - registers the library's networks and vecenvs
from rl_games.algos_torch.model_builder import ModelBuilder
from rl_games.common import env_configurations, vecenv

CONFIG_ROOT = os.path.join(os.path.dirname(__file__), '..', 'rl_games', 'configs')


def shipped_configs():
    for path in sorted(glob.glob(os.path.join(CONFIG_ROOT, '**', '*.yaml'), recursive=True)):
        with open(path) as f:
            doc = yaml.safe_load(f)
        if 'params' in doc:   # the smac v2 map files have none
            yield os.path.relpath(path, CONFIG_ROOT), doc['params']


def load(rel):
    with open(os.path.join(CONFIG_ROOT, rel)) as f:
        return yaml.safe_load(f)['params']


def test_every_config_names_an_env_that_exists():
    unknown = [f"{rel}: {params['config']['env_name']}" for rel, params in shipped_configs()
               if params['config']['env_name'] not in env_configurations.configurations
               and 'vecenv_type' not in params['config']]
    assert not unknown, '\n'.join(unknown)


def test_the_documentation_names_configs_that_exist():
    root = os.path.join(os.path.dirname(__file__), '..')
    pages = [os.path.join(root, 'README.md')] + glob.glob(os.path.join(root, 'docs', '*.md'))
    missing = []
    for page in pages:
        with open(page) as f:
            missing += [f'{os.path.basename(page)}: {path}' for path in
                        re.findall(r'rl_games/configs/[\w/.-]+\.yaml', f.read())
                        if not os.path.exists(os.path.join(root, path))]
    assert not missing, '\n'.join(missing)


TEST_ENV_CONFIGS = [rel for rel, _ in shipped_configs() if rel.startswith('test/test_') and 'walker' not in rel]


@pytest.mark.parametrize('rel', TEST_ENV_CONFIGS)
def test_the_env_of_a_test_config_steps(rel):
    config = load(rel)['config']
    assert env_configurations.configurations[config['env_name']]['vecenv_type'] == 'RAY'
    try:
        worker = vecenv.RayWorker(config['env_name'], dict(config['env_config']))
    except gym.error.DependencyNotInstalled as e:
        pytest.skip(str(e))
    info = worker.get_env_info()
    obs = worker.reset()
    assert ('state' in obs) == info['use_global_observations']
    assert env_configurations.get_env_info(worker.env)['value_size'] == info['value_size'], 'the player'
    space = info['action_space']
    action = np.array([s.sample() for s in space]) if isinstance(space, gym.spaces.Tuple) else space.sample()
    worker.step(action)


@pytest.mark.parametrize('rel', ['atari/ppo_pong_envpool_resnet.yaml', 'atari/ppo_breakout_torch_impala.yaml'])
def test_a_recurrent_resnet_builds_for_a_gymnasium_action_count(rel):
    # Discrete.n is a np.int64, and the RNN's input size includes it (require_last_actions)
    params = load(rel)
    image = (4, 84, 84) if not params['network']['cnn'].get('permute_input', True) else (84, 84, 4)
    model = ModelBuilder().load(params).build({
        'actions_num': gym.spaces.Discrete(6).n, 'input_shape': {'observation': image, 'reward': (), 'last_action': ()},
        'num_seqs': 2, 'value_size': 1, 'normalize_value': False, 'normalize_input': False})
    assert model.is_rnn()


@pytest.mark.parametrize('rel', ['minigrid/lava_rnn_img.yaml', 'minigrid/minigrid_rnn_img.yaml'])
def test_minigrid_images_have_the_declared_size(rel):
    pytest.importorskip('minigrid')
    env = env_configurations.create_minigrid_env(**load(rel)['config']['env_config'])
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape


@pytest.mark.parametrize('name', ['CarRacing-v3', 'CartPoleMaskedVelocity-v1', 'BipedalWalkerCnn-v3',
                                  'BipedalWalkerHardcoreCnn-v3', 'multiwalker_env'])
def test_an_env_creator_passes_the_render_mode_on(name):
    if name != 'CartPoleMaskedVelocity-v1':
        pytest.importorskip('Box2D')
    if name == 'multiwalker_env':
        pytest.importorskip('pettingzoo')
    env = env_configurations.configurations[name]['env_creator'](render_mode='rgb_array')
    assert env.render_mode == 'rgb_array'
    if importlib.util.find_spec('pygame'):
        env.reset()
        assert env.render().ndim == 3


def test_configs_for_gymnasium_vector_envs_have_no_argument_of_the_old_wrappers():
    native = {name for name, entry in env_configurations.configurations.items() if entry == {'vecenv_type': 'GYMNASIUM'}}
    wrong = [rel for rel, params in shipped_configs() if params['config']['env_name'] in native
             and 'steps_limit' in (params['config'].get('env_config') or {})]
    assert not wrong, f'gymnasium.make() takes max_episode_steps: {wrong}'


def test_the_tcnn_config_builds_a_network_that_ppo_can_train(monkeypatch):
    # tinycudann needs CUDA: a linear layer with its interface stands in
    fake = types.ModuleType('tinycudann')
    fake.NetworkWithInputEncoding = lambda n_input_dims, n_output_dims, **kwargs: torch.nn.Linear(n_input_dims, n_output_dims)
    monkeypatch.setitem(sys.modules, 'tinycudann', fake)
    params = load('ppo_walker_tcnn.yaml')
    for module in params['config']['import_modules']:
        __import__(module)
    model = ModelBuilder().load(params).build({
        'actions_num': 4, 'input_shape': (24,), 'num_seqs': 1, 'value_size': 1,
        'normalize_value': False, 'normalize_input': False})
    out = model({'is_train': True, 'obs': torch.zeros(2, 24), 'prev_actions': torch.zeros(2, 4)})
    assert out['mus'].shape == (2, 4)
    assert model.get_aux_loss() is None


class FakeStarCraft2Env:
    """The calls SMACEnv makes; every episode ends at the time limit, after two steps."""

    episode_limit = 2

    def __init__(self, **kwargs):
        self._episode_steps = 0

    def get_env_info(self):
        return {'n_actions': 5, 'n_agents': 3, 'obs_shape': 30, 'state_shape': 48}

    def get_obs(self):
        return [np.zeros(30, dtype=np.float32)] * 3

    def get_state(self):
        return np.zeros(48, dtype=np.float32)

    def reset(self):
        self._episode_steps = 0
        return self.get_obs(), self.get_state()

    def step(self, actions):
        self._episode_steps += 1
        return 1.0, self._episode_steps == self.episode_limit, {}

    def get_avail_actions(self):
        return [[1] * 5] * 3

    def save_replay(self):
        pass


@pytest.fixture
def fake_starcraft(monkeypatch):
    module = types.ModuleType('smac.env')
    module.StarCraft2Env, module.MultiAgentEnv = FakeStarCraft2Env, object
    monkeypatch.setitem(sys.modules, 'smac', types.ModuleType('smac'))
    monkeypatch.setitem(sys.modules, 'smac.env', module)
    monkeypatch.delitem(sys.modules, 'rl_games.envs.smac_env', raising=False)
    yield
    sys.modules.pop('rl_games.envs.smac_env', None)   # it holds the fake


def test_the_env_of_every_starcraft_config_steps(fake_starcraft):
    count = 0
    for rel, params in shipped_configs():
        config = params['config']
        if config['env_name'] not in ('smac', 'smac_cnn'):
            continue
        count += 1
        worker = vecenv.RayWorker(config['env_name'], dict(config['env_config']))
        info = worker.get_env_info()
        assert env_configurations.get_env_info(worker.env)['agents'] == info['agents'], f'{rel}: the player'
        ModelBuilder().load(params).build({
            'actions_num': 5 if info['agents'] > 1 else [5] * 3, 'input_shape': info['observation_space'].shape,
            'num_seqs': 1, 'value_size': 1, 'normalize_value': False, 'normalize_input': False})
        worker.reset()
        action = np.zeros(3, dtype=np.int64)
        worker.step(action)
        _, _, done, info = worker.step(action)
        assert np.all(done) and np.all(info['time_outs']), rel
        assert np.size(done) == np.size(info['time_outs']) == worker.get_number_of_agents(), rel
    assert count > 50, 'found too few StarCraft configs; path wrong?'


@pytest.mark.parametrize('env_name, stacked_state', [('smac', (2 * 48,)), ('smac_cnn', (2, 48))])
def test_starcraft_as_a_single_agent_steps_with_stacked_frames(fake_starcraft, env_name, stacked_state):
    worker = vecenv.RayWorker(env_name, {'name': '3m', 'frames': 2, 'central_value': True, 'as_single_agent': True})
    assert worker.get_env_info()['observation_space'].shape == stacked_state
    assert worker.reset().shape == stacked_state
    assert worker.env.has_action_mask() and worker.get_action_mask().shape == (1, 3 * 5)
    obs, reward, done, _ = worker.step(np.zeros(3, dtype=np.int64))
    assert obs.shape == stacked_state and reward == 1.0 and not done


class EndsAtTheLimit(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, terminated):
        self.terminated = terminated

    def reset(self, **kwargs):
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        return np.ones(1, dtype=np.float32), 1.0, self.terminated, True, {}


@pytest.mark.parametrize('terminated', [False, True])
def test_a_ray_worker_reports_no_time_out_for_a_true_termination(monkeypatch, terminated):
    # the learner reads "terminated" as done & ~time_outs: a true end at the time limit must not bootstrap
    monkeypatch.setitem(env_configurations.configurations, 'ends_at_the_limit',
                        {'vecenv_type': 'RAY', 'env_creator': lambda: EndsAtTheLimit(terminated)})
    worker = vecenv.RayWorker('ends_at_the_limit', {})
    worker.reset()
    _, _, done, info = worker.step(0)
    assert done and bool(info['time_outs']) == (not terminated)
