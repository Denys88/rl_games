"""What was written for rl_games 1.6 and has to keep working: observers, env names, envs a script registers."""

import os
import sys

import gymnasium as gym
import numpy as np
import pytest
import torch
import yaml

from rl_games.common import env_configurations, vecenv
from rl_games.common.algo_observer import AlgoObserver
from rl_games.common.pbt import MultiObserver
from rl_games.common.wrappers import WarpFrame
from rl_games.torch_runner import Runner
from tests.test_ray_vecenv_dicts import inline_ray  # noqa: F401  (a fixture)

CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'rl_games', 'configs')


def small_run(name, tmp_path, **changes):
    """A shipped config, cut down to one epoch on the CPU."""
    with open(os.path.join(CONFIGS, name)) as f:
        doc = yaml.safe_load(f)
    doc['params']['config'].update(train_dir=str(tmp_path), device='cpu', max_epochs=1, num_actors=2, horizon_length=8,
                                   minibatch_size=16, env_config={'use_async': False}, **changes)
    return doc


class ObserverOf16:
    """The six hooks of 1.6 and no base class, like the observer of Isaac Lab's benchmark."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name not in ('before_init', 'after_init', 'process_infos', 'after_steps', 'after_clear_stats',
                        'after_print_stats'):
            raise AttributeError(name)
        return lambda *args: self.calls.append(name)


@pytest.mark.parametrize('config', ['ppo_cartpole.yaml', 'ppo_pendulum.yaml'])
def test_an_observer_without_the_new_hooks_trains(config, tmp_path):
    observer = ObserverOf16()
    runner = Runner(observer)
    runner.load(small_run(config, tmp_path))
    runner.run({'train': True})
    assert 'after_print_stats' in observer.calls


def test_several_observers_may_include_one_without_the_new_hooks():
    observer, new = ObserverOf16(), AlgoObserver()
    called = []
    new.before_steps = lambda: called.append('before_steps')
    new.after_train = called.append
    observers = MultiObserver([observer, new])
    observers.before_steps()
    observers.after_train('max_epochs')
    assert called == ['before_steps', 'max_epochs']


def test_openai_gym_is_still_a_name_for_any_gymnasium_env(inline_ray):  # noqa: F811
    env = vecenv.create_vec_env('openai_gym', 2, name='CartPole-v1')
    assert env.reset().shape == (2, 4)


@pytest.mark.parametrize('look_up', [
    lambda name: vecenv.create_vec_env(name, 1),
    lambda name: env_configurations.get_obs_and_action_spaces_from_config({'env_name': name}),
])
def test_an_unknown_env_name_says_where_the_old_names_went(look_up):
    with pytest.raises(KeyError, match="'LunarLander-v2' is not registered.*https://.*MIGRATING_TO_2.0.md.*LunarLander-v3"):
        look_up('LunarLander-v2')


@pytest.mark.parametrize('name', ['PongNoFrameskip-v4', 'BreakoutNoFrameskip-v4', 'MsPacmanNoFrameskip-v4'])
def test_the_noframeskip_games_repeat_no_action_by_chance(name):
    """That is what these names mean in ALE, and 1.6.5 built them so."""
    pytest.importorskip('ale_py')
    env = vecenv.create_vec_env(name, 1, use_async=False)
    assert env.env.envs[0].unwrapped.ale.getFloat('repeat_action_probability') == 0.0
    env.close()


class Reach(gym.Env):
    observation_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)

    def reset(self, seed=None, options=None):
        return np.zeros(3, np.float32), {}

    def step(self, action):
        return np.zeros(3, np.float32), 0.0, False, False, {}


def test_ray_workers_build_an_env_that_the_script_registered(inline_ray, monkeypatch):  # noqa: F811
    """A Ray worker is a new process: it imports rl_games again and knows only the library's own envs."""
    library = dict(env_configurations.configurations)
    monkeypatch.setitem(env_configurations.configurations, 'my_env',
                        {'env_creator': lambda **kwargs: Reach(), 'vecenv_type': 'RAY'})
    build = vecenv.RayWorker.__init__

    def build_in_a_new_process(self, *args):
        with monkeypatch.context() as worker:
            worker.setattr(env_configurations, 'configurations', library)
            build(self, *args)

    monkeypatch.setattr(vecenv.RayWorker, '__init__', build_in_a_new_process)
    assert vecenv.create_vec_env('my_env', 2).reset().shape == (2, 3)


@pytest.mark.parametrize('vecenv_type', ['RAY', 'GYMNASIUM'])
def test_an_observer_can_read_what_an_env_reports(vecenv_type, inline_ray, monkeypatch):  # noqa: F811
    class Success(Reach):
        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            return obs, reward, terminated, truncated, {**info, 'success': 0.5}

    monkeypatch.setitem(env_configurations.configurations, 'success', {
        'vecenv_type': vecenv_type, 'env_creator': lambda **kwargs: Success()})
    env = vecenv.create_vec_env('success', 3)
    env.reset()
    infos = env.step(np.zeros((3, 1), dtype=np.float32))[3]
    assert [info['success'] for info in infos['worker_infos']] == [0.5] * 3


def play_and_count_closed_envs(tmp_path, monkeypatch, **changes):
    closed = []
    close = gym.vector.SyncVectorEnv.close
    monkeypatch.setattr(gym.vector.SyncVectorEnv, 'close', lambda self: (closed.append(self), close(self)))
    runner = Runner()
    runner.load(small_run('ppo_cartpole.yaml', tmp_path, device_name='cpu',
                          player={'games_num': 2, 'render': False}, **changes))
    runner.run({'train': False, 'play': True})
    return len(closed)


def test_play_closes_the_gymnasium_envs(tmp_path, monkeypatch):
    assert play_and_count_closed_envs(tmp_path, monkeypatch) == 1


def test_play_leaves_an_env_of_the_caller_open(tmp_path, monkeypatch):
    env = vecenv.create_vec_env('CartPole-v1', 2, use_async=False)
    assert play_and_count_closed_envs(tmp_path, monkeypatch, vec_env=env, env_info=env.get_env_info()) == 0


def test_a_vec_env_closes_the_envs_of_an_env_creator():
    closed = []

    class Counted(Reach):
        def close(self):
            closed.append(self)

    vecenv.GymnasiumVecEnv('my_env', 3, env_creator=lambda **kwargs: Counted()).close()
    assert len(closed) == 3


def test_the_env_settings_of_a_training_also_play():
    """The player builds one env from the same env_config, and `use_async` is a setting of the training's vector env."""
    creator = env_configurations.configurations['gymnasium']['env_creator']
    env = creator(env_name='CartPole-v1', use_async=False, flatten_obs=True)
    assert env.observation_space.shape == (4,)


@pytest.mark.parametrize('world_size, reported', [('2', True), ('1', False), ('', False)])
def test_torchrun_without_multi_gpu_is_reported(world_size, reported, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('WORLD_SIZE', world_size)
    Runner().load(small_run('ppo_cartpole.yaml', tmp_path))   # multi_gpu: False
    assert ('multi_gpu' in capsys.readouterr().out) == reported


def test_a_missing_opencv_is_named(monkeypatch):
    """It is not installed with rl_games."""
    monkeypatch.setitem(sys.modules, 'cv2', None)
    with pytest.raises(ImportError, match='opencv-python'):
        WarpFrame(Reach()).observation(np.zeros((210, 160, 3), np.uint8))


def test_the_version_can_be_read():
    import rl_games
    assert rl_games.__version__
