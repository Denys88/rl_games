"""`player.render: True` plays with every env, whether or not that env can open a window."""

import inspect

import gymnasium as gym
import numpy as np
import pytest

from rl_games.algos_torch.players import PpoPlayerDiscrete
from rl_games.common.gymnasium_vecenv import GymnasiumVecEnv, SyncVectorEnv
from rl_games.common.player import window_renderer


class ClassicEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (4,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self):
        self.frames = []

    def reset(self, **kwargs):
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        return self.reset()[0], 1.0, True, False, {}

    def render(self, mode='ansi'):   # the old gym call
        self.frames.append(mode)


class AnyArgumentsEnv(ClassicEnv):
    def render(self, **kwargs):
        self.frames.append(kwargs['mode'])


class ForwardingWrapper(gym.Wrapper):
    """The wrapper of gym 0.26: it takes only what its env takes."""

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)


class HumanEnv(ClassicEnv):
    render_mode = 'human'   # as after gym.make(..., render_mode='human'): step() draws

    def step(self, action):
        self.render()
        return super().step(action)

    def render(self):
        self.frames.append(self.render_mode)


class NoWindowEnv(ClassicEnv):
    render_mode = None   # as after gym.make(...)

    def render(self):
        raise AssertionError('Gymnasium warns about a render() without a render mode')


class SimulatorEnv:   # not a Gymnasium env: a render() of its own, no render mode
    observation_space, action_space = ClassicEnv.observation_space, ClassicEnv.action_space
    __init__, reset, step = ClassicEnv.__init__, ClassicEnv.reset, ClassicEnv.step

    def render(self):
        self.frames.append('human')


class NoRenderEnv:   # EnvPool's wrapper has no render()
    observation_space, action_space = ClassicEnv.observation_space, ClassicEnv.action_space
    reset, step = ClassicEnv.reset, ClassicEnv.step


def play(env, actors=1, **env_config):
    PpoPlayerDiscrete({
        'model': {'name': 'discrete_a2c'},
        'network': {'name': 'actor_critic', 'separate': False, 'space': {'discrete': {}},
                    'mlp': {'units': [8], 'activation': 'elu', 'initializer': {'name': 'default'}}},
        'config': {
            'env_name': 'render-test', 'vec_env': env, 'device_name': 'cpu', 'normalize_input': False,
            'env_info': {'observation_space': env.observation_space, 'action_space': env.action_space, 'agents': 1},
            'num_actors': actors, 'env_config': env_config,
            'player': {'games_num': 2, 'max_steps': 2, 'print_stats': False, 'render': True, 'render_sleep': 0},
        },
    }).run()


@pytest.mark.parametrize('env_type', [ClassicEnv, AnyArgumentsEnv, HumanEnv, SimulatorEnv])
@pytest.mark.parametrize('forwarded', [False, True])
@pytest.mark.parametrize('env_config', [{}, {'render_mode': 'human'}])
def test_an_env_with_a_window_draws_once_a_step(env_type, forwarded, env_config, capsys):
    base = env_type()
    if forwarded and env_type is SimulatorEnv:
        pytest.skip('a Gymnasium wrapper takes Gymnasium envs only')
    play(ForwardingWrapper(base) if forwarded else base, **env_config)
    assert base.frames == ['human', 'human']
    assert 'no window' not in capsys.readouterr().out


def test_a_wrapper_with_a_window_of_its_own_is_called():
    class ShowFrames(gym.Wrapper):
        def render(self, mode='rgb_array'):
            self.env.frames.append(mode)

    env = NoWindowEnv()
    play(ShowFrames(env))
    assert env.frames == ['human', 'human']


def test_a_compiled_render_without_a_signature_is_called():
    env = SimulatorEnv()
    env.render = dir   # a builtin whose arguments Python cannot tell, like a method of a C++ simulator
    with pytest.raises(ValueError):
        inspect.signature(env.render)

    assert window_renderer(env, {}) is env.render


@pytest.mark.parametrize('env_type', [NoWindowEnv, NoRenderEnv])
def test_an_env_without_a_window_plays_and_says_so_once(env_type, capsys):
    env = env_type()
    play(env)
    assert capsys.readouterr().out.count('render_mode: human') == 1
    assert not getattr(env, 'frames', [])


def test_a_gymnasium_vector_env_plays(capsys):
    env = GymnasiumVecEnv('CartPole-v1', 2, use_async=False, max_episode_steps=1)
    try:
        play(env, actors=2)
    finally:
        env.env.close()
    assert capsys.readouterr().out.count('render_mode: human') == 1


def test_no_hint_when_the_config_already_sets_the_render_mode(capsys):
    play(NoRenderEnv(), render_mode='human')
    assert 'no window' not in capsys.readouterr().out


def test_a_vector_env_with_a_window_has_no_worker_process():
    # the window library in the worker ignores the signal that ends it, and the player never exits
    env = GymnasiumVecEnv('CartPole-v1', 1, render_mode='human')
    try:
        assert isinstance(env.env, SyncVectorEnv)
    finally:
        env.env.close()
