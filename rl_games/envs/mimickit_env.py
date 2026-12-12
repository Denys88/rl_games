"""MimicKit's environments (github.com/xbpeng/MimicKit) as an rl_games vec env.

MimicKit is not a dependency of rl_games: point `mimickit_root` (or the MIMICKIT_ROOT environment variable)
at a checkout that has its data extracted into `data/`, and run in a Python environment that has the
simulator MimicKit's engine config names (Newton, Isaac Lab or Isaac Gym).

env_config:
  mimickit_root: the checkout (default: $MIMICKIT_ROOT)
  env_config: MimicKit env file, relative to the checkout (e.g. data/envs/amp_steering_humanoid_env.yaml)
  engine_config: MimicKit engine file (default data/engines/newton_engine.yaml)
  device: cuda:0
  visualize, record_video: False

Observations, rewards and dones stay on the device as tensors. Actions are in [-1, 1] per joint and are scaled
to the env's action bounds here without clamping, as MimicKit's own agents do: use `clip_actions: False`.
An env with discriminator observations (AMP, the tasks built on it) also provides what `amp_continuous` needs:
`disc_obs_space`, `infos['disc_obs']` and `fetch_disc_obs_demo`.
"""

import contextlib
import os
import sys

import numpy as np
import torch
from gymnasium import spaces

from rl_games.common.ivecenv import IVecEnv


@contextlib.contextmanager
def _working_directory(path):
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class MimicKitVecEnv(IVecEnv):
    def __init__(self, config_name, num_actors, **kwargs):
        root = kwargs.pop('mimickit_root', None) or os.environ.get('MIMICKIT_ROOT')
        if not root:
            raise ValueError('MimicKitVecEnv needs mimickit_root in env_config or the MIMICKIT_ROOT environment variable')
        self.root = os.path.abspath(os.path.expanduser(root))
        env_file = kwargs.pop('env_config')
        engine_file = kwargs.pop('engine_config', 'data/engines/newton_engine.yaml')
        self.device = torch.device(kwargs.pop('device', 'cuda:0'))
        visualize = kwargs.pop('visualize', False)
        record_video = kwargs.pop('record_video', False)
        kwargs.pop('seed', None)        # the runner seeds torch, which is what MimicKit draws from
        if kwargs:
            raise ValueError(f'unknown MimicKitVecEnv settings: {sorted(kwargs)}')

        # MimicKit imports its packages by bare name (envs, engines, util, ...) and opens data/... relative
        # to the working directory
        package_dir = os.path.join(self.root, 'mimickit')
        if package_dir not in sys.path:
            sys.path.insert(0, package_dir)
        with _working_directory(self.root):
            import envs.env_builder as env_builder
            import envs.base_env as base_env
            self.env = env_builder.build_env(env_file, engine_file, num_actors, str(self.device),
                                             visualize=visualize, record_video=record_video)
        self._done_null = base_env.DoneFlags.NULL.value
        self._done_time = base_env.DoneFlags.TIME.value
        self.num_envs = self.env.get_num_envs()

        action_space = self.env.get_action_space()
        low = torch.as_tensor(action_space.low, dtype=torch.float32, device=self.device)
        high = torch.as_tensor(action_space.high, dtype=torch.float32, device=self.device)
        self._action_center, self._action_half_range = 0.5 * (high + low), 0.5 * (high - low)
        self.action_space = spaces.Box(-1.0, 1.0, action_space.shape, dtype=np.float32)
        with _working_directory(self.root):
            self.observation_space = self.env.get_obs_space()
            self.has_disc_obs = hasattr(self.env, 'get_disc_obs_space')
            self.disc_obs_space = self.env.get_disc_obs_space() if self.has_disc_obs else None

    def reset(self):
        obs, _ = self.env.reset()
        return obs.clone()

    def step(self, actions):
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        obs, rewards, done_flags, info = self.env.step(actions * self._action_half_range + self._action_center)
        # MimicKit hands out its own buffers and rewrites them in place on reset and on the next step
        rewards = rewards.clone()
        dones = done_flags != self._done_null
        infos = {'time_outs': done_flags == self._done_time}
        if self.has_disc_obs:
            infos['disc_obs'] = info['disc_obs'].clone()      # the window that ends at this step, before the reset
        obs, _ = self.env.reset(dones.nonzero(as_tuple=False).flatten())
        return obs.clone(), rewards, dones.to(torch.uint8), infos

    def fetch_disc_obs_demo(self, n):
        return self.env.fetch_disc_obs_demo(n)

    def get_number_of_agents(self):
        return 1

    def get_env_info(self):
        info = {'observation_space': self.observation_space, 'action_space': self.action_space,
                'agents': 1, 'value_size': 1, 'autoreset_mode': 'same_step'}
        if self.has_disc_obs:
            info['disc_obs_space'] = self.disc_obs_space
        return info
