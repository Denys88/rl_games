import gymnasium as gym
import numpy as np
try:
    from pettingzoo.sisl import multiwalker_v10 as multiwalker
except ImportError:
    from pettingzoo.sisl import multiwalker_v9 as multiwalker


class MultiWalker(gym.Env):
    def __init__(self, name="multiwalker", **kwargs):
        gym.Env.__init__(self)
        self.name = name
        self.render_mode = kwargs.pop('render_mode', None)
        self.env = multiwalker.parallel_env(render_mode=self.render_mode)
        self.use_central_value = kwargs.pop('central_value', False)
        self.use_prev_actions = kwargs.pop('use_prev_actions', False)
        self.apply_agent_ids = kwargs.pop('apply_agent_ids', False)
        self.action_space = self.env.action_space('walker_0')
        self.steps_count = 0
        obs_len = self.env.observation_space('walker_0').shape[0]

        add_obs = 0
        if self.apply_agent_ids:
            add_obs = 3
        if self.use_prev_actions:
            obs_len += self.action_space.shape[0]
        self.observation_space = gym.spaces.Box(-1, 1, shape=(obs_len + add_obs,))
        if self.use_central_value:
            self.state_space = gym.spaces.Box(-1, 1, shape=(obs_len * 3,))

    def step(self, action):
        self.steps_count += 1
        actions = {'walker_0': action[0], 'walker_1': action[1], 'walker_2': action[2]}
        obs, reward, terminated, truncated, info = self.env.step(actions)
        if self.use_prev_actions:
            obs = {
                k: np.concatenate([v, actions[k]]) for k, v in obs.items()
            }
        obses = np.stack([obs['walker_0'], obs['walker_1'], obs['walker_2']])
        rewards = np.stack([reward['walker_0'], reward['walker_1'], reward['walker_2']])
        terms = np.stack([terminated['walker_0'], terminated['walker_1'], terminated['walker_2']])
        truncs = np.stack([truncated['walker_0'], truncated['walker_1'], truncated['walker_2']])
        if self.apply_agent_ids:
            num_agents = 3
            all_ids = np.eye(num_agents, dtype=np.float32)
            obses = np.concatenate([obses, all_ids], axis=-1)
        if self.use_central_value:
            states = np.concatenate([obs['walker_0'], obs['walker_1'], obs['walker_2']])
            obses = {
                'obs': obses,
                'state': states
            }
        out_info = {}
        out_info['time_outs'] = truncs
        return obses, rewards, terms, truncs, out_info

    def reset(self, **kwargs):
        obs, info = self.env.reset()
        self.steps_count = 0
        if self.use_prev_actions:
            zero_actions = np.zeros(self.action_space.shape[0])
            obs = {
                k: np.concatenate([v, zero_actions]) for k, v in obs.items()
            }
        obses = np.stack([obs['walker_0'], obs['walker_1'], obs['walker_2']])
        if self.apply_agent_ids:
            num_agents = 3
            all_ids = np.eye(num_agents, dtype=np.float32)
            obses = np.concatenate([obses, all_ids], axis=-1)
        if self.use_central_value:
            states = np.concatenate([obs['walker_0'], obs['walker_1'], obs['walker_2']])
            obses = {
                'obs': obses,
                'state': states
            }
        return obses, {}

    def render(self):
        return self.env.render()

    def get_number_of_agents(self):
        return 3

    def has_action_mask(self):
        return False
