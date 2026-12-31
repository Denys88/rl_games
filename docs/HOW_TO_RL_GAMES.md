# Your own environment, network and scripts

Five short examples. Each is complete: put the files next to `runner.py` and run them. All of them run
in seconds and need no GPU.

1. [An environment of your own](#an-environment-of-your-own)
2. [A network of your own](#a-network-of-your-own)
3. [rl_games from Python, without runner.py](#rl_games-from-python-without-runnerpy)
4. [A simulator that steps all environments at once](#a-simulator-that-steps-all-environments-at-once)
5. [Your own metrics, and your own algorithm](#your-own-metrics-and-your-own-algorithm)

How it fits together: a YAML file names the algorithm, the model, the network and the environment.
`rl_games.torch_runner.Runner` reads it, builds the agent (training) or the player (playing) and runs
it. Every name in the file is looked up in a register, so your own classes only need a name. The key
`import_modules` lists Python modules that are imported before anything is built; that is where your
code registers its names. The modules must lie next to `runner.py` or on `PYTHONPATH`.

## An environment of your own

Any class with the [Gymnasium](https://gymnasium.farama.org/) API works. `my_env.py`:

```python
import gymnasium as gym
import numpy as np
from rl_games.common import env_configurations

class ReachEnv(gym.Env):
    """A point has to reach a goal. Observation: the vector to the goal. Action: a velocity."""

    observation_space = gym.spaces.Box(-np.inf, np.inf, (2,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    def __init__(self, max_steps=50):
        self.max_steps = max_steps

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.to_goal = self.np_random.uniform(-1.0, 1.0, 2).astype(np.float32)
        self.steps = 0
        return self.to_goal.copy(), {}

    def step(self, action):
        self.to_goal = self.to_goal - 0.1 * np.asarray(action, dtype=np.float32)
        self.steps += 1
        distance = float(np.linalg.norm(self.to_goal))
        terminated = distance < 0.05              # reached: a real end of the task
        truncated = self.steps >= self.max_steps  # time limit
        return self.to_goal.copy(), -distance + 10.0 * terminated, terminated, truncated, {}

# 'reach' becomes a value of env_name. env_config of the YAML arrives as keyword arguments.
env_configurations.register('reach', {
    'vecenv_type': 'GYMNASIUM',
    'env_creator': lambda **kwargs: ReachEnv(**kwargs),
})
```

`reach.yaml`:

```yaml
params:
  seed: 7

  algo:
    name: a2c_continuous          # PPO for continuous actions; a2c_discrete, sac
  model:
    name: continuous_a2c_logstd   # Gaussian policy; discrete_a2c for a2c_discrete
  network:
    name: actor_critic
    separate: False
    space:
      continuous:
        mu_activation: None
        sigma_activation: None
        mu_init: {name: default}
        sigma_init: {name: const_initializer, val: 0}
        fixed_sigma: True
    mlp:
      units: [64, 64]
      activation: elu
      initializer: {name: default}

  config:
    name: reach
    env_name: reach
    import_modules: [my_env]      # imported before the env is created
    env_config: {max_steps: 50}
    device: cpu                   # cuda:0 is the default
    num_actors: 16
    horizon_length: 64
    minibatch_size: 256
    mini_epochs: 4
    max_epochs: 60
    save_best_after: 20
    reward_shaper: {scale_value: 0.1}
    normalize_input: True
    normalize_value: True
    normalize_advantage: True
    value_bootstrap: True         # a time limit is not a failure
    gamma: 0.99
    tau: 0.95
    learning_rate: 3e-4
    lr_schedule: adaptive
    kl_threshold: 0.01
    max_lr: 1e-2
    entropy_coef: 0.0
    e_clip: 0.2
    clip_value: True
    critic_coef: 2
    truncate_grads: True
    grad_norm: 1.0

    player:
      games_num: 20
```

Train it, then play the best policy:

```bash
python runner.py --train --file reach.yaml
python runner.py --play --file reach.yaml --checkpoint runs/reach_<DD-HH-MM-SS>/nn/reach.pth
```

The mean reward of a trained policy is above 7. `'vecenv_type': 'GYMNASIUM'` steps the environments one
after another inside the training's process. For a slow environment take `'RAY'`: after `pip install ray`
it runs every environment in a process of its own.

What an environment has to return, and what changed since 1.6.5:
[GYMNASIUM_COMPATIBILITY.md](GYMNASIUM_COMPATIBILITY.md).

## A network of your own

`my_network.py`:

```python
import torch
from torch import nn
from rl_games.algos_torch import model_builder
from rl_games.algos_torch.network_builder import NetworkBuilder

class TwoTowers(NetworkBuilder.BaseNetwork):
    """Separate policy and value towers with layer normalization."""

    def __init__(self, params, actions_num, input_shape, value_size=1, **kwargs):
        super().__init__()
        units = params['units']                     # the network block of the YAML
        inputs = input_shape[0]                     # a dict of shapes for a Dict observation space
        self.policy = nn.Sequential(nn.Linear(inputs, units), nn.LayerNorm(units), nn.ELU(), nn.Linear(units, actions_num))
        self.critic = nn.Sequential(nn.Linear(inputs, units), nn.LayerNorm(units), nn.ELU(), nn.Linear(units, value_size))
        self.log_std = nn.Parameter(torch.zeros(actions_num))

    def forward(self, obs_dict):
        obs = obs_dict['obs']                       # already normalized with normalize_input: True
        mu = self.policy(obs)
        # continuous_a2c_logstd: mean, log std, value, recurrent states (None here)
        # discrete_a2c: logits, value, recurrent states
        return mu, self.log_std.expand_as(mu), self.critic(obs), None

class TwoTowersBuilder(NetworkBuilder):
    def load(self, params):
        self.params = params

    def build(self, name, **kwargs):
        return TwoTowers(self.params, **kwargs)

model_builder.register_network('two_towers', TwoTowersBuilder)
```

In `reach.yaml`, replace the whole `network` block and extend `import_modules`:

```yaml
  network:
    name: two_towers
    units: 64

  config:
    import_modules: [my_env, my_network]
```

A network for a dictionary of observations: [test_network.py](../rl_games/envs/test_network.py). How
builder, network and model work together: [Models and Networks](ISAAC_GYM.md#models-and-networks).

## rl_games from Python, without runner.py

This needs only `pip install rl-games`:

```python
import glob
import os
import yaml
import torch
from rl_games.torch_runner import Runner

with open('reach.yaml') as f:
    config = yaml.safe_load(f)
config['params']['config']['max_epochs'] = 30       # any value can be set here

# train; checkpoints go to runs/<name>_<day-hour-minute-second>/nn
runner = Runner()
runner.load(config)
runner.run({'train': True})
checkpoint = max(glob.glob('runs/reach_*/nn/reach.pth'), key=os.path.getmtime)   # the best policy of the newest run

# play whole games and print the mean reward
runner = Runner()
runner.load(config)
runner.run({'train': False, 'play': True, 'checkpoint': checkpoint})

# or call the policy yourself
player = runner.create_player()
player.restore(checkpoint)
player.reset()                                      # clears the memory of a recurrent policy
obs = torch.tensor([0.5, -0.3], device=player.device)
print('action', player.get_action(obs, is_deterministic=True))
```

## A simulator that steps all environments at once

A GPU simulator returns tensors with one row per environment. Give rl_games a class with the
`IVecEnv` interface; nothing leaves the GPU. `my_batch_env.py`:

```python
import gymnasium as gym
import numpy as np
import torch
from rl_games.common import vecenv
from rl_games.common.ivecenv import IVecEnv

class ReachBatch(IVecEnv):
    """The task of my_env.py for all environments at once, in tensors."""

    def __init__(self, num_actors, device='cuda:0', max_steps=50):
        self.num_actors, self.device, self.max_steps = num_actors, device, max_steps
        self.to_goal = torch.zeros(num_actors, 2, device=device)
        self.steps = torch.zeros(num_actors, device=device)

    def get_env_info(self):
        return {'observation_space': gym.spaces.Box(-np.inf, np.inf, (2,), np.float32),
                'action_space': gym.spaces.Box(-1.0, 1.0, (2,), np.float32)}

    def _start(self, which):
        self.to_goal = torch.where(which[:, None], 2 * torch.rand_like(self.to_goal) - 1, self.to_goal)
        self.steps = torch.where(which, 0, self.steps)

    def reset(self):
        self._start(torch.ones(self.num_actors, dtype=torch.bool, device=self.device))
        return self.to_goal

    def step(self, actions):
        self.to_goal = self.to_goal - 0.1 * actions
        self.steps = self.steps + 1
        distance = self.to_goal.norm(dim=1)
        terminated = distance < 0.05
        time_outs = (self.steps >= self.max_steps) & ~terminated
        done = terminated | time_outs
        self._start(done)                  # a finished env starts again within the same step
        return self.to_goal, -distance + 10.0 * terminated, done, {'time_outs': time_outs}

vecenv.register('REACH_BATCH', lambda config_name, num_actors, seed=None, **kwargs: ReachBatch(num_actors, **kwargs))
```

In `reach.yaml`, change these keys of `config` (keep `my_network` in `import_modules` if the file still uses the
network `two_towers`):

```yaml
    env_name: reach_batch         # any name that is not used yet
    vecenv_type: REACH_BATCH
    import_modules: [my_batch_env]
    env_config: {device: cpu}     # cuda:0, the same as device
```

[The MJLab adapter](../rl_games/envs/mjlab_vecenv.py) is a full example. Isaac Lab has such a wrapper in
[its own repository](https://github.com/isaac-sim/IsaacLab).

## Your own metrics, and your own algorithm

An observer is called during training and can write to TensorBoard. A new algorithm is a subclass of an
agent under a name of its own. `my_training.py`:

```python
import sys
import yaml
from rl_games.algos_torch.a2c_continuous import A2CAgent
from rl_games.algos_torch.players import PpoPlayerContinuous
from rl_games.common.algo_observer import AlgoObserver
from rl_games.torch_runner import Runner

class CountTimeOuts(AlgoObserver):
    """Writes how many games of an epoch ended at the time limit."""

    def after_init(self, algo):
        self.algo, self.count = algo, 0

    def process_infos(self, infos, done_indices):         # after every step of the environments
        self.count += int(infos['time_outs'].sum())

    def after_print_stats(self, frame, epoch_num, total_time):   # after every epoch
        self.algo.writer.add_scalar('episode/time_outs', self.count, frame)
        self.count = 0

class MyPPO(A2CAgent):
    def train_epoch(self):
        # your change goes here
        return super().train_epoch()

runner = Runner(CountTimeOuts())
runner.algo_factory.register_builder('my_ppo', lambda **kwargs: MyPPO(**kwargs))
runner.player_factory.register_builder('my_ppo', lambda **kwargs: PpoPlayerContinuous(**kwargs))

with open(sys.argv[1]) as f:
    config = yaml.safe_load(f)
config['params']['algo']['name'] = 'my_ppo'
runner.load(config)
runner.run({'train': True})
```

```bash
python my_training.py reach.yaml
```

What your own environments put into the `info` dict of `step` is in `infos['worker_infos']`, one dict per
environment. All hooks of an observer: [algo_observer.py](../rl_games/common/algo_observer.py).

The first version of this page was written by Anish Diwan.
