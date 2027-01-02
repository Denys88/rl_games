# Gymnasium compatibility

rl_games 2.0.0 runs on [Gymnasium](https://gymnasium.farama.org/) only (`gymnasium>=1.0.0`, Python
3.11 to 3.14). The `gym` package is no longer supported, and the pieces that bridged the two are
removed: the `gym_compat` module, `OldGymWrapper`, and the cule and diambra integrations.

This page lists what changed for environments since 1.6.5. Everything else that changed is in the
[release notes](../README.md#release-notes).

## What an environment has to provide

**A single environment**, registered with an `env_creator` and run through `RayVecEnv`
(`vecenv_type: RAY`) or `GymnasiumVecEnv` (`vecenv_type: GYMNASIUM`), follows the Gymnasium API:

- `reset()` returns `(obs, info)`;
- `step(action)` returns `(obs, reward, terminated, truncated, info)`.

An environment with the old four-value `step` or the one-value `reset` does not run: the worker
unpacks five values and two. rl_games writes `info['time_outs']` from `truncated`; an env that
already sets `time_outs` in its info keeps its own value, except that a step reported as terminated
never counts as a time-out. Report a time limit as `terminated=False, truncated=True`.

The wrappers in `rl_games.common.wrappers` follow the same API since 2.0.0. In 1.6.5 their `reset`
returned the observation only and their `step` four values.

**A vectorized environment**, a class with the `IVecEnv` interface
(`rl_games/common/ivecenv.py`) registered with `rl_games.common.vecenv.register`, keeps rl_games'
own contract. It did not change:

- `reset()` returns the batched observations;
- `step(actions)` returns `(obs, rewards, dones, infos)`, where `dones` is terminated or truncated;
- `infos['time_outs']` marks the envs whose episode ended at the time limit and not by
  termination. `value_bootstrap` reads it;
- `get_env_info()` returns `action_space`, `observation_space`, `agents`, `value_size`, the
  optional `state_space` and `use_global_observations`, and `autoreset_mode` (below).

Shipped vec env types: `RAY`, `GYMNASIUM`, `ENVPOOL`, `PUFFERLIB`, `MANISKILL` and `MJLAB`.

## Registering an environment

```python
from rl_games.common import env_configurations

# a Gymnasium id, built with gymnasium.make and run as a Gymnasium vector env
# (CartPole-v1, Acrobot-v1 and others are registered this way already)
env_configurations.register('InvertedPendulum-v5', {'vecenv_type': 'GYMNASIUM'})

# your own constructor; it returns an env with the Gymnasium API
env_configurations.register('MyEnv-v0', {
    'vecenv_type': 'RAY',
    'env_creator': lambda **kwargs: MyEnv(**kwargs),
})
```

The YAML config names the entry as `env_name`. [HOW_TO_RL_GAMES.md](HOW_TO_RL_GAMES.md) shows how
to add a vec env class of your own.

## Autoreset

A vec env resets a finished env in one of two ways, and reports which in
`get_env_info()['autoreset_mode']`:

- `same_step` (the default when the key is absent): the env resets within the step that ends the
  episode, so the done row already carries the first observation of the next episode. Isaac Lab,
  MJLab and `RayVecEnv` work this way.
- `next_step`: the step that ends an episode returns the true final observation. The step after it
  ignores the action and returns the reset observation. Gymnasium 1.x vector envs and EnvPool work
  this way.

`GymnasiumVecEnv` reports `next_step` for the ids it builds with `gymnasium.make`. For an
`env_creator` it steps and resets the envs itself, reports `same_step`, and passes the true final
observation of a finished episode in `infos['final_observation']`.

With `next_step`, the reset-only step is left out of PPO batches, the SAC replay and the player's
statistics. PPO and SAC raise at start for a `next_step` env with more than one agent per env.

## Moving an environment from rl_games 1.6.5

- Import `gymnasium` in place of `gym`, and take the spaces from `gymnasium.spaces`.
- Return `(obs, info)` from `reset` and the five values from `step`. Report a time limit as
  `truncated=True`, not as `done=True`.
- A vec env class of your own needs no change, as long as it reports time limits in
  `infos['time_outs']`.
- For Atari, the shipped configs use EnvPool (`ppo_pong_envpool.yaml`, see
  [ENVPOOL.md](ENVPOOL.md)).
- Isaac Gym (IsaacGymEnvs) needs Python 3.8 or older and stays on rl_games 1.6.5 or older; see
  [ISAAC_GYM.md](ISAAC_GYM.md).
