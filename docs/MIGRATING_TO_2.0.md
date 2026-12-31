# Moving from 1.6.5 to 2.0.0

These work without a change: your own networks (on several GPUs see [below](#code-that-builds-on-rl_games)),
vec env classes (`IVecEnv`), most observers, and nearly all [checkpoints](#checkpoints) of 1.6.5. These
usually need one: environments written for the old `gym` package, some environment names, and a few settings
whose default or meaning is new.

This page has what most users need. Every change is in the [release notes](../README.md#release-notes).

## Install

2.0.0 needs Python 3.11 or newer and runs on Gymnasium only.

```bash
pip install "rl-games>=2.0.0"
```

- pip replaces a torch that is too old with the newest one, which can bring another CUDA version. To choose
  the CUDA version yourself, install a torch that is new enough first.
- The development version had the number 2.0.0 too. If you installed it from git, pip keeps it: run
  `pip uninstall -y rl-games` before the command above.
- OpenCV and wandb are not installed with the package. The `atari` extra brings OpenCV, the `wandb` extra
  brings Weights and Biases for `--track`.
- pygame is not installed any more. CartPole and the other classic-control environments need it to open a
  window: `pip install "gymnasium[classic-control]"`.
- Isaac Gym needs Python 3.8. Stay on `rl-games==1.6.5` for it.

## Environment names

| `env_name` in 1.6.5 | In 2.0.0 |
|---|---|
| `openai_gym` | Still works. Its new name is `ray`, and it has lost the options `frames`, `limit_steps` and `procgen`. Without Ray: `env_name: gymnasium` with `env_config: {env_name: Hopper-v5}`. |
| `openai_gym` with a MuJoCo id that ends with `-v2` or `-v3` | The `-v4` or `-v5` id. Gymnasium 1.x no longer has the older ones. |
| `Pendulum-v0`, `CarRacing-v0` | `Pendulum-v1`, `CarRacing-v3` |
| `LunarLander-v2`, `LunarLanderContinuous-v2` | `LunarLander-v3`, `LunarLanderContinuous-v3` |
| `BipedalWalker-v3` with `steps_limit` | The same name with `max_episode_steps`. |
| `PongNoFrameskip-v4`, `BreakoutNoFrameskip-v4`, `MsPacmanNoFrameskip-v4` | The same names, but another environment, so scores cannot be compared with 1.6.5: the frames have the shape (4, 84, 84) instead of (84, 84, 4), a lost life starts a new game, and the policy has to press FIRE itself, which Breakout needs. In your own config remove `has_lives` and set `cnn.permute_input: False`. To keep the environment of 1.6.5, use `atari_gym` with `env_config: {name: PongNoFrameskip-v4}` and leave `permute_input` as it was. |
| `Pong-v5`, `Breakout-v5`, `MsPacman-v5` | `atari_gym` with `env_config: {name: ALE/Pong-v5}` |
| `dm_control` | [EnvPool](DEEPMIND_CONTROL.md) |
| `brax`, `cule`, `diambra`, `slime_gym`, `openai_robot_gym`, `ReacherPyBulletEnv-v0`, `QuadruppedWalk-v1` and the names that start with `Roboschool`, `SuperMarioBros` or `Flex` | Removed. You can [register the environment yourself](HOW_TO_RL_GAMES.md#an-environment-of-your-own). |

An environment of your own has to follow the Gymnasium API: `reset` returns two values, `step` returns
five. [GYMNASIUM_COMPATIBILITY.md](GYMNASIUM_COMPATIBILITY.md) has the details.

## Settings

| Setting | In 1.6.5 | In 2.0.0 | To get the old behaviour |
|---|---|---|---|
| `lr_schedule: adaptive` | The learning rate can rise to 1e-2. | It can rise to 1e-3. | `max_lr: 1.0e-2` |
| `torch_compile` | On by default. | Off by default. | `torch_compile: True` |
| `mixed_precision: True` | The updates of the policy compute in bf16. | Rollouts and updates compute in fp16 with loss scaling, also in the central value network. | `mixed_precision: bf16`, and with a central value network also `mixed_precision: False` in `central_value_config`. This restores the updates only: the rollouts, which 1.6.5 computed without autocast, then use bf16 as well. |
| `normalization: layer_norm` or `batch_norm` in the network | Used for the `convs` of a `cnn` and for a `d2rl` MLP. Any other MLP ignored it. | Adds the layers to every MLP. | Without `convs` and `d2rl`: remove the key. With `d2rl`: keep it. With `convs` but no `d2rl`: no setting gives the old network. |
| `normalize_input: True` (PPO) | The first few samples decide the scale. | Starts as if it had seen one epoch of samples with mean 0 and variance 1. | `normalize_input_init_count: 1` |
| `multi_gpu: True` | Every GPU has its own running mean and std. | They are the same on all GPUs, and DistributedDataParallel averages the gradients. | `multi_gpu_sync_stats: False` and `multi_gpu_grad_sync: 'flat_allreduce'` |
| `--play` | Starts one environment (EnvPool: 16). | Starts `num_actors` of them for plain Gymnasium names, EnvPool and PufferLib. | `--num_actors 1` |
| `lr_schedule: linear` with `max_frames` and no `max_epochs` | The learning rate stays at its start value. | It falls over `max_frames`. | `lr_schedule: None` |
| SAC with action bounds other than -1 to 1 | The entropy is measured for actions scaled to -1 to 1. | It is measured in the environment's units: with bounds below 1 the policy is noisier, with bounds above 1 less noisy. | For the old amount of noise with bounds of ±s: `target_entropy_coef` = 1 - ln(s), written as a number (s = 0.4: 1.92). If you set this key yourself, subtract ln(s) from your value. |

There is no switch back for three corrections: the KL that drives the adaptive learning rate is exact,
value predictions are normalized like the returns, and SAC updates its observation normalizer once per
environment frame. SAC curves differ from 1.6.5.

## Checkpoints

PPO and SAC checkpoints of 1.6.5 load, and the networks give the same outputs.

- If your network config has `normalization` without `d2rl`, remove that key first. A network that also has a
  `cnn` with `convs` does not load in 2.0.0: 1.6.5 had the layers only behind the convolutions. Play it with
  1.6.5.
- The config files in this repository changed. Play an old checkpoint with your old config file.
  MuJoCo now uses the `-v5` environments, whose observations can have another size. For a checkpoint
  of `PongNoFrameskip-v4` set `env_name: atari_gym` and `env_config: {name: PongNoFrameskip-v4}`.
- When a training continues, the adaptive learning rate starts from the config's `learning_rate` and
  SAC's temperature from `init_alpha`, because 1.6.5 did not store them. `weight_decay` comes from the
  config; 1.6.5 kept the checkpoint's.
- SAC first collects new samples with the restored policy, because the checkpoint has no replay buffer.
  `resume_refill_frames: 0` turns this off.

## Code that builds on rl_games

- **Agents with their own `train` or `calc_gradients`, on several GPUs:** call `self.setup_multi_gpu()`
  before training and `self.train_model()` for the training forward, or set
  `multi_gpu_grad_sync: 'flat_allreduce'`.
- **Your own networks, on several GPUs:** if a part of the network gets no gradient, for example an actor
  head in a central value network, training stops with `Expected to have finished reduction in the prior
  iteration`. Set `ddp_find_unused_parameters: True`. If the network also has an auxiliary loss
  (`get_aux_loss`), set `multi_gpu_grad_sync: 'flat_allreduce'` instead.
- **Observers with Ray environments:** `process_infos` gets one dict instead of a list of dicts. It holds the
  arrays `time_outs` and, if the environments report them, `scores` and `battle_won`. Read every other key
  from the single dicts in `infos['worker_infos']`. `CartPole-v1`, `BipedalWalker-v3` and the other plain
  Gymnasium names do not run in Ray any more: they give Gymnasium's dict, with one array per key and no
  `worker_infos`.
- **Models:** a `Network.__init__` that lists its arguments needs one more, `obs_init_count=1`, or
  `**kwargs`.
- **SAC replay:** `VectorizedReplayBuffer.sample` returns a sixth value, `truncated`.
- **Masked batches:** with `rnn_masks`, the losses and the KL are averaged over the valid rows. Before,
  the sum was divided by the number of all rows.
- **Removed:** `rl_games.common.gym_compat`, `OldGymWrapper`, `ModelA2CContinuous`,
  `A2CBase.discount_values_masks`, `CentralValueTrain.train_on_batch` and the `mask` argument of
  `RunningMeanStd.forward`.

## Isaac Lab

The `rl-games` extra of Isaac Lab 3.x installs a copy of rl_games from December 2024, version 1.6.1. To train
with 2.0.0, install it over that copy and start every command with `uv run --no-sync`:

```bash
uv sync --inexact --extra rl-games   # once: brings the `gym` package that Isaac Lab's wrapper imports
uv pip install "rl-games>=2.0.0"
uv run --no-sync isaaclab train --rl_library rl_games --task Isaac-Cartpole
```

- Without `--no-sync`, `uv run --extra rl-games` brings the copy back. uv prints only `Uninstalled 1 package` and
  `Installed 1 package`, without the name.
- Keep the `gym` package installed. Isaac Lab's wrapper imports it.
- With its default settings 2.0.0 learned Isaac Lab's Ant less well than the old copy.
  `agent.params.config.normalize_input_init_count=1` at the end of the command closed the gap. Mean reward of
  8 trainings each on `Isaac-Ant-Direct`, played without exploration noise: old copy 66.9, 2.0.0 62.0, 2.0.0
  with this setting 66.9.
- Nearly all of Isaac Lab's configs use the adaptive learning rate without a limit of their own.
  `agent.params.config.max_lr=1.0e-2` at the end of the command gives them the old one.

Isaac Lab 2.x needs an older torch than rl_games 2.0.0. Keep the version it installs.
