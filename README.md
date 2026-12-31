<h1 align="center">rl_games</h1>

<p align="center"><b>High-performance reinforcement learning for GPU-vectorized simulation.</b><br>
PPO and SAC in PyTorch, thousands of environments per GPU, multi-GPU training, asymmetric actor-critic, ONNX export.<br>
Trains directly on <a href="https://github.com/isaac-sim/IsaacLab">Isaac Lab</a>, vsim, <a href="docs/MJLAB.md">MJLab</a>, <a href="docs/ENVPOOL.md">EnvPool</a> and <a href="docs/MYOSUITE.md">MyoSuite</a>.</p>

<p align="center">
<a href="https://pypi.org/project/rl-games/"><img src="https://img.shields.io/pypi/v/rl-games?label=PyPI" alt="PyPI"></a>
<a href="https://github.com/Denys88/rl_games/actions/workflows/python-package.yml"><img src="https://github.com/Denys88/rl_games/actions/workflows/python-package.yml/badge.svg" alt="CI"></a>
<img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue" alt="Python 3.11 | 3.12 | 3.13 | 3.14">
<a href="LICENSE"><img src="https://img.shields.io/github/license/Denys88/rl_games" alt="License"></a>
<a href="https://discord.gg/hnYRq7DsQh"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
</p>

> **2.0.0:** gymnasium only, Python >= 3.11, EnvPool restored (1.2.6 or newer on Python 3.12+, 1.2.5 on 3.11). Coming from 1.6.5: [docs/MIGRATING_TO_2.0.md](docs/MIGRATING_TO_2.0.md). Everything that changed: [release notes](#release-notes).

## Trained with rl_games

<table width="100%">
<tr>
<td width="50%" align="center"><img src="https://user-images.githubusercontent.com/463063/216529475-3adeddea-94c3-4ac0-99db-00e7df4ba54b.gif" width="100%" alt="DeXtreme: Allegro hand cube reorientation on the real robot"></td>
<td width="50%" align="center"><img src="https://github.com/Denys88/rl_games/assets/463063/3c073a0a-69e7-4696-b86f-64c4c1a7e288" width="100%" alt="DexPBT: Allegro hand on a Kuka arm reorienting objects"></td>
</tr>
<tr>
<td><b><a href="https://dextreme.org/">DeXtreme</a></b>: Transfer of Agile In-Hand Manipulation from Simulation to Reality (<a href="https://arxiv.org/abs/2210.13702">arXiv</a>). Trained in Isaac Gym with rl_games, deployed on the real Allegro hand.</td>
<td><b><a href="https://sites.google.com/view/dexpbt">DexPBT</a></b>: Scaling up Dexterous Manipulation for Hand-Arm Systems with Population Based Training (<a href="https://arxiv.org/abs/2305.12127">arXiv</a>). rl_games' population-based training on an Allegro-Kuka system.</td>
</tr>
<tr>
<td width="50%" align="center"><img src="https://user-images.githubusercontent.com/463063/125262637-328e2100-e2b7-11eb-99af-ea546a53f66a.gif" width="100%" alt="Shadow Hand cube reorientation in Isaac Gym"></td>
<td width="50%" align="center"><img src="https://user-images.githubusercontent.com/463063/125266095-4edf8d00-e2ba-11eb-9c1a-4dc1524adf71.gif" width="100%" alt="Humanoid running in Isaac Gym"></td>
</tr>
<tr>
<td><b><a href="https://arxiv.org/abs/2108.10470">Isaac Gym</a></b>: High Performance GPU-Based Physics Simulation For Robot Learning. Shadow Hand cube reorientation, the OpenAI benchmark, trained in hours on a single GPU.</td>
<td><b>Isaac Gym</b> Humanoid. The whole benchmark suite trains with rl_games; configs and results for rl_games <= 1.6.5 in <a href="docs/ISAAC_GYM.md">docs/ISAAC_GYM.md</a>.</td>
</tr>
</table>

Also trained with rl_games: [TriFinger sim-to-real](https://s2r2-ig.github.io/), [DextrAH-RGB](https://dextrah-rgb.github.io/), [Play2Perfect](https://play2perfect.github.io/), [AMP](https://github.com/NVIDIA-Omniverse/IsaacGymEnvs), [OSCAR](https://cremebrule.github.io/oscar-web/). Full list under [papers and projects](#papers-and-projects-using-rl_games).

## Why rl_games

- **Beats the task's own trainer on WujiHand, a robot hand that turns a cube to given orientations.** Same machine, same number of frames. Played without exploration noise, our policies reach 20.6–21.6 orientations per episode of 50 s (three seeds). Those of the rsl-rl trainer that comes with the task reach 18.1, or 18.4 with our network size (one run each). In training, ours pass its final score (16.9, with exploration noise) after 1.3–1.4 h; it needs 2.1 h.
- **Built for GPU simulators.** One process drives thousands of environments. Asymmetric actor-critic with a separate central-value critic, RNN policies, Triton GAE, `torch.compile`, DistributedDataParallel multi-GPU, population-based training, self-play, ONNX export, a live viewer with keyboard command control.
- **Proven in sim-to-real.** DeXtreme, DexPBT, TriFinger, DextrAH-RGB and Play2Perfect trained their policies with rl_games.
- **SAC too.** After 1M frames its scores on HalfCheetah, Ant and Humanoid (three seeds each) are level with those of [an open-source SAC that uses one environment](docs/SAC_BENCHMARKS.md). One Humanoid run kept improving to 5M frames.

## Results

### MicroDuck: Pollen's biped, their task, same machine

*The task plugin runs on mjlab 1.6 from our fork, [ViktorM/microduck_rl](https://github.com/ViktorM/microduck_rl) (branch `rl-games`, the default), which also carries the ONNX exporter and the deployment guide; install steps in [docs/MJLAB.md](docs/MJLAB.md).*

<table width="100%">
<tr>
<td width="50%" align="center"><img src="docs/pictures/mjlab/microduck_forward.gif" width="100%" alt="MicroDuck walking forward under a 0.4 m/s command with commanded and measured velocity shown"></td>
<td width="50%" align="center"><img src="docs/pictures/mjlab/microduck_backward.gif" width="100%" alt="MicroDuck walking backward under a 0.4 m/s command"></td>
</tr>
<tr>
<td><b>Forward, 0.4 m/s command</b>: measured 0.26 m/s (mean of 64 robots); Pollen's released policy walks at 0.19 m/s in the same simulator. The overlay shows the commanded and the measured body-frame velocity. Played without exploration noise, the shipped config's return is level with that of Pollen's rsl-rl recipe trained on the same machine: 153 (three seeds) and 155 (one run).</td>
<td><b>Backward, 0.4 m/s command</b>: measured 0.23 m/s, same policy.</td>
</tr>
<tr>
<td width="50%" align="center"><img src="docs/pictures/mjlab/microduck_turn.gif" width="100%" alt="MicroDuck turning in place at 1.0 rad/s"></td>
<td width="50%" align="center"><img src="docs/pictures/mjlab/microduck_speed.gif" width="100%" alt="MicroDuck speed-lane policy walking at about 0.4 m/s under a 0.8 m/s command"></td>
</tr>
<tr>
<td><b>Turn in place at 1.0 rad/s</b>: measured 1.0 rad/s.</td>
<td><b>Trained for speed.</b> A second config walks at <b>0.39 m/s</b> under a 0.8 m/s command, without falls. Its forward command gets faster whenever the robot follows the current one well. It also has a weaker penalty on quick action changes, a reward for longer steps and a loss for left-right symmetry. Pollen's released policy, trained for commands up to 0.4 m/s, reaches 0.33 m/s. Recipe ("speed lane") in <a href="docs/MJLAB.md#microduck-flat-velocity">docs/MJLAB.md</a>.</td>
</tr>
</table>

### Unitree Go1 and WujiHand on MJLab

<table width="100%">
<tr>
<td width="50%" align="center"><img src="docs/pictures/mjlab/go1_velocity.gif" width="100%" alt="Unitree Go1 tracking velocity commands: 1.0 m/s, a 0.7 rad/s turn, 1.5 m/s"></td>
<td width="50%"><img src="docs/pictures/mjlab/go1_rough_training.png" width="100%" alt="Go1 rough terrain: central value network reaches about 60 reward vs about 45 without it"></td>
</tr>
<tr>
<td><b>Go1 flat velocity</b>: 1.0 m/s, a 0.7 rad/s turn, then 1.5 m/s (1.1 m/s achieved). The policy was trained with 8192 environments on each of two GPUs.</td>
<td><b>Go1 rough terrain.</b> With 1024 environments the asymmetric central-value critic on the privileged observation group lifts the training reward from about 45 to about 60 (one run each; these two configs are not shipped). Lift-Cube-Yam manipulation uses the same kind of critic. Configs and the live viewer: <a href="docs/MJLAB.md">docs/MJLAB.md</a>.</td>
</tr>
<tr>
<td width="50%" align="center"><img src="docs/pictures/mjlab/wujihand_reorient.gif" width="100%" alt="WujiHand in-hand cube reorientation"></td>
<td width="50%"><img src="docs/pictures/mjlab/wuji_reorient_comparison.png" width="100%" alt="WujiHand reorientation: rl_games 19.1–20.1 (three seeds) vs rsl-rl fork 16.9 (one run) goal reaches per episode"></td>
</tr>
<tr>
<td><b>WujiHand in-hand reorientation</b> (<a href="https://github.com/wuji-technology/wuji-mjlab">wuji-mjlab</a>, June 2026 version), unmodified task. Exported to ONNX, the policies solve 100 of 100 trials in wuji-mjlab's own success-rate test in MuJoCo.</td>
<td>Goal reaches per episode during training, at the same budget: 19.1–20.1 (three seeds) vs 16.9 for the reference (one run); 21.1 on two GPUs with twice the frames. Ours pass the reference's final 16.9 after 1.3–1.4 h; the reference needs 2.1 h. Played without exploration noise: 20.6–21.6 vs 18.1. Recipe and stability notes in <a href="docs/MJLAB.md">docs/MJLAB.md</a>.</td>
</tr>
</table>

### Unitree G1 humanoid on MJLab

<table width="100%">
<tr>
<td width="50%" align="center"><img src="docs/pictures/mjlab/g1_velocity.gif" width="100%" alt="Unitree G1 humanoid walking toward the camera at 1.0 m/s"></td>
<td width="50%"><img src="docs/pictures/mjlab/g1_flat_training_8k.png" width="100%" alt="G1 flat velocity training reward over 10k iterations at 8192 envs on each of two GPUs"></td>
</tr>
<tr>
<td><b>G1 flat velocity</b>: 1.0 m/s (1.05 achieved), then 0.8 m/s (0.91), no falls in 9 s. A 0.5 rad/s turn command in between is not followed (0.09). 8192 environments on each of two GPUs.</td>
<td>Training reward of that run; the clip is the iteration-4959 checkpoint. Reward is a poor proxy for walking here: the shipped config (4096 environments) reaches about 70, and its policy does not walk forward on command. We claim no result against the reference.</td>
</tr>
</table>

### SAC: MuJoCo via EnvPool

<table width="100%">
<tr>
<td width="30%" align="center"><img src="docs/pictures/sac/humanoid_v5_5M.gif" width="240" alt="Humanoid-v5 running, trained with rl_games SAC"></td>
<td width="70%"><img src="docs/pictures/sac/humanoid_v5_5M.png" width="100%" alt="Humanoid-v5 SAC training curve to 5M frames reaching 7,066 against the 1M reference band"></td>
</tr>
</table>

| Task (1M frames) | rl_games SAC, v5 tasks, 3 seeds | [sac-td3-td7](https://github.com/seungju-k1m/sac-td3-td7) SAC, v4 tasks |
|------|--------------|--------------------|
| HalfCheetah | 11,140 ± 665 | 10,469 ± 1,123 |
| Ant | 4,706 ± 1,379 | 4,623 ± 984 |
| Humanoid | 5,195 ± 198 | 5,044 ± 390 |

Reward per episode after 1M frames. rl_games: training reward with exploration noise, mean ± standard deviation of 3 seeds. sac-td3-td7: test episodes without noise, as printed in its README.

Humanoid keeps improving past the 1M-frame budget: a single run extended to 5M frames reaches **7,066**, about 40% above the reference's score at 1M frames. Full table, plots and reproduction in [docs/SAC_BENCHMARKS.md](docs/SAC_BENCHMARKS.md).

## Environments

* [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 3.x: NVIDIA's robot learning framework, with its own rl_games wrapper and train command; see [which rl_games it installs](docs/MIGRATING_TO_2.0.md#isaac-lab)
* [MJLab (MuJoCo Lab)](docs/MJLAB.md): quadruped, humanoid and MicroDuck locomotion, dexterous manipulation, live viewer play
* [EnvPool](docs/ENVPOOL.md): high-throughput MuJoCo, Atari and DM Control
* [MyoSuite](docs/MYOSUITE.md): musculoskeletal control through EnvPool, with results for elbow pose, finger pose and hand reach
* [DeepMind Control Suite](docs/DEEPMIND_CONTROL.md)
* [StarCraft 2 Multi-Agent Challenge](docs/SMAC.md)
* [NVIDIA Isaac Gym](docs/ISAAC_GYM.md) (legacy, rl_games <= 1.6.5)
* [Other environments](docs/OTHER.md)

## Papers and projects using rl_games

* Play2Perfect: What Matters in Dexterous Play Pretraining for Precise Assembly? (CoRL 2026): https://play2perfect.github.io/ https://arxiv.org/abs/2606.26428
* DextrAH-RGB: Visuomotor Policies to Grasp Anything with Dexterous Hands: https://dextrah-rgb.github.io/ https://arxiv.org/abs/2412.01791
* DexPBT: Scaling up Dexterous Manipulation for Hand-Arm Systems with Population Based Training: https://sites.google.com/view/dexpbt https://arxiv.org/abs/2305.12127
* DeXtreme: Transfer of Agile In-Hand Manipulation from Simulation to Reality: https://dextreme.org/ https://arxiv.org/abs/2210.13702
* Isaac Gym: High Performance GPU-Based Physics Simulation For Robot Learning: https://arxiv.org/abs/2108.10470
* Transferring Dexterous Manipulation from GPU Simulation to a Remote Real-World TriFinger: https://s2r2-ig.github.io/ https://arxiv.org/abs/2108.09779
* Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge? <https://arxiv.org/abs/2011.09533>
* Superfast Adversarial Motion Priors (AMP) implementation: https://twitter.com/xbpeng4/status/1506317490766303235 https://github.com/NVIDIA-Omniverse/IsaacGymEnvs
* OSCAR: Data-Driven Operational Space Control for Adaptive and Robust Robot Manipulation: https://cremebrule.github.io/oscar-web/ https://arxiv.org/abs/2110.00704
* EnvPool: A Highly Parallel Reinforcement Learning Environment Execution Engine: https://arxiv.org/abs/2206.10558 and https://github.com/sail-sg/envpool
* TimeChamber: A Massively Parallel Large Scale Self-Play Framework: https://github.com/inspirai/TimeChamber

## Implemented in PyTorch

* PPO with the support of asymmetric actor-critic variant
* SAC
* Support of end-to-end GPU accelerated training pipelines: MJLab (MuJoCo Warp), Isaac Lab. Legacy Isaac Gym: rl_games <= 1.6.5
* Masked actions support
* Multi-agent training, decentralized and centralized critic variants
* Self-play

## Quick start

The commands use [uv](https://docs.astral.sh/uv/getting-started/installation/). `python -m venv` and `pip` work as well.

```bash
git clone https://github.com/Denys88/rl_games.git
cd rl_games
uv venv --python 3.12 --seed   # --seed adds pip, which later commands on these pages use
source .venv/bin/activate
uv pip install -e ".[mujoco,envpool]"
sudo apt-get install -y libegl1 libopengl0   # Linux: EnvPool needs them, and many servers do not have them
```

Train an ant, watch the curves, play the best policy of the newest run:

```bash
python runner.py --train --file rl_games/configs/mujoco/ant_envpool.yaml
tensorboard --logdir runs
python runner.py --play --file rl_games/configs/mujoco/ant_envpool.yaml --checkpoint $(ls -t runs/Ant-v5_envpool_*/nn/Ant-v5_envpool.pth | head -1)
```

Every run has a folder of its own, `runs/<name>_<day-hour-minute-second>`, with the checkpoints in `nn` and the
TensorBoard logs in `summaries`. `--play` prints the reward of each finished game until you stop it with Ctrl+C, or until
`games_num` games are over if the config has that key under `player:`.

### Without an NVIDIA GPU

Training uses `cuda:0` unless the config names another device. Without an NVIDIA GPU it stops with
`Found no NVIDIA driver on your system`, `No CUDA GPUs are available` or `Torch not compiled with CUDA enabled`. Set
`device: cpu`, or `device: mps` on Apple Silicon, under `config:`. CartPole is solved in about half a minute on a processor:

```bash
sed "s/device: 'cuda'/device: cpu/" rl_games/configs/ppo_cartpole.yaml > cartpole_cpu.yaml
python runner.py --train --file cartpole_cpu.yaml
```

### Several GPUs

Set `multi_gpu: True` under `config:` and start one process per GPU with `torchrun`:

```bash
sed "s/multi_gpu: False/multi_gpu: True/" rl_games/configs/ppo_cartpole.yaml > cartpole_multi_gpu.yaml
torchrun --standalone --nnodes=1 --nproc_per_node=2 runner.py --train --file cartpole_multi_gpu.yaml
```

Each process prints a line that starts with `global_rank`. Without `multi_gpu: True` the same command starts separate
trainings on the first GPU, and each of them prints a warning.

SAC trains on several GPUs too: each process steps its own envs into its own replay, and the gradients are averaged at
every update; see the SAC options in [docs/CONFIG_PARAMS.md](docs/CONFIG_PARAMS.md).

### Experiment tracking

`--track` logs a run to [Weights and Biases](https://wandb.ai). Install it with `pip install wandb` and log in with
`wandb login`, or set `WANDB_API_KEY`:

```bash
python runner.py --train --file rl_games/configs/mujoco/ant_envpool.yaml --track
python runner.py --train --file rl_games/configs/mujoco/ant_envpool.yaml --track --wandb-project-name my-project --wandb-entity my-team
```

### Colab notebooks

* [MuJoCo training](https://colab.research.google.com/github/Denys88/rl_games/blob/master/notebooks/mujoco_training.ipynb): Walker2d with Gymnasium.
* [MJLab training](notebooks/mjlab_training.ipynb): GPU-parallel robot locomotion with MJLab (MuJoCo Warp). Trains a Unitree Go1 walking policy in minutes, renders it to video and tests how well it follows commands. Needs a local GPU.
* [MJLab training on Colab](https://colab.research.google.com/github/Denys88/rl_games/blob/master/notebooks/mjlab_training_colab.ipynb): the same for Colab GPUs, L4 or A100 recommended (T4 untested).
* ONNX export: [CartPole, discrete actions](https://colab.research.google.com/github/Denys88/rl_games/blob/master/notebooks/train_and_export_onnx_example_discrete.ipynb), [Pendulum, continuous actions](https://colab.research.google.com/github/Denys88/rl_games/blob/master/notebooks/train_and_export_onnx_example_continuous.ipynb), [Pendulum with an LSTM](https://colab.research.google.com/github/Denys88/rl_games/blob/master/notebooks/train_and_export_onnx_example_lstm_continuous.ipynb).

## Documentation

| I want to | Page |
|---|---|
| train my own environment or network, or use rl_games from Python | [HOW_TO_RL_GAMES](docs/HOW_TO_RL_GAMES.md) |
| train on a supported simulator or suite | [Environments](#environments) |
| look up a config key | [the table below](#config-parameters) for the basic keys, [CONFIG_PARAMS](docs/CONFIG_PARAMS.md) for more |
| train faster with `torch.compile` | [TORCH_COMPILE](docs/TORCH_COMPILE.md) |
| tune hyperparameters with a population | [examples/pbt](examples/pbt/README.md) to start, [PBT](docs/PBT.md) for everything |
| see SAC results | [SAC_BENCHMARKS](docs/SAC_BENCHMARKS.md) |
| move from 1.6.5 to 2.0.0 | [MIGRATING_TO_2.0](docs/MIGRATING_TO_2.0.md), and [GYMNASIUM_COMPATIBILITY](docs/GYMNASIUM_COMPATIBILITY.md) for environments of my own |

## Installation

For maximum training performance, PyTorch with CUDA is recommended. rl_games 2.0.0 needs torch 2.7 or newer.

```bash
pip install rl-games
```

The package holds the library and the configs. `runner.py`, which the commands on this page use, is only in the
repository: clone it as in the [quick start](#quick-start), or train
[from Python](docs/HOW_TO_RL_GAMES.md#rl_games-from-python-without-runnerpy).

Available extras: `atari` (also brings OpenCV, which CarRacing needs), `mujoco`, `envpool` and `wandb` (for `--track`):

```bash
pip install "rl-games[atari,mujoco,envpool]"     # from PyPI
pip install -e ".[atari,mujoco,envpool]"         # in a clone
```

* EnvPool runs vectorized MuJoCo, Atari and DM Control on the processor at high speed, see [docs/ENVPOOL.md](docs/ENVPOOL.md). Python 3.12 and newer get envpool 1.2.6 or newer, Python 3.11 gets 1.2.5.
* Some configs run their envs in [Ray](https://www.ray.io) processes and need `pip install ray`: the older Atari configs such as `ppo_breakout.yaml`, MiniGrid (also `pip install minigrid`), CarRacing, StarCraft and a few others. Without it they stop with `Ray is required for RayVecEnv`.
* The LunarLander, BipedalWalker and CarRacing configs need Box2D: `pip install "gymnasium[box2d]"`.
* `pufferlib` is not an extra, because its releases pin numpy < 2 and an old gymnasium: `pip install pufferlib --no-deps`.
* Python 3.11 to 3.14 work. Isaac Lab 3.x needs 3.12.

To work on rl_games itself, [uv](https://docs.astral.sh/uv/) installs the locked versions, all extras and the test tools:

```bash
uv sync --all-extras   # a plain `uv sync` removes the extras that are installed
uv run pytest
```

## Population Based Training

rl_games includes the [DexPBT](https://arxiv.org/abs/2305.12127)-lineage PBT observer
(originally from IsaacGymEnvs; Isaac Lab's `isaaclab_rl` maintains its own port) in
`rl_games.common.pbt`, for the PPO agents (`a2c_continuous`, `a2c_discrete`).
[examples/pbt/](examples/pbt/) is a runnable CartPole population and the template for a train
script; a population of 4 runs on CPU in under a minute:

```bash
bash examples/pbt/run_population.sh --members 4
```

See [docs/PBT.md](docs/PBT.md) for writing a train script, the replacement rules, restarts (in
place, through a supervisor or in the running process), multi-GPU members, dead and finished
members, and the config reference.

## Triton Kernels

When [Triton](https://github.com/triton-lang/triton) is installed, rl_games automatically uses custom Triton kernels for performance-critical operations like GAE (Generalized Advantage Estimation). This replaces the Python for-loop with a single fused GPU kernel.

Triton is enabled by default. To disable:

```bash
RLG_NO_TRITON=1 python runner.py --train --file rl_games/configs/mujoco/ant.yaml
```

Triton needs a C compiler (`gcc` or `clang`) to build the kernel. Without one, rl_games says so and uses the PyTorch loop, which computes the same values and takes 1 to 2 ms more per epoch.

With an NVIDIA GPU, run the benchmark to see the speedup:

```bash
python benchmarks/bench_triton_gae.py
```

## Config Parameters

The basic keys. More keys, with their defaults, are in [docs/CONFIG_PARAMS.md](docs/CONFIG_PARAMS.md#other-keys).

| Field                  | Example Value             | Default | Description                                                                                                                                                  |
| ---------------------- | ------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| seed                   | 8                         | None    | Seed for pytorch, numpy etc.                                                                                                                                 |
| algo                   |                           |         | Algorithm block.                                                                                                                                             |
| name                   | a2c_continuous            | None    | Algorithm name. Possible values are: sac, a2c_discrete, a2c_continuous                                                                                       |
| model                  |                           |         | Model block.                                                                                                                                                 |
| name                   | continuous_a2c_logstd     | None    | Possible values: continuous_a2c_logstd (Gaussian, log-std parametrization), continuous_a2c_tanh, discrete_a2c, multi_discrete_a2c, soft_actor_critic       |
| network                |                           |         | Network description.                                                                                                                                         |
| name                   | actor_critic              |         | Possible values: actor_critic, resnet_actor_critic, soft_actor_critic and flash_sac.                                                                         |
| separate               | False                     |         | Whether the critic gets a network of its own, with the same architecture. If you normalize values, False is better in almost all cases.                      |
| space                  |                           |         | Network space                                                                                                                                                |
| continuous             |                           |         | continuous or discrete                                                                                                                                       |
| mu_activation          | None                      |         | Activation for mu. In almost all cases None works the best, but we may try tanh.                                                                             |
| sigma_activation       | None                      |         | Activation for sigma. Will be treated as log(sigma) or sigma depending on model.                                                                             |
| mu_init                |                           |         | Initializer for mu.                                                                                                                                          |
| name                   | default                   |         |                                                                                                                                                              |
| sigma_init             |                           |         | Initializer for sigma. if you are using logstd model good value is 0.                                                                                        |
| name                   | const_initializer         |         |                                                                                                                                                              |
| val                    | 0                         |         |                                                                                                                                                              |
| fixed_sigma            | True                      |         | If true then sigma vector doesn't depend on input.                                                                                                           |
| cnn                    |                           |         | Convolution block.                                                                                                                                           |
| type                   | conv2d                    |         | conv2d, conv1d, coord_conv2d, conv2d_flatten or conv2d_spatial_softargmax.                                                                                   |
| activation             | elu                       |         | activation between conv layers.                                                                                                                              |
| initializer            |                           |         | Initializer. Some names are those of TensorFlow.                                                                                                             |
| name                   | glorot_normal_initializer |         | Initializer name                                                                                                                                             |
| gain                   | 1.4142                    |         | Additional parameter.                                                                                                                                        |
| convs                  |                           |         | Convolution layers. Same parameters as we have in torch.                                                                                                     |
| filters                | 32                        |         | Number of filters.                                                                                                                                           |
| kernel_size            | 8                         |         | Kernel size.                                                                                                                                                 |
| strides                | 4                         |         | Strides                                                                                                                                                      |
| padding                | 0                         |         | Padding                                                                                                                                                      |
| filters                | 64                        |         | Next convolution layer info.                                                                                                                                 |
| kernel_size            | 4                         |         |                                                                                                                                                              |
| strides                | 2                         |         |                                                                                                                                                              |
| padding                | 0                         |         |                                                                                                                                                              |
| filters                | 64                        |         |                                                                                                                                                              |
| kernel_size            | 3                         |         |                                                                                                                                                              |
| strides                | 1                         |         |                                                                                                                                                              |
| padding                | 0                         |         |
| mlp                    |                           |         | MLP Block. Convolution is supported too. See other config examples.                                                                                          |
| units                  |                           |         | Array of sizes of the MLP layers, for example: [512, 256, 128]                                                                                               |
| d2rl                   | False                     |         | Use d2rl architecture from https://arxiv.org/abs/2010.09163.                                                                                                 |
| activation             | elu                       |         | Activations between dense layers.                                                                                                                            |
| initializer            |                           |         | Initializer.                                                                                                                                                 |
| name                   | default                   |         | Initializer name.                                                                                                                                            |
| rnn                    |                           |         | RNN block.                                                                                                                                                   |
| name                   | lstm                      |         | RNN Layer name. lstm and gru are supported.                                                                                                                  |
| units                  | 256                       |         | Number of units.                                                                                                                                             |
| layers                 | 1                         |         | Number of layers                                                                                                                                             |
| before_mlp             | False                     | False   | Apply rnn before mlp block or not.                                                                                                                           |
| config                 |                           |         | RL Config block.                                                                                                                                             |
| reward_shaper          |                           |         | Reward Shaper. Can apply simple transformations.                                                                                                             |
| min_val                | -1                        |         | You can apply min_val, max_val, scale and shift.                                                                                                             |
| scale_value            | 0.1                       | 1       |                                                                                                                                                              |
| normalize_advantage    | True                      | required | Normalize Advantage.                                                                                                                                         |
| gamma                  | 0.995                     |         | Reward Discount                                                                                                                                              |
| tau                    | 0.95                      |         | Lambda for GAE. Called tau by mistake long time ago because lambda is keyword in python :(                                                                   |
| learning_rate          | 3e-4                      |         | Learning rate.                                                                                                                                               |
| name                   | walker                    |         | Name which will be used in tensorboard.                                                                                                                      |
| save_best_after        | 10                        |         | How many epochs to wait before start saving checkpoint with best score.                                                                                      |
| score_to_win           | 300                       |         | Training stops when the best mean score is above this value.                                                                                                 |
| grad_norm              | 1.5                       |         | Grad norm. Applied if truncate_grads is True. Good value is in (1.0, 10.0)                                                                                   |
| entropy_coef           | 0                         |         | Entropy coefficient. Good value for continuous space is 0. For discrete is 0.02                                                                              |
| truncate_grads         | True                      |         | Apply truncate grads or not. It stabilizes training.                                                                                                         |
| env_name               | BipedalWalker-v3          |         | Environment name.                                                                                                                                            |
| device                 | cpu                       | cuda:0  | Device of the training: cuda:0, cpu or mps.                                                                                                                  |
| multi_gpu              | True                      | False   | One training on several GPUs, started with torchrun, see [Several GPUs](#several-gpus).                                                                      |
| import_modules         | [my_env]                  | []      | Python modules to import first. They register your environments and networks.                                                                                |
| e_clip                 | 0.2                       |         | clip parameter for ppo loss.                                                                                                                                 |
| clip_value             | False                     |         | Apply clip to the value loss. If you are using normalize_value you don't need it.                                                                            |
| num_actors             | 16                        |         | Number of running actors/environments.                                                                                                                       |
| horizon_length         | 4096                      |         | Horizon length per each actor. Total number of steps will be num_actors*horizon_length * num_agents (if env is not MA num_agents==1).                        |
| minibatch_size         | 8192                      |         | Minibatch size. The total number of steps must be divisible by it.                                                                                           |
| minibatch_size_per_env | 8                         |         | Used only when `minibatch_size` is absent: the minibatch then has minibatch_size_per_env * num_actors steps.                                                 |
| mini_epochs            | 4                         |         | Number of miniepochs. Good value is in [1,10]                                                                                                                |
| critic_coef            | 2                         |         | Critic coef. by default critic_loss = critic_coef * 1/2 * MSE.                                                                                               |
| lr_schedule            | adaptive                  | required | None, linear or adaptive. Adaptive is the best for continuous control tasks. With continuous actions the adaptive rate changes after every minibatch, or after every miniepoch with [`schedule_type: standard`](docs/CONFIG_PARAMS.md#schedule_type); with discrete actions after every miniepoch. The linear rate falls once an epoch. |
| kl_threshold           | 0.008                     |         | KL threshold for the adaptive schedule. If KL < kl_threshold/2, lr = lr * 1.5; if KL > 2 * kl_threshold, lr = lr / 1.5.                                      |
| normalize_input        | True                      |         | Apply running mean std for input.                                                                                                                            |
| max_epochs             | 10000                     |         | Maximum number of epochs to run.                                                                                                                             |
| max_frames             | 5000000                   |         | Maximum number of frames (env steps) to run. `1e7` works too.                                                                                                            |
| normalize_value        | True                      |         | Use value running mean std normalization.                                                                                                                    |
| use_diagnostics        | True                      |         | Adds more information into the tensorboard.                                                                                                                  |
| value_bootstrap        | True                      |         | Bootstrap the value when an episode ends at its time limit. Very useful for locomotion envs.                                                                 |
| bound_loss_type        | regularisation            | bound   | Aux loss on the action means of a continuous policy. 'regularisation' is the sum of their squares, 'bound' the sum of the squares of the part outside -1.1 to 1.1. |
| bounds_loss_coef       | 0.0005                    | 0       | Regularisation coefficient                                                                                                                                   |
| use_smooth_clamp       | False                     |         | Use smooth clamp instead of regular for clipping                                                                                                             |
| zero_rnn_on_done       | False                     | True    | If False RNN internal state is not reset (set to 0) when an environment is reset. Could improve training in some cases, for example when domain randomization is on |
| player                 |                           |         | Player configuration block.                                                                                                                                  |
| render                 | True                      | False   | Render environment                                                                                                                                           |
| deterministic          | True                      | True    | Use deterministic policy ( argmax or mu) or stochastic.                                                                                                      |
| use_vecenv             | True                      | auto    | Use vecenv to create environment for player. Auto: True when the env is registered without an env_creator (envpool, pufferlib, plain gymnasium entries, config-registered `vecenv_type` envs); False for creator-based and unregistered names, so a subclass `create_env()` override runs |
| games_num              | 200                       |         | Number of games to run in the player mode.                                                                                                                   |
| env_config             |                           |         | Env configuration block. It goes directly to the environment. This example was take for my atari wrapper.                                                    |
| skip                   | 4                         |         | Number of frames to skip                                                                                                                                     |
| name                   | BreakoutNoFrameskip-v4    |         | The exact name of an (atari) gym env. An example, depends on the training env this parameters can be different.                                                                   |
| evaluation             | True                      | False   | Enables the evaluation feature for inferencing while training. |
| update_checkpoint_freq | 100                       | 100     | Frequency in number of steps to look for new checkpoints. |
| dir_to_monitor         |                           |         | Directory to search for checkpoints in during evaluation. |

## Custom network example

Complete examples of an environment and a network of your own: [docs/HOW_TO_RL_GAMES.md](docs/HOW_TO_RL_GAMES.md).

[simple test network](rl_games/envs/test_network.py)  
This network takes dictionary observation.
To register it, put this code into a module of your own and name the module under `config:`, `import_modules: [my_module]`:

```python
from rl_games.envs.test_network import TestNetBuilder 
from rl_games.algos_torch import model_builder
model_builder.register_network('testnet', TestNetBuilder)
```
[simple test environment](rl_games/envs/test/rnn_env.py)
[example environment](rl_games/envs/test/example_env.py)  

Additional environment supported properties and functions  

| Field                      | Default Value | Description                                                                                                                                                                                              |
| -------------------------- | ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| use_central_value          | False         | If true than returned obs is expected to be dict with 'obs' and 'state'                                                                                                                                  |
| value_size                 | 1             | Shape of the returned rewards. Network will support multihead value automatically.                                                                                                                        |
| concat_infos               | False         | Should default vecenv convert list of dicts to the dicts of lists. Very usefull if you want to use value_boostrapping. in this case you need to always return 'time_outs' : True or False, from the env. |
| get_number_of_agents(self) | 1             | Returns number of agents in the environment                                                                                                                                                              |
| has_action_mask(self)      | False         | Returns True if environment has invalid actions mask.                                                                                                                                                    |
| get_action_mask(self)      | None          | Returns action masks if  has_action_mask is true.  Good example is [SMAC Env](rl_games/envs/smac_env.py)                                                                                            |


## Release Notes

2.0.0

* Requirements and packaging:
  * Gymnasium only: `gym`, the cule and diambra integrations and `OldGymWrapper` are removed (#335, #376). `GymnasiumVecEnv` runs Gymnasium vector envs and custom env creators, including dict observations, seeds, terminal observations and time limits (#386, #408, #409, #416). With `next_step` autoreset, the reset-only step is left out of PPO batches, the SAC replay and the player's statistics (#356, #362, #424).
  * Env names: `Pendulum-v0`, `LunarLander-v2`, `LunarLanderContinuous-v2` and `CarRacing-v0` are now `Pendulum-v1`, `LunarLander-v3`, `LunarLanderContinuous-v3` and `CarRacing-v3`. `openai_gym` is now called `ray`, and the old name still works. The names and configs of Brax, slime_gym, OpenAI's robot gym, Roboschool, Super Mario and Flex are removed. An unknown name stops with an error that points to the [table of names](docs/MIGRATING_TO_2.0.md#environment-names) (#335, #343, #362, #475).
  * Python 3.11 to 3.14, torch 2.7 or newer, numpy 1.26 or 2.x. torch 2.16, which removed `torch.jit.script`, is supported (#462).
  * Poetry and `setup.py` are replaced by `pyproject.toml` with uv, and `uv.lock` is committed (#343, #355).
  * EnvPool 1.2.6 or newer on Python 3.12 and newer, 1.2.5 on Python 3.11 (#351, #375).
  * `opencv-python`, `wandb` and `setproctitle` are not installed with the package. The `atari` extra brings OpenCV, which the Atari and CarRacing wrappers need, and the `wandb` extra brings Weights and Biases for `--track` (#475).
* Changed defaults and behaviour. Check these before comparing runs with 1.6.x; [docs/MIGRATING_TO_2.0.md](docs/MIGRATING_TO_2.0.md) says how to get the old behaviour:
  * `torch_compile` is off by default; it was on in 1.6.5 (#372).
  * Adaptive LR schedule: the default ceiling `max_lr` is 1e-3 instead of 1e-2. `min_lr` and `max_lr` are config keys (#360, #372).
  * The KL that drives the adaptive schedule is exact; the old formula's 1e-5 terms biased it at small sigma (#381).
  * `normalize_input`: the observation normalizer starts from a prior worth one PPO epoch of samples. `normalize_input_init_count: 1` gives the old start (#371).
  * The observation and value normalizers are plain modules; they were `torch.jit.script` modules. Checkpoints load unchanged. On an env that takes no time, a PPO epoch is as fast or up to 3% faster. With `torch_compile` on before and after this change it is 7 to 18% faster, because the normalizer is now compiled with the model. The batch mean and variance come from one pass, so the running statistics can differ from 1.6.5 in the last float32 digit (#463).
  * `normalize_value`: the stored value predictions are normalized with the same running statistics as the returns, which shifts the `clip_value` window (#381).
  * Multi-GPU PPO averages gradients with `DistributedDataParallel` (`multi_gpu_grad_sync: 'flat_allreduce'` keeps the old path) and synchronizes the running normalization statistics across ranks (`multi_gpu_sync_stats`, on by default). An agent subclass with its own `train` or `calc_gradients` calls `self.setup_multi_gpu()` before training and runs the training forward through `self.train_model()`; otherwise the first step stops with an error that says so. A network with parameters that get no gradient needs `ddp_find_unused_parameters: True` (#363, #369, #376).
  * `mixed_precision: True` means fp16 with loss scaling, as up to 1.6.1; in 1.6.5 it meant bf16. `mixed_precision: bf16` gives the policy's updates the precision of 1.6.5. New: rollouts run under the same autocast as the updates, and the central value network follows the key unless `central_value_config` sets its own. For continuous control keep the default, `False`; see [docs/CONFIG_PARAMS.md](docs/CONFIG_PARAMS.md) (#383).
  * `normalization: layer_norm` or `batch_norm` in a network config adds the norm layers to every MLP; 1.6.5 used the key only for `cnn.convs` and for a `d2rl` MLP. A 1.6.5 checkpoint without `d2rl` loads after the key is removed, except one with `cnn.convs`, which does not load (#343).
  * `PongNoFrameskip-v4`, `BreakoutNoFrameskip-v4` and `MsPacmanNoFrameskip-v4` are Gymnasium vector envs with frames of shape (4, 84, 84); they were Ray envs with (84, 84, 4). A lost life now starts a new game, and nothing presses FIRE at the start. A 1.6.5 checkpoint plays with `env_name: atari_gym` and `env_config: {name: PongNoFrameskip-v4}` (#335).
  * The shipped MuJoCo configs use the v5 envs. Their observations can differ in size from v4 (Ant: 105 instead of 27), so play a 1.6.5 checkpoint with your old config file (#343).
  * `--play` creates a vector env with `num_actors` envs for every env that is registered without an `env_creator` (plain Gymnasium names, EnvPool, PufferLib); 1.6.5 created one env (16 for EnvPool). `--num_actors 1` plays in one env (#376).
  * Losses and the KL of batches with `rnn_masks` are averaged over the valid rows; before, the sum was divided by the number of all rows. The agents of 1.6.5 set no masks, so this concerns subclasses that do (#362).
  * A state-dependent sigma head (`fixed_sigma: false`) with `sigma_init: const_initializer` starts from a uniform std: the initial value goes to the bias, not to the weights (#360).
  * `seed: 0` seeds the run; it was treated as no seed (#367).
  * Restoring a PPO checkpoint (`--checkpoint`, a PBT restart): the adaptive learning rate continues from the checkpoint, and `weight_decay` comes from the config. 1.6.5 started the adaptive learning rate over from the config's `learning_rate` and kept the checkpoint's `weight_decay`. A changed `learning_rate` or `entropy_coef` scales the checkpoint's scheduled value, and rank 0 prints the values a changed config gave the learner; see [docs/CONFIG_PARAMS.md](docs/CONFIG_PARAMS.md#hyperparameters-when-a-checkpoint-is-restored). A checkpoint written by 1.6.5 stores no scheduled value, so its learning rate starts at the config's `learning_rate`, as before (#367, #382).
  * Atari through EnvPool with `has_lives: True`: `scores/mean` counts a game the time limit ends as a game of its own. Before, its points were added to the next game's score. Configs with `has_lives: False` are not affected; see [docs/ENVPOOL.md](docs/ENVPOOL.md) (#382).
  * `RayVecEnv` with `concat_infos=False` returns one merged info dict, so `value_bootstrap` applies to Ray envs. The info dicts of the single envs are in `infos['worker_infos']` (#356), also for `vecenv_type: 'GYMNASIUM'` with an `env_creator` (#475).
  * SAC: the observation normalizer updates once per env frame. The entropy is measured in the environment's action units (`log_prob` includes the action-scale Jacobian), so with action bounds other than -1 to 1 the same config gives another amount of noise; for bounds of ±s, `target_entropy_coef: 1 - ln(s)`, written as a number, gives the old amount. `utd_ratio` sets the updates per env frame (`num_updates_per_step` is still read). SAC curves differ from 1.6.5 (#356).
  * SAC resumed from a checkpoint without a replay buffer (the default) collects the warm-up length with the restored policy before its first update. Before, updates started on the first stored step, because the warm-up is keyed on the restored epoch. `resume_refill_frames` sets the length; `0` gives the old behaviour (#459).
  * The `continuous_a2c` model and the `rnd_curiosity` network are removed; neither could train (#377).
* New:
  * Population Based Training in the core library, `rl_games.common.pbt`: the DexPBT and threshold replacement rules, restarts in place, through a supervisor or in the running process, and members on several GPUs. `examples/pbt` is a runnable CartPole population; see [docs/PBT.md](docs/PBT.md) (#359, #382).
  * MJLab support, with configs and results for Unitree Go1 and G1, WujiHand and MicroDuck, and live viewer play with runtime commands; see [docs/MJLAB.md](docs/MJLAB.md) (#347, #360, #372, #381).
  * Apple Silicon: training on MPS with `device: mps` (#351).
  * Triton kernel for GAE, used when Triton is installed and the machine has a C compiler; `RLG_NO_TRITON=1` turns it off (#346, #358).
  * SAC: multi-GPU data-parallel training (`multi_gpu: True`), FlashSAC options, CUDA-graph updates (`update_cuda_graph`) and the replay buffer in checkpoints (`save_replay_buffer`) (#340, #395, #396). MuJoCo results are in [docs/SAC_BENCHMARKS.md](docs/SAC_BENCHMARKS.md).
  * PPO options: `mixed_precision: fp16` and `bf16`, `sigma_parametrization` (`exp`, `softplus`, `linear`), `min_sigma`, `max_sigma`, `logstd_bounds`, `kl_reference`, `kl_schedule_source` and `lr_multiplier`; see [docs/CONFIG_PARAMS.md](docs/CONFIG_PARAMS.md) (#360, #362, #381, #383, #422).
  * `stop_fn`: a custom stop callback for training (#350).
  * `capability_manifest`: a config block stored in checkpoints and restored on load (#366).
  * `symmetry_loss`: a mirror loss on the policy mean for continuous PPO; see [docs/CONFIG_PARAMS.md](docs/CONFIG_PARAMS.md) (#372).
  * Your own envs and networks from YAML alone: `import_modules` imports the modules that register them, `vecenv_type` binds `env_name` to a registered vec env type, and `algo_observer` selects the `default` or `isaac` observer; see [docs/HOW_TO_RL_GAMES.md](docs/HOW_TO_RL_GAMES.md) (#360).
  * `AlgoObserver` has two more hooks, which PPO calls: `before_steps` and `after_train`. An observer without them keeps working (#382, #475).
  * `rl_games.__version__` (#475).
  * `DiscretizeActions` wrapper: a Box action space as a tuple of Discrete spaces (#361).
  * MyoSuite configs on EnvPool, and `max_steps` for the player (#370).
  * A PPO checkpoint without a central value network restores into an agent that has one (#450).
* Fixes:
  * PPO: `normalize_rms_advantage` trains again (#365); action masks for multi-discrete heads of different sizes (#361); normalization of dict observations (#364); frame-based LR schedules anneal, and the ranks of a multi-GPU run keep the same learning rate (#355); a resume no longer overwrites the best checkpoint (#355); NaN from advantage normalization of a single transition and from the smoothed clip (#406, #407).
  * Recurrent training: `seq_len` is read as a fallback for `seq_length` (#367); `PPODataset` itself rejects minibatches that would split sequences, as the agents already did (#394); the multi-agent central value keeps dones with their env and its state through bootstrap queries (#391, #405). PPO without an RNN no longer needs a batch divisible by `seq_length` (#442).
  * An env that your script registers with `vecenv_type: 'RAY'` reaches the Ray workers; it stopped with a `KeyError` (#475).
  * `torchrun` with a config that lacks `multi_gpu: True` prints a warning. It starts separate trainings on the first GPU (#475).
  * `IsaacAlgoObserver` on several GPUs: only rank 0 collects the episode infos. The other ranks kept all of them, so their memory grew for the whole run (#473).
  * Counts written with an exponent in YAML (`max_frames: 1e7`, `replay_buffer_size: 1e6`) are read as whole numbers. PyYAML gives such values as strings, and they failed with a `TypeError` that did not name the key. Covers `max_frames`, `max_steps` and `max_epochs` for PPO and SAC, and SAC's `replay_buffer_size`, `num_warmup_frames` and `resume_refill_frames` (#464).
  * SAC: checkpoints save what restore reads (#355); replay buffer fixes for batches larger than the capacity, NumPy 2 and prioritized sampling (#384, #392, #393, #397); the player runs without autograd (#421). The replay keeps its own copy of the observation and the action; with an env that returns the same tensor every step, it stored the next observation in place of the current one. The target critic starts as a copy of the critic with every initializer (#469). NumPy observation dicts (#446) and the random warm-up with several agents per env (#443) work. `--play` scales the actions to the env's bounds, as training does; before, it only clipped them, so play scores change on envs with bounds other than -1 to 1 (#356).
  * Player: action masks of vector envs (#410), the `env_config` seed reaches the envs (#426), discrete action shapes (#420), balanced reward statistics (#412), evaluation checkpoints and evaluation without `dir_to_monitor` (#411, #432). `evaluation: True` works with `watchdog` 5 and newer (#475).
  * `RayVecEnv` with a single worker batches dict observations (#385).
  * Networks: recurrent Impala policies (#419, #423), `IdentityRNN` (#417), noisy dense layers (#400), spatial softargmax on rectangular maps (#401), `CoordConv2d` memory (#414), MLP widths with `norm_only_first_layer` (#413), two-hot targets (#404), signed transforms (#403), the bias correction of moving statistics (#402), `RunningMeanStd` on empty batches (#399).
  * Experiment sweeps visit every group (#398).
  * The ONNX export notebooks use `torch.export` and Gymnasium. In the LSTM example the states are named `out_state` and `hidden_state` as inputs, `next_out_state` and `next_hidden_state` as outputs (#474).

1.6.5

* Added torch.compile support with configurable modes. Requires torch 2.2 or newer.
  * On by default, with the mode `default`
  * Configurable via `torch_compile` parameter in yaml configs (true/false/"default"/"reduce-overhead"/"max-autotune")
  * Separate compilation modes for actor and central value networks
  * See [torch.compile documentation](docs/TORCH_COMPILE.md) for detailed configuration and mode selection guidance
* Fixed critical bugs in asymmetric actor-critic (central_value) training:
  * Fixed incorrect device reference in `update_lr()` method
  * Fixed infinite loop when iterating over dataset
  * Added proper `__iter__` method to `PPODataset` class
* Fixed variance calculation in `RunningMeanStd` to use population variance
* Fixed get_mean_std_with_masks function.
* Fixed missing central value optimizer state in checkpoint save/load
* Added myosuite support.
* Added auxilary loss support.
* Update for tacsl release: CNN tower processing, critic weights loading and freezing.
* Fixed SAC input normalization.
* Fixed SAC agent summary writer to use configured directory instead of hardcoded 'runs/'
* Fixed default player config num_games value.
* Fixed applying minibatch size per env.
* Added concat_output support for RNN.
* SAC improvements:
  * Fixed missing `gamma_tensor` initialization bug
  * Removed hardcoded torch.compile decorators (now respects YAML config)
  * Optimized tensor operations and removed unnecessary clones
* Environment wrapper fixes:
  * Fixed tuple/list observation handling for compatibility with various gym environments
  * Added proper numpy to torch tensor conversion in `cast_obs`
  * Fixed missing gym import in envpool wrapper
* Ray integration improvements:
  * Moved Ray import to lazy loading (only when RayVecEnv is used)
  * Added configurable Ray initialization with `ray_config` parameter
  * Added proper cleanup with `close()` method for Ray actors
  * Default 1GB object store memory allocation


1.6.1

* Fixed Central Value RNN bug which occurs if you train ma multi agent environment.
* Added Deepmind Control PPO benchmark.
* Added a few more experimental ways to train value prediction (OneHot, TwoHot encoding and crossentropy loss instead of L2).
* New methods didn't. It is impossible to turn it on from the yaml files. Once we find an env which trains better it will be added to the config.
* Added shaped reward graph to the tensorboard.
* Fixed bug with SAC not saving weights with save_frequency.
* Added multi-node training support for GPU-accelerated training environments like Isaac Gym. No changes in training scripts are required. Thanks to @ankurhanda and @ArthurAllshire for assistance in implementation.
* Added evaluation feature for inferencing during training. Checkpoints from training process can be automatically picked up and updated in the inferencing process when enabled.Enhanced
* Added get/set API for runtime update of rl training parameters. Thanks to @ArthurAllshire for the initial version of fast PBT code.
* Fixed SAC not loading weights properly.
* Removed Ray dependency for use cases it's not required.
* Added warning for using deprecated 'seq_len' instead of 'seq_length' in configs with RNN networks.


1.6.0

* Added ONNX export colab example for discrete and continious action spaces. For continuous case LSTM policy example is provided as well.
* Improved RNNs training in continuous space, added option `zero_rnn_on_done`.
* Added NVIDIA CuLE support: https://github.com/NVlabs/cule
* Added player config everride. Vecenv is used for inference.
* Fixed multi-gpu training with central value.
* Fixed max_frames termination condition, and it's interaction with the linear learning rate: https://github.com/Denys88/rl_games/issues/212
* Fixed "deterministic" misspelling issue.
* Fixed Mujoco and Brax SAC configs.
* Fixed multiagent envs statistics reporting. Fixed Starcraft2 SMAC environments.

1.5.2

* Added observation normalization to the SAC.
* Returned back adaptive KL legacy mode.

1.5.1

* Fixed build package issue.

1.5.0

* Added wandb support.
* Added poetry support.
* Fixed various bugs.
* Fixed cnn input was not divided by 255 in case of the dictionary obs.
* Added more envpool mujoco and atari training examples. Some of the results: 15 min Mujoco humanoid training, 2 min atari pong.
* Added Brax and Mujoco colab training examples.
* Added 'seed' command line parameter. Will override seed in config in case it's > 0.
* Deprecated `horovod` in favor of `torch.distributed` ([#171](https://github.com/Denys88/rl_games/pull/171)).

1.4.0

* Added discord channel https://discord.gg/hnYRq7DsQh :)
* Added envpool support with a few atari examples. Works 3-4x time faster than ray.
* Added mujoco results. Much better than openai spinning up ppo results.
* Added tcnn(https://github.com/NVlabs/tiny-cuda-nn) support. Reduces 5-10% of training time in the IsaacGym envs. 
* Various fixes and improvements.

1.3.2

* Added 'sigma' command line parameter. Will override sigma for continuous space in case if fixed_sigma is True.

1.3.1

* Fixed SAC not working

1.3.0

* Simplified rnn implementation. Works a little bit slower but much more stable. 
* Now central value can be non-rnn if policy is rnn.
* Removed load_checkpoint from the yaml file. now --checkpoint works for both train and play.

1.2.0

* Added Swish (SILU) and GELU activations, it can improve Isaac Gym results for some of the envs.
* Removed tensorflow and made initial cleanup of the old/unused code.
* Simplified runner.
* Now networks are created in the algos with load_network method.

1.1.4

* Fixed crash in a play (test) mode in player, when simulation and rl_devices are not the same.
* Fixed variuos multi gpu errors.

1.1.3

* Fixed crash when running single Isaac Gym environment in a play (test) mode.
* Added config parameter ```clip_actions``` for switching off internal action clipping and rescaling

1.1.0

* Added to pypi: ```pip install rl-games```
* Added reporting env (sim) step fps, without policy inference. Improved naming.
* Renames in yaml config for better readability: steps_num to horizon_length amd lr_threshold to kl_threshold



## Custom stop callback

In addition to the built-in `score_to_win`, `max_epochs`, and `max_frames` stop conditions, training can be terminated by a user-defined callback. The callback receives the algorithm instance and returns `True` to stop. It is checked once per epoch on rank 0 and broadcast to other ranks under multi-GPU. Works with PPO (continuous and discrete) and SAC.

The signature:

```python
def my_stop(algo) -> bool:
    # algo exposes: epoch_num, frame, last_mean_rewards, mean_rewards,
    # game_rewards, game_lengths, config, ...
    return algo.last_mean_rewards > 18.0 and algo.epoch_num >= 100
```

There are two ways to wire it in.

### A. Manual algo instantiation

Build the agent yourself, set the callback, then call `train()`:

```python
import yaml
from rl_games.torch_runner import Runner

with open('rl_games/configs/atari/ppo_pong.yaml') as f:
    cfg = yaml.safe_load(f)

runner = Runner()
runner.load(cfg)
runner.load_config(runner.default_config)

agent = runner.algo_factory.create(
    runner.algo_name, base_name='run', params=runner.params
)
agent.stop_fn = lambda algo: algo.last_mean_rewards > 18.0 and algo.epoch_num >= 100
agent.train()
```

### B. Through `Runner.run`

Pass the callable in the runtime args dict (programmatic), or reference it from YAML by import path (string).

Programmatic:

```python
def my_stop(algo):
    return algo.last_mean_rewards > 18.0 and algo.epoch_num >= 100

runner = Runner()
runner.load(cfg)
runner.run({'train': True, 'stop_fn': my_stop})
```

YAML — set `config.stop_fn` to either `pkg.mod:function` or `pkg.mod.function`:

```yaml
params:
  config:
    stop_fn: my_project.stops:reward_plateau
```

The string is resolved by `importlib` at training start. `args['stop_fn']` (programmatic) takes precedence over `config['stop_fn']` (YAML) if both are set.

`stop_fn` must be a callable taking the algo and returning `bool`; an `ValueError` is raised at startup otherwise.


## Troubleshooting

* `ModuleNotFoundError` for an environment: the extras install Atari, MuJoCo and EnvPool only. Other environments need packages of their own, see [Environments](#environments).
* `Found no NVIDIA driver on your system`, `No CUDA GPUs are available` or `Torch not compiled with CUDA enabled`: see [Without an NVIDIA GPU](#without-an-nvidia-gpu).
* `env_name ... is not registered` with a config from rl_games 1.6: see [docs/MIGRATING_TO_2.0.md](docs/MIGRATING_TO_2.0.md).
* `ImportError: libEGL.so.1` from `import envpool`: `sudo apt-get install -y libegl1 libopengl0`.

## Citing

If you use rl-games in your research please use the following citation:

```bibtex
@misc{rl-games2021,
title = {rl-games: A High-performance Framework for Reinforcement Learning},
author = {Makoviichuk, Denys and Makoviychuk, Viktor},
month = {May},
year = {2021},
publisher = {GitHub},
journal = {GitHub repository},
howpublished = {\url{https://github.com/Denys88/rl_games}},
}
```
