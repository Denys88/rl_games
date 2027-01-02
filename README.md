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

> **2.0.0 (unreleased):** gymnasium only, Python >= 3.11, EnvPool restored (1.2.6 on Python 3.12+, 1.2.5 on 3.11). See [docs/GYMNASIUM_COMPATIBILITY.md](docs/GYMNASIUM_COMPATIBILITY.md) for the API changes and the [release notes](#release-notes) for everything that changed since 1.6.5.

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

- **Beats the reference trainers on their own tasks, same machine, same budget.** MicroDuck: 148 vs 120 final return over three seeds, and their final level reached in 3 minutes instead of 16. Go1 flat velocity: 86.8 vs 83.2. WujiHand reorientation: 19.1–20.1 vs 16.9 goal reaches per episode over three seeds, the reference's score in 1.3–1.4 h instead of 2.1 h, 21.1 on two GPUs. Lift-Cube-Yam: success 0.85 vs 0.72.
- **Built for GPU simulators.** One process drives thousands of environments. Asymmetric actor-critic with a separate central-value critic, RNN policies, Triton GAE, `torch.compile`, DistributedDataParallel multi-GPU, population-based training, self-play, ONNX export, a live viewer with keyboard command control.
- **Proven in sim-to-real.** DeXtreme, DexPBT, TriFinger, DextrAH-RGB and Play2Perfect trained their policies with rl_games.
- **SAC too.** Matches or exceeds published reference scores at 1M frames on HalfCheetah, Ant and Humanoid, and keeps improving past that budget.

## Results

### MicroDuck: Pollen's biped, their recipe, same machine

*The task plugin runs on mjlab 1.6 from our fork, [ViktorM/microduck_rl](https://github.com/ViktorM/microduck_rl) (branch `rl-games`, the default), which also carries the ONNX exporter and the deployment guide; install steps in [docs/MJLAB.md](docs/MJLAB.md).*

<table width="100%">
<tr>
<td width="50%" align="center"><img src="docs/pictures/mjlab/microduck_forward.gif" width="100%" alt="MicroDuck walking forward under a 0.4 m/s command with commanded and measured velocity shown"></td>
<td width="50%"><img src="docs/pictures/mjlab/microduck_comparison_wall.png" width="100%" alt="MicroDuck training reward vs wall-clock: rl_games crosses the rsl-rl final level at 3 minutes and finishes at 148 vs 120"></td>
</tr>
<tr>
<td><b>Forward 0.4 m/s</b>, the shipped config's policy. The overlay shows the commanded and the measured body-frame velocity.</td>
<td>Same environment, reward terms and 4096 x 24 geometry as Pollen's rsl-rl reference: rl_games (3 seeds) crosses the reference's final level at 3 min vs 16.3 and finishes at 148 vs 120.</td>
</tr>
<tr>
<td width="50%" align="center"><img src="docs/pictures/mjlab/microduck_backward.gif" width="100%" alt="MicroDuck walking backward under a 0.4 m/s command"></td>
<td width="50%" align="center"><img src="docs/pictures/mjlab/microduck_turn.gif" width="100%" alt="MicroDuck turning in place at 1.0 rad/s"></td>
</tr>
<tr>
<td><b>Backward 0.4 m/s</b>, same policy.</td>
<td><b>Turn in place at 1.0 rad/s</b>: measured 1.0 rad/s.</td>
</tr>
<tr>
<td width="50%" align="center"><img src="docs/pictures/mjlab/microduck_speed.gif" width="100%" alt="MicroDuck speed-lane policy walking at about 0.4 m/s under a 0.8 m/s command"></td>
<td><b>Speed lane.</b> A tracking-gated curriculum on the forward command, a gait term and a mirror-symmetry loss take the same robot to <b>0.39 m/s</b> with no falls, against 0.33 m/s for Pollen's released policy under the same 0.8 m/s command. Recipe in <a href="docs/MJLAB.md#microduck-flat-velocity">docs/MJLAB.md</a>.</td>
</tr>
</table>

### Unitree Go1 and WujiHand on MJLab

<table width="100%">
<tr>
<td width="50%" align="center"><img src="docs/pictures/mjlab/go1_velocity.gif" width="100%" alt="Unitree Go1 tracking velocity commands: 1.0 m/s, a 0.7 rad/s turn, 1.5 m/s"></td>
<td width="50%"><img src="docs/pictures/mjlab/go1_flat_comparison_5000.png" width="100%" alt="Go1 flat velocity: rl_games 97.0 vs mjlab rsl-rl reference 94.0 over the first 5000 iterations"></td>
</tr>
<tr>
<td><b>Go1 flat velocity</b>, the shipped config's policy: 1.0 m/s, a 0.7 rad/s turn, then 1.5 m/s (1.1 m/s achieved).</td>
<td>Against mjlab's rsl-rl reference, first 5000 of 10k iterations: 97.0 vs 94.0; final 86.8 vs 83.2 after the stage-2 command range opens.</td>
</tr>
<tr>
<td width="50%" align="center"><img src="docs/pictures/mjlab/wujihand_reorient.gif" width="100%" alt="WujiHand in-hand cube reorientation"></td>
<td width="50%"><img src="docs/pictures/mjlab/wuji_reorient_comparison.png" width="100%" alt="WujiHand reorientation: rl_games 19.1–20.1 vs rsl-rl fork 16.9 goal reaches per episode, three seeds"></td>
</tr>
<tr>
<td><b>WujiHand in-hand reorientation</b> (<a href="https://github.com/wuji-technology/wuji-mjlab">wuji-mjlab</a>), unmodified task; the exported ONNX policy passes the project's sim2sim deployment protocol.</td>
<td>19.1–20.1 vs 16.9 goal reaches per episode at the same training budget (three seeds), the reference's final score in 1.3–1.4 h instead of 2.1 h; 21.1 on two GPUs. Recipe and stability notes in <a href="docs/MJLAB.md">docs/MJLAB.md</a>.</td>
</tr>
<tr>
<td width="50%"><img src="docs/pictures/mjlab/go1_rough_training.png" width="100%" alt="Go1 rough terrain: central value network reaches about 60 reward vs about 45 without it"></td>
<td><b>Go1 rough terrain.</b> The asymmetric central-value critic on the privileged observation group lifts the reward from about 45 to about 60. The same recipe trains Lift-Cube-Yam manipulation to 0.85 episode success vs 0.72 for the reference. Recipes, configs and the live viewer: <a href="docs/MJLAB.md">docs/MJLAB.md</a>.</td>
</tr>
</table>

### Unitree G1 humanoid on MJLab

<table width="100%">
<tr>
<td width="50%" align="center"><img src="docs/pictures/mjlab/g1_velocity.gif" width="100%" alt="Unitree G1 humanoid walking toward the camera at 1.0 m/s and turning"></td>
<td width="50%"><img src="docs/pictures/mjlab/g1_flat_training_8k.png" width="100%" alt="G1 flat velocity training reward over 10k iterations at 8192 envs on two GPUs"></td>
</tr>
<tr>
<td><b>G1 flat velocity</b>: 1.0 m/s (1.05 achieved), a 0.5 rad/s turn, 0.8 m/s, no falls. 8192 environments on two GPUs with DistributedDataParallel.</td>
<td>Training reward of that run; the clip is the iteration-4959 checkpoint. Humanoid reward is a poor proxy for walking, so the G1 config is documented by behaviour rather than by a reward comparison.</td>
</tr>
</table>

### SAC: MuJoCo via EnvPool

<table width="100%">
<tr>
<td width="30%" align="center"><img src="docs/pictures/sac/humanoid_v5_5M.gif" width="240" alt="Humanoid-v5 running, trained with rl_games SAC"></td>
<td width="70%"><img src="docs/pictures/sac/humanoid_v5_5M.png" width="100%" alt="Humanoid-v5 SAC training curve to 5M frames reaching 7,066 against the 1M reference band"></td>
</tr>
</table>

| Task (1M frames, 3 seeds) | rl_games SAC | Reference SAC |
|------|--------------|--------------------|
| HalfCheetah | 11,140 ± 665 | 10,469 ± 1,123 |
| Ant | 4,706 ± 1,379 | 4,623 ± 984 |
| Humanoid | 5,195 ± 198 | 5,044 ± 390 |

Humanoid keeps improving past the 1M-frame budget: a single run extended to 5M frames reaches **7,066**, about 40% above the reference mean. Full table, plots and reproduction in [docs/SAC_BENCHMARKS.md](docs/SAC_BENCHMARKS.md).

## Environments

* [MJLab (MuJoCo Lab)](docs/MJLAB.md): quadruped, humanoid and MicroDuck locomotion, dexterous manipulation, live viewer play
* [EnvPool](docs/ENVPOOL.md): high-throughput MuJoCo, Atari and DM Control
* [MyoSuite](docs/MYOSUITE.md): musculoskeletal control, envpool-vectorized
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

 Implemented in Tensorflow 1.x (was removed in this version):

* Rainbow DQN
* A2C
* PPO

## Quickstart: Colab in the Cloud

Explore RL Games quick and easily in colab notebooks:

* [Mujoco training](https://colab.research.google.com/github/Denys88/rl_games/blob/master/notebooks/mujoco_training.ipynb) Mujoco gymnasium training example.
* [MJLab training](notebooks/mjlab_training.ipynb) GPU-parallel robot locomotion with MJLab (MuJoCo Warp): trains a Unitree Go1 walking policy in minutes, renders it to video, probes command tracking. Local GPU required.
* [MJLab training on Colab](https://colab.research.google.com/github/Denys88/rl_games/blob/master/notebooks/mjlab_training_colab.ipynb) Same pipeline for Colab GPUs — L4/A100 recommended (T4 untested).
* [Onnx discrete space export example with Cartpole](https://colab.research.google.com/github/Denys88/rl_games/blob/master/notebooks/train_and_export_onnx_example_discrete.ipynb)
* [Onnx continuous space export example with Pendulum](https://colab.research.google.com/github/Denys88/rl_games/blob/master/notebooks/train_and_export_onnx_example_continuous.ipynb)
* [Onnx continuous space with LSTM export example with Pendulum](https://colab.research.google.com/github/Denys88/rl_games/blob/master/notebooks/train_and_export_onnx_example_lstm_continuous.ipynb)

## Installation

PyTorch 2.11 or newer is required, with CUDA for maximum training performance.

```bash
pip install rl-games
```

Or clone the repo and install the latest version from source:
```bash
pip install -e .
```

With optional extras (e.g. Atari, Mujoco, EnvPool):
```bash
pip install -e ".[atari,mujoco,envpool]"
```

Available extras: `atari`, `mujoco`, `envpool`. (`pufferlib` is no longer an
extra: its current releases pin numpy<2 / old gymnasium, conflicting with this
project's floors — `pip install pufferlib --no-deps`; the extra returns with
pufferlib 4.0.)

For high-throughput vectorized MuJoCo / Atari / DM Control training, install the `envpool` extra and see [docs/ENVPOOL.md](docs/ENVPOOL.md).

### Using uv (recommended)

[uv](https://docs.astral.sh/uv/) is a fast Python package manager. To create a virtual environment and install rl_games:

```bash
# 3.12+ resolves envpool 1.2.6; a 3.11 venv falls back to envpool 1.2.5
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[mujoco,envpool]"
```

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


## Development setup

```bash
uv venv --python 3.11  # project floor (Isaac Lab); .[envpool] resolves envpool 1.2.5 here
source .venv/bin/activate
uv pip install -e ".[atari,mujoco]"
```

## Training
**NVIDIA Isaac Gym (legacy)**

Isaac Gym Preview is end-of-life and not supported by current rl_games
(it requires Python <= 3.8). To run legacy Isaac Gym / IsaacGymEnvs
projects use the last supporting release, `rl-games==1.6.5`, and its
documentation: https://github.com/Denys88/rl_games/tree/v1.6.5 — see
[docs/ISAAC_GYM.md](docs/ISAAC_GYM.md). For current GPU-accelerated
training see [MJLab (MuJoCo Warp)](docs/MJLAB.md) and Isaac Lab.

**Other**

*Atari Pong*

```bash
python runner.py --train --file rl_games/configs/atari/ppo_pong.yaml
python runner.py --play --file rl_games/configs/atari/ppo_pong.yaml --checkpoint runs/PongNoFrameskip_ray_22-10-15-30/nn/PongNoFrameskip_ray.pth
```

The name of a run's folder ends with the day and time it started.

## Experiment tracking

rl_games support experiment tracking with [Weights and Biases](https://wandb.ai).

```bash
python runner.py --train --file rl_games/configs/atari/ppo_breakout.yaml --track
WANDB_API_KEY=xxxx python runner.py --train --file rl_games/configs/atari/ppo_breakout.yaml --track
python runner.py --train --file rl_games/configs/atari/ppo_breakout.yaml --wandb-project-name rl-games-special-test --track
python runner.py --train --file rl_games/configs/atari/ppo_breakout.yaml --wandb-project-name rl-games-special-test --wandb-entity openrlbenchmark --track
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

## Multi GPU

We use `torchrun` to orchestrate any multi-gpu runs.

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 runner.py --train --file rl_games/configs/ppo_cartpole.yaml
```

SAC trains data-parallel as well (`multi_gpu: True`): each rank steps its own envs into its own replay and
the gradients are averaged every update; see the SAC options in [docs/CONFIG_PARAMS.md](docs/CONFIG_PARAMS.md).

## Triton Kernels

When [Triton](https://github.com/triton-lang/triton) is installed, rl_games automatically uses custom Triton kernels for performance-critical operations like GAE (Generalized Advantage Estimation). This replaces the Python for-loop with a single fused GPU kernel.

Triton is enabled by default. To disable:

```bash
RLG_NO_TRITON=1 python runner.py --train --file rl_games/configs/mujoco/ant.yaml
```

Run the benchmark to see speedups on your hardware:

```bash
python benchmarks/bench_triton_gae.py
```

## Config Parameters

| Field                  | Example Value             | Default | Description                                                                                                                                                  |
| ---------------------- | ------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| seed                   | 8                         | None    | Seed for pytorch, numpy etc.                                                                                                                                 |
| algo                   |                           |         | Algorithm block.                                                                                                                                             |
| name                   | a2c_continuous            | None    | Algorithm name. Possible values are: sac, a2c_discrete, a2c_continuous                                                                                       |
| model                  |                           |         | Model block.                                                                                                                                                 |
| name                   | continuous_a2c_logstd     | None    | Possible values: continuous_a2c_logstd (Gaussian, log-std parametrization), continuous_a2c_tanh, discrete_a2c, multi_discrete_a2c, soft_actor_critic       |
| network                |                           |         | Network description.                                                                                                                                         |
| name                   | actor_critic              |         | Possible values: actor_critic or soft_actor_critic.                                                                                                          |
| separate               | False                     |         | Whether use or not separate network with same same architecture for critic. In almost all cases if you normalize value it is better to have it False         |
| space                  |                           |         | Network space                                                                                                                                                |
| continuous             |                           |         | continuous or discrete                                                                                                                                       |
| mu_activation          | None                      |         | Activation for mu. In almost all cases None works the best, but we may try tanh.                                                                             |
| sigma_activation       | None                      |         | Activation for sigma. Will be threated as log(sigma) or sigma depending on model.                                                                            |
| mu_init                |                           |         | Initializer for mu.                                                                                                                                          |
| name                   | default                   |         |                                                                                                                                                              |
| sigma_init             |                           |         | Initializer for sigma. if you are using logstd model good value is 0.                                                                                        |
| name                   | const_initializer         |         |                                                                                                                                                              |
| val                    | 0                         |         |                                                                                                                                                              |
| fixed_sigma            | True                      |         | If true then sigma vector doesn't depend on input.                                                                                                           |
| cnn                    |                           |         | Convolution block.                                                                                                                                           |
| type                   | conv2d                    |         | Type: right now two types supported: conv2d or conv1d                                                                                                        |
| activation             | elu                       |         | activation between conv layers.                                                                                                                              |
| initializer            |                           |         | Initialier. I took some names from the tensorflow.                                                                                                           |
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
| normalize_advantage    | True                      | True    | Normalize Advantage.                                                                                                                                         |
| gamma                  | 0.995                     |         | Reward Discount                                                                                                                                              |
| tau                    | 0.95                      |         | Lambda for GAE. Called tau by mistake long time ago because lambda is keyword in python :(                                                                   |
| learning_rate          | 3e-4                      |         | Learning rate.                                                                                                                                               |
| name                   | walker                    |         | Name which will be used in tensorboard.                                                                                                                      |
| save_best_after        | 10                        |         | How many epochs to wait before start saving checkpoint with best score.                                                                                      |
| score_to_win           | 300                       |         | If score is >=value then this value training will stop.                                                                                                      |
| grad_norm              | 1.5                       |         | Grad norm. Applied if truncate_grads is True. Good value is in (1.0, 10.0)                                                                                   |
| entropy_coef           | 0                         |         | Entropy coefficient. Good value for continuous space is 0. For discrete is 0.02                                                                              |
| truncate_grads         | True                      |         | Apply truncate grads or not. It stabilizes training.                                                                                                         |
| env_name               | BipedalWalker-v3          |         | Envinronment name.                                                                                                                                           |
| e_clip                 | 0.2                       |         | clip parameter for ppo loss.                                                                                                                                 |
| clip_value             | False                     |         | Apply clip to the value loss. If you are using normalize_value you don't need it.                                                                            |
| num_actors             | 16                        |         | Number of running actors/environments.                                                                                                                       |
| horizon_length         | 4096                      |         | Horizon length per each actor. Total number of steps will be num_actors*horizon_length * num_agents (if env is not MA num_agents==1).                        |
| minibatch_size         | 8192                      |         | Minibatch size. Total number number of steps must be divisible by minibatch size.                                                                            |
| minibatch_size_per_env | 8                         |         | Minibatch size per env. If specified will overwrite total number number the default minibatch size with minibatch_size_per_env * nume_envs value.            |
| mini_epochs            | 4                         |         | Number of miniepochs. Good value is in [1,10]                                                                                                                |
| critic_coef            | 2                         |         | Critic coef. by default critic_loss = critic_coef * 1/2 * MSE.                                                                                               |
| lr_schedule            | adaptive                  | None    | Scheduler type. Could be None, linear or adaptive. Adaptive is the best for continuous control tasks. Learning rate is changed changed every miniepoch       |
| kl_threshold           | 0.008                     |         | KL threshould for adaptive schedule. if KL < kl_threshold/2 lr = lr * 1.5 and opposite.                                                                      |
| normalize_input        | True                      |         | Standardize inputs with running mean and std `(x - mean) / sqrt(var + eps)`, clamped to `[-5, 5]` (retains historical `normalize_*` name).                   |
| bounds_loss_coef       | 0.0                       |         | Coefficient to the auxiary loss for continuous space.                                                                                                        |
| max_epochs             | 10000                     |         | Maximum number of epochs to run.                                                                                                                             |
| max_frames             | 5000000                   |         | Maximum number of frames (env steps) to run. `1e7` works too.                                                                                                            |
| normalize_value        | True                      |         | Standardize value targets with running mean and std `(x - mean) / sqrt(var + eps)`, clamped to `[-5, 5]` (retains historical `normalize_*` name).            |
| use_diagnostics        | True                      |         | Adds more information into the tensorboard.                                                                                                                  |
| value_bootstrap        | True                      |         | Bootstraping value when episode is finished. Very useful for different locomotion envs.                                                                      |
| bound_loss_type        | regularisation            | None    | Adds aux loss for continuous case. 'regularisation' is the sum of sqaured actions. 'bound' is the sum of actions higher than 1.1.                            |
| bounds_loss_coef       | 0.0005                    | 0       | Regularisation coefficient                                                                                                                                   |
| use_smooth_clamp       | False                     |         | Use smooth clamp instead of regular for cliping                                                                                                              |
| zero_rnn_on_done       | False                     | True    | If False RNN internal state is not reset (set to 0) when an environment is rest. Could improve training in some cases, for example when domain randomization is on |
| player                 |                           |         | Player configuration block.                                                                                                                                  |
| render                 | True                      | False   | Draw the env in a window. A Gymnasium env needs `render_mode: human` in `player.env_config`                                                                  |
| deterministic          | True                      | True    | Use deterministic policy ( argmax or mu) or stochastic.                                                                                                      |
| use_vecenv             | True                      | auto    | Use vecenv to create environment for player. Auto: True when the env is registered without an env_creator (envpool, pufferlib, plain gymnasium entries, config-registered `vecenv_type` envs); False for creator-based and unregistered names, so a subclass `create_env()` override runs |
| games_num              | 200                       |         | Number of games to run in the player mode.                                                                                                                   |
| env_config             |                           |         | Env configuration block. It goes directly to the environment. This example was take for my atari wrapper.                                                    |
| skip                   | 4                         |         | Number of frames to skip                                                                                                                                     |
| name                   | BreakoutNoFrameskip-v4    |         | The exact name of an (atari) gym env. An example, depends on the training env this parameters can be different.                                                                   |
| evaluation             | True                      | False   | Enables the evaluation feature for inferencing while training. |
| update_checkpoint_freq | 100                       | 100     | Frequency in number of steps to look for new checkpoints. |
| dir_to_monitor         |                           |         | Directory to search for checkpoints in during evaluation. |

## Custom network example: 
[simple test network](rl_games/envs/test_network.py)  
This network takes dictionary observation.
To register it you can add code in your __init__.py

```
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
| value_size                 | 1             | Shape of the returned rewards. Network wil support multihead value automatically.                                                                                                                        |
| concat_infos               | False         | If true, the Ray vecenv turns the list of info dicts into a dict of lists; every env must then return the same keys. Value bootstrapping does not need it: report a time limit as `truncated`. A `time_outs` in the info is ignored on a step that is `terminated`. |
| get_number_of_agents(self) | 1             | Returns number of agents in the environment                                                                                                                                                              |
| has_action_mask(self)      | False         | Returns True if environment has invalid actions mask.                                                                                                                                                    |
| get_action_mask(self)      | None          | Returns action masks if  has_action_mask is true.  Good example is [SMAC Env](rl_games/envs/smac_env.py)                                                                                            |


## Release Notes

2.0.0

* Requirements and packaging:
  * Gymnasium only: `gym`, the cule and diambra integrations and `OldGymWrapper` are removed (#335, #376). `GymnasiumVecEnv` runs Gymnasium vector envs and custom env creators, including dict observations, seeds, terminal observations and time limits (#386, #408, #409, #416). With `next_step` autoreset, the reset-only step is left out of PPO batches, the SAC replay and the player's statistics (#356, #362, #424).
  * Python 3.11 to 3.14, torch 2.11 or newer, numpy 1.26 or 2.x. torch 2.16, which removed `torch.jit.script`, is supported (#462).
  * Poetry and `setup.py` are replaced by `pyproject.toml` with uv, and `uv.lock` is committed (#343, #355).
  * EnvPool 1.2.6 on Python 3.12 and newer, 1.2.5 on Python 3.11 (#351, #375).
* Changed defaults and behaviour. Check these before comparing runs with 1.6.x:
  * `torch_compile` is off by default; it was on in 1.6.5 (#372).
  * Adaptive LR schedule: the default ceiling `max_lr` is 1e-3 instead of 1e-2. `min_lr` and `max_lr` are config keys (#360, #372).
  * The KL that drives the adaptive schedule is exact; the old formula's 1e-5 terms biased it at small sigma (#381).
  * `normalize_input`: the observation normalizer starts from a prior worth one PPO epoch of samples. `normalize_input_init_count: 1` gives the old start (#371).
  * The observation and value normalizers are plain modules; they were `torch.jit.script` modules. Checkpoints load unchanged. A PPO epoch is as fast or up to 3% faster, and 7 to 18% faster with `torch_compile`, which now compiles the normalizer with the model. The batch mean and variance come from one pass, so the running statistics can differ from 1.6.5 in the last float32 digit (#463).
  * `normalize_value`: the stored value predictions are normalized with the same running statistics as the returns, which shifts the `clip_value` window (#381).
  * Multi-GPU PPO averages gradients with `DistributedDataParallel` (`multi_gpu_grad_sync: 'flat_allreduce'` keeps the old path) and synchronizes the running normalization statistics across ranks (`multi_gpu_sync_stats`, on by default) (#363, #369).
  * A state-dependent sigma head (`fixed_sigma: false`) with `sigma_init: const_initializer` starts from a uniform std: the initial value goes to the bias, not to the weights (#360).
  * `seed: 0` seeds the run; it was treated as no seed (#367).
  * Restoring a PPO checkpoint (`--checkpoint`, a PBT restart): the adaptive learning rate continues from the checkpoint, and `weight_decay` comes from the config. 1.6.5 started the adaptive learning rate over from the config's `learning_rate` and kept the checkpoint's `weight_decay`. A changed `learning_rate` or `entropy_coef` scales the checkpoint's scheduled value, and rank 0 prints the values a changed config gave the learner; see [docs/CONFIG_PARAMS.md](docs/CONFIG_PARAMS.md#hyperparameters-when-a-checkpoint-is-restored) (#367, #382).
  * Atari through EnvPool with `has_lives: True`: `scores/mean` counts a game the time limit ends as a game of its own. Before, its points were added to the next game's score. Configs with `has_lives: False` are not affected; see [docs/ENVPOOL.md](docs/ENVPOOL.md) (#382).
  * `RayVecEnv` with `concat_infos=False` returns one merged info dict, so `value_bootstrap` applies to Ray envs (#356).
  * SAC: the observation normalizer updates once per env frame, `log_prob` includes the action-scale Jacobian, and `utd_ratio` sets the updates per env frame (`num_updates_per_step` is still read). SAC curves differ from 1.6.5 (#356).
  * SAC resumed from a checkpoint without a replay buffer (the default) collects the warm-up length with the restored policy before its first update. Before, updates started on the first stored step, because the warm-up is keyed on the restored epoch. `resume_refill_frames` sets the length; `0` gives the old behaviour (#459).
  * The `continuous_a2c` model and the `rnd_curiosity` network are removed; neither could be built (#377).
* New:
  * Population Based Training in the core library, `rl_games.common.pbt`: the DexPBT and threshold replacement rules, restarts in place, through a supervisor or in the running process, and members on several GPUs. `examples/pbt` is a runnable CartPole population; see [docs/PBT.md](docs/PBT.md) (#359, #382).
  * PBT with SAC members on one rank: SAC calls the observer's hooks, its checkpoints carry the PBT state, `actor_lr`, `critic_lr`, `alpha_lr` and `critic_tau` change in the running learner, and a transfer in process keeps the member's replay buffer; see [docs/PBT.md](docs/PBT.md#sac-members) (#456, #460).
  * MJLab support, with configs and results for Unitree Go1 and G1, WujiHand and MicroDuck, and live viewer play with runtime commands; see [docs/MJLAB.md](docs/MJLAB.md) (#347, #360, #372, #381).
  * Apple Silicon: training on MPS with `device: mps` (#351).
  * Triton kernel for GAE, used when Triton is installed; `RLG_NO_TRITON=1` turns it off (#346, #358).
  * SAC: multi-GPU data-parallel training (`multi_gpu: True`), FlashSAC options, CUDA-graph updates (`update_cuda_graph`) and the replay buffer in checkpoints (`save_replay_buffer`) (#340, #395, #396). MuJoCo results are in [docs/SAC_BENCHMARKS.md](docs/SAC_BENCHMARKS.md).
  * PPO options: `mixed_precision: fp16` and `bf16`, `sigma_parametrization` (`exp`, `softplus`, `linear`), `min_sigma`, `max_sigma`, `logstd_bounds`, `kl_reference`, `kl_schedule_source` and `lr_multiplier`; see [docs/CONFIG_PARAMS.md](docs/CONFIG_PARAMS.md) (#360, #362, #381, #383, #422).
  * `update_cuda_graph` for continuous PPO: the gradient step is captured in a CUDA graph and replayed, with the same result. On an env that takes no time, an epoch with 8,192 to 16,384 envs is 1.1 to 1.5 times as fast, and 1.1 to 1.6 times with `torch_compile` in both runs; see [docs/CONFIG_PARAMS.md](docs/CONFIG_PARAMS.md) (#472).
  * Recurrent policies and critics: episodes that start inside a training sequence usually no longer cost one LSTM or GRU call per step. The peak GPU memory of an RNN pass grows: 1.3 to 1.8 times with 256 or 512 units, about 3 times with 64 or 128, and more when the input is wider than the RNN. If the GPU runs out of memory, use a smaller `minibatch_size`. A training forward returns no RNN states (#472).
  * `stop_fn`: a custom stop callback for training (#350).
  * `capability_manifest`: a config block stored in checkpoints and restored on load (#366).
  * `DiscretizeActions` wrapper: a Box action space as a tuple of Discrete spaces (#361).
  * MyoSuite configs on EnvPool, and `max_steps` for the player (#370).
  * A PPO checkpoint without a central value network restores into an agent that has one (#450).
* Fixes:
  * PPO: `normalize_rms_advantage` trains again (#365); action masks for multi-discrete heads of different sizes (#361); normalization of dict observations (#364); frame-based LR schedules anneal, and the ranks of a multi-GPU run keep the same learning rate (#355); a resume no longer overwrites the best checkpoint (#355); NaN from advantage normalization of a single transition and from the smoothed clip (#406, #407).
  * Recurrent training: `seq_len` is read as a fallback for `seq_length` (#367); minibatches that would split sequences are rejected (#394); the multi-agent central value keeps dones with their env and its state through bootstrap queries (#391, #405).
  * Numbers written with an exponent in YAML (`max_frames: 1e7`, `entropy_coef: 1e-3`) are read as numbers in the whole config. PyYAML gives such values as strings, and they failed with a `TypeError` that did not name the key. Text that looks like such a number becomes one too, except under the keys listed in [docs/CONFIG_PARAMS.md](docs/CONFIG_PARAMS.md#numbers-written-with-an-exponent). `max_frames`, `max_steps`, `max_epochs` and SAC's `replay_buffer_size`, `num_warmup_frames` and `resume_refill_frames` refuse a value that is not a whole number and name the key (#464, #471).
  * Shipped configs: 29 that could not train are repaired, among them Atari with `atari_gym`, CarRacing, MiniGrid images, StarCraft with stacked frames, multiwalker and the test envs. `CarRacing-v3` is a registered Ray env with 84x84x4 grayscale frames; `env_name: gymnasium` with `env_config: {env_name: CarRacing-v3}` gives the raw ones. The Connect4 and PyBullet Reacher configs, whose envs left the library, are removed, and so is the `dm_control` env name, which needed `dm2gym`; see [docs/DEEPMIND_CONTROL.md](docs/DEEPMIND_CONTROL.md) (#471).
  * `--play` with `render: True` no longer stops at the first step. To see a window, set `render_mode: human` in `player.env_config` (a copy of `env_config` with that key added) and play with `--num_actors 1`: a vector env opens one window per env (#471).
  * `runner.py --seed` works with configs that have no `env_config`, and a checkpoint written on a GPU loads on a machine without that GPU (#471).
  * Stacked frames of several agents with `flatten` (the default of `env_name: smac` and `smac_v2`) keep each agent's own observations; they mixed the agents. The stacked central-value state has the declared shape (#471).
  * Ray envs: a step that is reported as terminated never counts as a time-out, also when the env sets `time_outs` itself. Report a time limit as `truncated` (#471).
  * SAC: checkpoints save what restore reads (#355); replay buffer fixes for batches larger than the capacity, NumPy 2 and prioritized sampling (#384, #392, #393, #397); the player runs without autograd (#421).
  * Player: action masks of vector envs (#410), the `env_config` seed reaches the envs (#426), discrete action shapes (#420), balanced reward statistics (#412), evaluation checkpoints and evaluation without `dir_to_monitor` (#411, #432).
  * `RayVecEnv` with a single worker batches dict observations (#385).
  * Networks: recurrent Impala policies (#419, #423), `IdentityRNN` (#417), noisy dense layers (#400), spatial softargmax on rectangular maps (#401), `CoordConv2d` memory (#414), MLP widths with `norm_only_first_layer` (#413), two-hot targets (#404), signed transforms (#403), the bias correction of moving statistics (#402), `RunningMeanStd` on empty batches (#399).
  * Experiment sweeps visit every group (#398).

1.6.5

* Added torch.compile support with configurable modes. Provides 10-40% performance improvement. Requires torch 2.2 or newer.
  * Default mode is `reduce-overhead` for balanced compilation time and runtime performance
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


## Troubleshouting

* Some of the supported envs are not installed with setup.py, you need to manually install them
* Starting from rl-games 1.1.0 old yaml configs won't be compatible with the new version: 
    * ```steps_num``` should be changed to ```horizon_length``` amd ```lr_threshold``` to ```kl_threshold```

## Known issues

* Running a single environment with Isaac Gym can cause crash, if it happens switch to at least 2 environments simulated in parallel
    

