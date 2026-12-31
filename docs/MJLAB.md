# MJLab (MuJoCo Lab)

[MJLab](https://github.com/mujocolab/mjlab) is a GPU-accelerated robotics simulation framework built on MuJoCo (via Warp). It provides vectorized environments running entirely on GPU with fast parallel physics.

## Setup

Training needs an NVIDIA GPU. Use Python 3.11 to 3.13: mjlab does not support 3.14 yet. In a clone of rl_games, in the
environment of the [quick start](../README.md#quick-start):

```bash
pip install -e ".[mujoco]" "mjlab>=1.5.3"   # one command, so that torch and MuJoCo fit mjlab
```

This is all that Go1, G1 and Lift-Cube-Yam need.

**MicroDuck** also needs the mjlab 1.6 port of its task plugin, see [MicroDuck](#microduck). The config for speed needs
the branch `speed-lane` of that port: run `git checkout speed-lane` in its folder.

**WujiHand** comes from a separate package that adds its tasks to mjlab. The results below are from its June 2026
version, commit `4e438c0`. That version needs mjlab 1.5, which does not run with torch 2.16, so give it an environment
of its own. From the rl_games folder:
```bash
git clone https://github.com/wuji-technology/wuji-mjlab
git -C wuji-mjlab checkout 4e438c0
uv venv --python 3.12 --seed .venv-wuji
source .venv-wuji/bin/activate
pip install -e ".[mujoco]" -e wuji-mjlab "mjlab==1.5.3" "torch<2.16" "mjviser<0.0.17"
```

## How to run

```bash
python runner.py --train --file rl_games/configs/mjlab/ppo_go1_velocity.yaml
```

| Task | Config in `rl_games/configs/mjlab/` | Envs | Horizon | Epochs |
|------|--------|------|---------|--------|
| Go1 walks on flat ground ([results](#go1-and-g1-flat-velocity)) | `ppo_go1_velocity.yaml` | 4096 | 24 | 5000 |
| G1 humanoid walks on flat ground ([results](#go1-and-g1-flat-velocity)) | `ppo_g1_velocity.yaml` | 4096 | 24 | 5000 |
| MicroDuck walks on flat ground ([results](#microduck-flat-velocity)) | `ppo_microduck_velocity.yaml` | 4096 | 24 | 4000 |
| MicroDuck, trained for speed ([results](#microduck-flat-velocity)) | `ppo_microduck_speed_lane.yaml` | 16384 | 24 | 2000 |
| A Yam robot arm lifts a cube ([results](#lift-cube-yam)) | `ppo_lift_cube_yam.yaml` | 4096 | 24 | 5000 |
| WujiHand turns a cube in the hand ([results](#wujihand-in-hand-cube-reorientation)) | `ppo_wujihand_reorient.yaml` | 8192 | 40 | 5000 |

One epoch is one iteration in the results below: every environment makes `Horizon` steps, then PPO updates the networks
with them. The config key is `max_epochs`.

## Live viewer play

Watch a trained policy in mjlab's own viewers:

```bash
# Go1 (for G1 write g1 and G1 in place of go1 and Go1)
python -m rl_games.envs.mjlab_play \
    --file rl_games/configs/mjlab/ppo_go1_velocity.yaml \
    --checkpoint $(ls -t runs/MJLab_Go1_Velocity_*/nn/MJLab_Go1_Velocity.pth | head -1)

# MicroDuck
python -m rl_games.envs.mjlab_play \
    --file rl_games/configs/mjlab/ppo_microduck_velocity.yaml \
    --checkpoint $(ls -t runs/MJLab_MicroDuck_Velocity_*/nn/MJLab_MicroDuck_Velocity.pth | head -1)
```

`--viewer auto`, the default, opens the native MuJoCo window if there is a display (`DISPLAY` or `WAYLAND_DISPLAY`).
Otherwise it starts mjlab's browser viewer and prints its address. `--viewer viser` always takes the browser viewer.
Other flags: `--task` (another task id than in the config), `--num-envs` (number of robots, default 4), `--stochastic`
(play with the exploration noise), `--device`.

The viewer loads the play variant of the task. On Go1 and G1 an episode then ends only when a robot falls, the
observations have no noise and nothing pushes the robots. MicroDuck's play variant keeps the 20 s episodes and the
noise, and pushes more often.

**Commands in the browser.** On Go1 and G1 each robot gets a new random command every 3 to 8 s. The commands go up to
2 m/s, twice as fast as in the training of the shipped configs, so a robot may lag behind or stop. To steer the selected
robot yourself, open `Controls`, `Commands`, `Twist`, tick `Enable` and move the sliders.

**Commands in the native window.** The numeric keypad sets the command of all robots at once. It starts at zero, so the
robots stand until you press a key. Without a numeric keypad use `--viewer viser`.

| Key | Action |
|-----|--------|
| `KP 8` / `KP 2` | forward velocity +/- 0.1 m/s |
| `KP 4` / `KP 6` | yaw rate +/- 0.1 rad/s (left / right) |
| `KP 7` / `KP 9` | lateral velocity +/- 0.1 m/s (left / right) |
| `KP 0` | zero the command |
| `Space`, `Enter` | pause / reset (viewer built-ins) |

The commands sit on the numeric keypad because both layers underneath bind
the letters. mjlab's native viewer reserves `Space` (pause), `Enter`
(reset), `-`/`=` (speed), `,`/`.` (previous / next env), `A` (show all
envs), `P` (plots), `R` (debug visualization) and `→` (single step while
paused), and forwards every key to the command hook *after* its own
binding; the MuJoCo window toggles a visualization or render flag on every
letter (`W` wireframe, `S` shadows, `D` static bodies, ...). The keypad is
free in both layers.

`Enter` resets the env and the policy together
(`PolicyAdapter.reset` zeroes RNN hidden states). Env-internal per-env
resets (a fall; MicroDuck's 20 s truncation) and viser's per-env GUI reset
hand the policy observations only, so an RNN policy carries stale hidden
state across those and recovers over a few steps.

`runner.py --play` plays a policy without a window and without exploration noise, in the training variant of the task.
Whenever episodes end, it prints their mean reward and length. Stop it with Ctrl+C:

```bash
python runner.py --play --file rl_games/configs/mjlab/ppo_go1_velocity.yaml --num_actors 64 \
    --checkpoint $(ls -t runs/MJLab_Go1_Velocity_*/nn/MJLab_Go1_Velocity.pth | head -1)
```

With this block under `params:` in the config it plays the play variant instead, here MicroDuck's. The block replaces the
training's `env_config` as a whole, so it repeats `task_name` and `device`. The run's `seed` is still passed on. Do not
use it for Go1 and G1: their play variants have no time limit, so only robots that fall would be counted.

```yaml
config:
  player:
    env_config:
      task_name: Mjlab-Velocity-Flat-MicroDuck
      device: cuda
      play: true
```

## MicroDuck

[MicroDuck](https://github.com/pollen-robotics/microduck_rl) is Pollen
Robotics' open-source biped, about 25 cm tall.
`rl_games/configs/mjlab/ppo_microduck_velocity.yaml` is the default MicroDuck
velocity config: asymmetric actor-critic (actor obs 61, privileged critic
obs 76 on the `critic` obs group), 4096 envs, 50 Hz control. Episodes are
20 s and end in truncation, so `value_bootstrap: true` is essential.

**Port:** upstream `microduck_rl` pins mjlab 1.3; the mjlab-1.6 port lives in
[ViktorM/microduck_rl](https://github.com/ViktorM/microduck_rl), branch `rl-games` (the default),
with upstream's `develop` of 14 September 2026 merged, the ball-walk task, an rl_games ONNX exporter in the robot
runtime's contract and a training / play / export / deploy guide in its README. Install, in a
Python 3.12 venv: `torch==2.13.0` from the cu130 index, `mjlab==1.6.0` with `mjviser<0.0.17`, the actuator model
`git+https://github.com/Rhoban/bam.git@57d13ead53206a6bf0db3d66f86506ae8c2ce01a`, the fork
(`pip install -e .`), then rl_games; after that `Mjlab-*-MicroDuck` task names resolve here.

## Results

### Go1 and G1 Flat Velocity

| Go1 | G1 |
|---|---|
| ![Go1 follows three velocity commands](pictures/mjlab/go1_velocity.gif) | ![G1 follows the same three commands](pictures/mjlab/g1_velocity.gif) |

Both robots get the same commands: 1.0 m/s forward, 0.8 m/s with a 0.5 rad/s turn, 0.5 m/s sideways. The policies are
those of seed 1 after the 5000 iterations of the shipped configs, played without exploration noise.

**Both configs end level with mjlab's own trainer, the PPO of the rsl-rl library. On G1 rl_games learns to walk earlier: after 1000 iterations its policies earn 94.9 per episode, those of mjlab's trainer 88.6.**

![Training reward of Go1 and G1 over the training time, rl_games and mjlab's own trainer](pictures/mjlab/locomotion_comparison.png)

Return per episode without exploration noise:

| Iterations | Go1, rl_games | Go1, mjlab's trainer | G1, rl_games | G1, mjlab's trainer |
|---|---|---|---|---|
| 1000 | 102.6 | 102.8 | 94.9 | 88.6 |
| 2000 | 103.5 | 103.5 | 98.5 | 97.9 |
| 3000 | 103.8 | 103.9 | 99.6 | 99.2 |
| 5000 | 104.1 | 104.2 | 100.5 | 100.3 |

Each number is the mean of three trainings (Go1) or two (G1). Every policy played one episode of 20 s with 1024 robots
in the training task of mjlab 1.6.0, all with the same random seed.

At the pace of a training that has one RTX PRO 6000 to itself (0.38 s per iteration on Go1, 0.46 s on G1), the 5000
iterations take 31 min on Go1 and 38 min on G1, with either trainer. The time axis of the picture uses this pace.
mjlab's own budgets are longer: 10,000 iterations for Go1 and 30,000 for G1. After iteration 5000 the task gives faster
commands, and this comparison does not cover that part.

Speeds that the policies of rl_games reach after 5000 iterations (mean of the trainings, 48 robots per command for 10 s
each, no falls):

| Command | Go1 | G1 |
|---|---|---|
| 1.0 m/s forward | 0.93 m/s | 0.96 m/s |
| 0.5 m/s forward | 0.46 m/s | 0.46 m/s |
| 1.0 m/s backward | 0.93 m/s | 0.95 m/s |
| 0.5 m/s sideways | 0.43 m/s | 0.45 m/s |
| turn at 0.5 rad/s | 0.45 rad/s | 0.37 rad/s |
| 1.0 m/s forward with a turn at 0.5 rad/s | 0.94 m/s with 0.48 rad/s | 0.96 m/s with 0.46 rad/s |

**Recipe of both configs**

- A separate value network, as large as the policy, trained with 5 mini-epochs (`central_value_config`). It is used in
  training only, so it may see more than the policy: mjlab's `critic` observations have no noise and add the height,
  air time, contacts and contact forces of the feet.
- `clip_actions: false`. mjlab scales the actions itself and does not limit them to [-1, 1]. Set this for your own mjlab
  tasks as well. With rl_games' default clamp the entropy bonus drives the noise up without limit.
- `entropy_coef: 0.01` with `sigma_parametrization: linear`, starting at a standard deviation of 1.0. This entropy bonus
  keeps the exploration noise from fading: it settles at 0.21 on Go1 and 0.34 on G1, as in mjlab's trainer. Keep `linear`
  with it: with the default, `exp`, the noise can grow without limit, see
  [`sigma_parametrization`](CONFIG_PARAMS.md#sigma_parametrization). The bonus does not suit every task: WujiHand and
  MicroDuck train without it.
- `kl_threshold: 0.01`, `max_lr: 1.0e-3` and a learning rate of 0.001 for the central value network. Before, these were
  0.016, 1.0e-2 and 0.0005.

What each change brings, as the return after 1000 iterations. "Clamped" means `clip_actions: true`, the "bonus" is the
third point above, the "learning rates" are the fourth. The number of trainings is in brackets:

| Settings | Go1 | G1 |
|---|---|---|
| Clamped, no bonus, old learning rates (the first version of both configs) | 89.4 (5) | 66.9 (2) |
| Clamped, bonus, new learning rates | 69.3 (1) | 10.1 (1) |
| Not clamped, no bonus, old learning rates | 88.1 (1) | 80.3 (1) |
| Not clamped, no bonus, new learning rates | 101.0 (1) | 86.3 (1) |
| Not clamped, bonus, old learning rates | 102.6 (1) | 95.5 (1) |
| Not clamped, bonus, new learning rates (the shipped configs) | 102.6 (3) | 94.9 (2) |

With unclamped actions the bonus brings the most in these first 1000 iterations. The other two changes also bring most
of the gain without it, but later: 102.9 on Go1 and 98.2 on G1 after 5000 iterations (one training each).

**Judge a policy by the speeds it reaches, not by its training reward.** The training reward includes the exploration
noise, so a policy with less noise shows a higher reward for the same gait. Trained without the bonus, G1 ended at a
training reward of 95, and with the shipped config at 69. Played without noise the order is the other way round: 98
and 100. The two trainings with the first version of the G1 config ended at 72 and 68.5, about where the shipped config
ends, and their policies stood still when they were told to walk forward at 1.0 m/s.

**Faster commands.** The task makes its commands faster in three stages: up to 1 m/s from the start, up to 2 m/s after
iteration 5000 and up to 3 m/s after iteration 10,000. The shipped configs stop at iteration 5000, so they train with
commands up to 1 m/s. For more speed raise `max_epochs`. `velocity_stage_steps` in `env_config` moves the stages. It
lists their starts in steps of one environment, 24 per iteration: with `[0, 60000, 120000]` the 2 m/s stage starts after
iteration 2500 and the 3 m/s stage after iteration 5000.

After such a training play the last checkpoint:
`--checkpoint $(ls -t runs/MJLab_Go1_Velocity_*/nn/last_*.pth | head -1)`. `MJLab_Go1_Velocity.pth` holds the policy with
the highest training reward. The reward falls when the commands get faster, so that policy may never have trained with
the fast ones.

### Go1 Rough Velocity

With 1024 environments the central value network lifts the training reward on rough
terrain from about 45 to about 60 (one run each; these two configs are not shipped).

![Go1 Rough Velocity](pictures/mjlab/go1_rough_training.png)

### Lift-Cube-Yam

After 491M frames the policy brings the cube to the target reliably. In a test without exploration noise
(88 robots, 20 s each) the target moved every 8 to 12 s, and the robot brought the cube within 5 cm of all
176 targets that stayed for at least 8 s, typically after 1.1 s. The config has an asymmetric central-value
critic on the env's privileged observations, value normalization and an adaptive learning rate.

### WujiHand In-Hand Cube Reorientation

In-hand reorientation to uniformly sampled SO(3) goals with switch-on-success,
trained on the unmodified wuji-mjlab task of June 2026 (commit `4e438c0`; reward
design, DR and success protocol exactly as released). Same-machine comparison (one
RTX PRO 6000 per run, all within one week of September 2026) against the vendored
rsl-rl fork that shipped with it,
identical single-GPU data budget (8192 envs × 40 steps, 5000 iterations,
1.64B frames). The 2-GPU run processes twice as many frames.
Score: goal reaches per episode (training metric, 50-iteration EMA). The raw
action smoothness is reported next to it because a policy can keep scoring
while its actions become unusable (see the stability notes below); the
reference's step-to-step action change is 0.39.

| Trainer | Goal reaches per episode at iteration 5000 | Time to the reference's final score (16.9) | Action change per step |
|---------|-------------------------------|-------------------------------------|----------------------|
| wuji-mjlab rsl-rl fork (published recipe, actor 512/256/128) | 16.9 | 2.14 h | 0.39 |
| wuji-mjlab rsl-rl fork at rl_games' network widths | 17.35 | 2.22 h | 0.40 |
| rl_games `ppo_wujihand_reorient.yaml` (step-KL adaptive rate), seeds 42 / 7 / 123 | **20.1 / 19.1 / 19.5** | **1.30 / 1.44 / 1.40 h** | 0.37 |
| rl_games, same recipe with a fixed rate of 1e-4 | 19.6 / 18.9 / 18.9 | 1.38 / 1.44 / 1.54 h | 0.37 |
| rl_games, same recipe with the legacy reference-KL scheduler (band 5e-5..2e-4, target 0.01) | 18.8 / 18.2 / 18.9 | 1.56 / 1.86 / 1.60 h | 0.37 |
| rl_games, legacy scheduler, at the reference's network widths | 16.7 | — | 0.36 |
| rl_games `ppo_wujihand_reorient.yaml` on 2 GPUs (2× frames per iteration) | **21.1** | **1.02 h** | 0.36 |
| rl_games, legacy scheduler, on 2 GPUs | 20.6 | 1.27 h | 0.36 |

The three full-width single-GPU rl_games rows each have three seeds
(42 / 7 / 123); the other rows each report one run. In the rl_games runs the
updates used bf16. The shipped config uses TF32, the default of 2.0.0, and the
recipe has not been measured again with it. `mixed_precision: bf16` comes closest
to these runs, but in 2.0.0 it also covers the rollouts. In no run did the policy
collapse in the way that the stability notes below describe. The width comparisons
help assess the recipes, but do not isolate the trainer: exploration, normalization
and minibatch geometry also differ, and the smaller rl_games network used the
legacy scheduler. The shipped
recipe reaches the published reference's final training score in 33–39% less wall
time on this machine; equal frames do not imply equal optimizer steps or
compute cost.

The scores above contain each trainer's exploration noise. The last policies were
therefore also played without it, by 2048 hands for one episode of 50 s, with the
same seed, so the same start states and first goals, for every policy:

| Policy | Goal reaches without noise | With noise | Cube dropped, without / with noise |
|---|---|---|---|
| wuji-mjlab rsl-rl fork (published recipe) | 18.1 | 16.9 | 3% / 6% |
| wuji-mjlab rsl-rl fork at rl_games' network widths | 18.4 | 17.3 | 4% / 6% |
| rl_games `ppo_wujihand_reorient.yaml`, seeds 42 / 7 / 123 | **21.6 / 20.6 / 21.3** | 20.1 / 19.2 / 19.5 | 4–5% / 5–8% |
| rl_games `ppo_wujihand_reorient.yaml` on 2 GPUs (2× frames) | **22.7** | 21.2 | 3% / 4% |

![WujiHand Reorient comparison](pictures/mjlab/wuji_reorient_comparison.png)

Recipe notes (all in the config): asymmetric central-value critic on the env's
privileged `critic` obs group (16384 × 4 mini-epochs), value normalization on,
truncation `value_bootstrap` on, minibatch 16384, a **global exploration std**
(`fixed_sigma: true`, `sigma_parametrization: softplus`, `min_sigma: 0.2`)
with `entropy_coef: 0`, and a **step-KL adaptive learning rate**
(`kl_schedule_source: optimizer_step`, `schedule_type: standard`,
`kl_threshold: 0.002`, band 5e-5..2e-4, factor 1.5).

The scheduler choice is the result of a controlled comparison on this task
(same seeds, same budget). The legacy scheduler reads a KL measured before the
optimizer step against a stored policy; early in training that number is
mostly drift accumulated over the pass plus observation-normaliser movement,
not the step it is about to take, so it brakes to its floor for the first
~800 iterations and takes off later (18.2–18.9). The shipped scheduler reads
KL(after step || before step) on the same minibatch, averaged over a
mini-epoch, with the target calibrated on the fixed-rate run's step KL
(0.002 before takeoff, 0.003 after). On every seed it ran at ~1.3e-4
before takeoff and 8.9e-5 after (seed 42 stepped down once more, to
5.9e-5, after iteration 4,606), which matches the recipe's own rate
response (fixed 5e-5 / 1e-4 / 1.5e-4 / 2e-4 on seed 42: 18.5 / 19.9 / 19.2 /
16.8 reaches): headroom above 1e-4 early, none late. Two variants to avoid:
per-minibatch stepping on the step-KL signal ratchets the rate to the floor on
tail events (19.3 on seed 42), and recalibrating the legacy scheduler's
target to 0.02 only reaches parity with the fixed rate (19.4–19.5).
The paired gain over the fixed rate on the three development seeds is
+0.5 / +0.2 / +0.6 reaches (mean +0.4; a 95% interval on three seeds spans
−0.1 to +1.0), and a fourth fixed run on seed 42, with the step-KL
measurement enabled, scored 19.9 and reached the reference's score in
1.23 h, ahead of the scheduler's 1.30 h on that seed. The sign is consistent
and the mechanism is understood; a comparison on fresh seeds is the next step.

**Stability notes.** With a state-dependent std (`fixed_sigma: false`) this
task can collapse thousands of iterations into training: on rare states the
std head extrapolates to values of 40–200 while the batch mean stays at 0.2,
the task's penalty on the raw (unclamped) action explodes, and the policy
does not recover. Batch averages such as entropy and mean KL do not show it,
and an adaptive learning rate cannot act on a tail of states. Two settings
remove it, each verified on three seeds: a global std (the setting Shadow
Hand and DeXtreme trained with; the recipe above) or a ceiling on the
state-dependent std (`max_sigma: 1.0`, 17.6–18.6 reaches with the adaptive
band; 18.8–19.1 with the fixed rate, two seeds). Do not clip
actions in the trainer while using a state-dependent std here (the task's
penalty then no longer restrains the std head), do not add an entropy bonus
to a global std here (the noise can grow without limit in runs of more than a billion
frames, seen in fp32 and in bf16), and read every score together with a smoothness
metric. `use_diagnostics: true` logs the batch-max std per mini-epoch
(`diagnostics/policy/sigma_max/<mini_epoch>`), which shows the tail long before a collapse.
Global std and entropy zero changed together, so their individual effects are not isolated. `CONFIG_PARAMS.md` documents `max_sigma`, `kl_reference`, `kl_schedule_source` and the diagnostics.

### MicroDuck Flat Velocity

`ppo_microduck_velocity.yaml` uses the env, the reward terms and the 4096 × 24 geometry of Pollen's
rsl-rl recipe. The two trainers reach the same level:

| Return of 20 s, 256 robots | rl_games | rsl-rl reference (1 run) |
|---|---|---|
| Played without exploration noise | 153.3 (3 seeds: 153.9 / 153.1 / 152.8) | 154.6 |
| Played with the noise of its own training | 150.6 (1 seed) | 123.9 |

All policies got the same start states, commands, pushes and robot masses. rl_games trained for 4,000 epochs,
the reference for 5,000 iterations; after 4,000 iterations the reference reaches 153.6 without exploration
noise. The second row is what the training curves show: they end near 148 for rl_games and near 120 for the
reference. The reference explores with about four times as much noise, so do not compare the two trainers by
their training curves.

![MicroDuck, forward under a 0.4 m/s command](pictures/mjlab/microduck_forward.gif)

The clip plays a seed-17 policy under a pinned 0.4 m/s forward command, with the commanded and the
measured body-frame velocity on the frame. Under a 0.4 m/s command the policy walks at 0.26 m/s, and
Pollen's released policy at 0.19 m/s in the same simulator.

**Recipe.** Pollen's geometry and reward terms, plus `entropy_coef: 0`, `max_lr: 1e-3`,
`clip_actions: false` (the actions are joint targets in radians around the default pose, and the task does
not clamp them) and `normalize_value: true`.

**Speed lane.** `rl_games/configs/mjlab/ppo_microduck_speed_lane.yaml` trains the same robot on a variant of
the task in our fork of `microduck_rl` ([ViktorM/microduck_rl](https://github.com/ViktorM/microduck_rl),
branch `speed-lane`): a forward-command curriculum that raises the cap by 0.1 m/s whenever the tracking
error at the current cap drops below 0.15 m/s and draws fast commands more often, an action-rate penalty
that grows with the cap to at most half of the velocity task's final weight, a touchdown-stride gait term,
and a mirror-consistency loss on the policy (`symmetry_loss`), with 16,384 environments for 2,000 epochs
(about 45 minutes). It walks at **0.39 m/s** under a 0.8 to 1.0 m/s command with no falls. Pollen's
released policy, trained for commands up to 0.4 m/s, reaches 0.33 m/s under a 0.8 m/s command (64 robots
for 10 s each, no pushes). Both walk slower than commanded.

![MicroDuck, speed lane](pictures/mjlab/microduck_speed.gif)

## Notebooks

- `notebooks/mjlab_training.ipynb` — end-to-end at notebook scale: Go1 velocity training
  (8192 envs, 1000 epochs, ~17 min on an RTX 4090), training curve, then rendering of the
  trained policy and a commanded-vs-achieved velocity probe (the notebook-scale walker
  achieves ~0.9 m/s at commanded 1.0; undertrained or under-diversified policies probe ~0).
  Env count A/B'd back-to-back on an RTX 4090 (minibatch 16384, 1000 epochs): 8192 envs
  reach 95.2 final reward in 17.1 min vs 4096's 88.8 in 11.8 min — same reward-per-frame
  curve, 2× data; throughput scales (200k vs 145k total FPS) and VRAM is no constraint
  (1.7 GiB peak — MJLab is compute-bound, not memory-bound).
- `notebooks/mjlab_training_colab.ipynb` — the same pipeline for Colab: installs rl_games
  from git (`master`) and mjlab from PyPI, auto-scales env count by GPU VRAM
  (8192 envs on ≥20 GiB runtimes, 4096 below).

**Rendering design — record-then-replay (2026-08-03):** the notebooks never render
from the simulation process. The rollout process (warp/CUDA, zero GL) dumps the
compiled `MjModel` plus per-frame `qpos`; a second process (plain `mujoco` +
EGL, zero warp) replays the states through `mujoco.Renderer` with a tracked
camera. Reason: on some cloud driver stacks (observed: Colab G4, sm_120,
driver 13.0) creating an EGL context in a process where the full mjlab env
holds CUDA segfaults — and with the GL context created first, it deadlocks
instead. Context-creation-order probes alone pass; the fault needs the full
env in-process, so the only robust fix is not sharing the process at all.
Both phases run as subprocesses of the notebook kernel: a native fault
surfaces as an exit code, never a kernel crash. (The step-by-step diagnostic
notebook that isolated this is in git history — removed once the fix was
confirmed on a Colab G4 runtime, 2026-08-03.)

**Versioning (updated 2026-08-02):** do not hand-pin `warp-lang`/`mujoco-warp` —
install `mjlab>=1.5.3` and let it resolve its own pair (warp 1.15.0 +
mujoco-warp 3.10.0.3 as of this writing). History: mjlab 1.5.0 with warp 1.15 /
mujoco-warp 3.10.0.2 crashed env resets (fixed in 3.10.0.3). The segfault on Colab's
G4 tier (Blackwell, sm_120) had another cause and also came with warp 1.15; see the
rendering design above.
