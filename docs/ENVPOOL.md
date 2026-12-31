# EnvPool

[EnvPool](https://github.com/sail-sg/envpool) is a high-throughput C++ vectorized environment engine. The `envpool` extra in rl_games provides drop-in support for the Atari, MuJoCo and DeepMind Control families. In [EnvPool's own benchmark](https://github.com/sail-sg/envpool#benchmark-results), its synchronous mode, the one rl_games uses, steps environments about 2 to 6 times as fast as `gym`'s subprocess vector env.

## Install

```bash
pip install -e ".[envpool]"
sudo apt-get install -y libegl1 libopengl0   # Linux: envpool needs them, and many servers do not have them
```

Requires envpool >= 1.2.6 on Python 3.12+ (1.2.6 ships cp312+ wheels only); Python 3.11 resolves the envpool 1.2.5 fallback, which is fine for Atari/MuJoCo/dm_control but has deterministic MyoSuite resets — MyoSuite training needs 1.2.6, see docs/MYOSUITE.md. The wrapper refuses MyoSuite tasks on envpool < 1.2.6 unless `env_config: allow_deterministic_resets: true` is set (warns instead).

macOS: Apple Silicon wheels are published (`macosx_11_0_arm64` since envpool 1.0.0). envpool 1.2.6 needs macOS 13+ (`macosx_13_0_arm64`, Python 3.12+); 1.2.5 needs macOS 11+ (Python 3.11–3.14). On macOS 11/12 with Python 3.12+ install `envpool==1.2.5` instead of the extra, which requires >= 1.2.6 there. No Intel (x86_64) macOS wheels at any envpool version — torch >= 2.7 ships none either.

## Quick start

```bash
# Atari
python runner.py --train --file rl_games/configs/atari/ppo_pong_envpool.yaml
python runner.py --train --file rl_games/configs/atari/ppo_breakout_envpool.yaml

# MuJoCo
python runner.py --train --file rl_games/configs/mujoco/ant_envpool.yaml
python runner.py --train --file rl_games/configs/mujoco/halfcheetah_envpool.yaml
python runner.py --train --file rl_games/configs/mujoco/hopper_envpool.yaml
python runner.py --train --file rl_games/configs/mujoco/walker2d_envpool.yaml
python runner.py --train --file rl_games/configs/mujoco/humanoid_envpool.yaml
```

To target Apple Silicon, add `device: mps` to the YAML's `config` block.

## Results — Apple Silicon (M5 Max, MPS)

Single-seed PPO runs of May 2026 on an M5 Max MacBook Pro (18-core CPU, 48 GB unified memory) with envpool 1.2.5, torch 2.12 + MPS, on the stock YAML configs from this repo as of that run (the Ant config has since moved to 128 actors / minibatch 4096, 2× the frames per epoch; its row is the pre-2.0 geometry). Charts plot mean episode reward against wall-clock minutes.

| Env | Epochs | Wall-clock | Total FPS | Best reward |
|---|---|---|---|---|
| Pong-v5 | 179 / 250 (stopped at `score_to_win: 20`) | 3.2 min | ~7.5k | 20.0 |
| Hopper-v5 | 1000 / 1000 | 2.2 min | 32.3k | 3,485 |
| Ant-v5 (pre-2.0 geometry: 64 actors, minibatch 2048) | 2000 / 2000 | 5.3 min | 27.0k | 4,429 |
| Walker2d-v5 | 1000 / 1000 | 4.6 min | 31.4k | 5,186 |
| HalfCheetah-v5 | 1000 / 1000 | 8.1 min | 34.0k | 1,688 |

### Pong-v5
![Pong MPS](pictures/envpool_mps/pong_envpool_mps.png)

### Hopper-v5
![Hopper MPS](pictures/envpool_mps/hopper_envpool_mps.png)

### Ant-v5
![Ant MPS](pictures/envpool_mps/ant_envpool_mps.png)

### Walker2d-v5
![Walker2d MPS](pictures/envpool_mps/walker2d_envpool_mps.png)

### HalfCheetah-v5
![HalfCheetah MPS](pictures/envpool_mps/halfcheetah_envpool_mps.png)

HalfCheetah's 1,688 is a poor seed: of sixteen trainings with 2.0.0 and the same 1,000 epochs (eight with each start of the observation normalizer), thirteen peak at 4,143 to 7,084 and three at 1,492 to 1,802. Train several seeds.

## Results — 2022 and 2023 (legacy, rl_games ≤ 1.6.5)

Learning curves from the docs of rl_games 1.6.x. The GPU was not recorded.

### Atari PPO

- **Pong-v5**: score 20 in ~2.7 min
- **Breakout-v5**: score 400 in ~17 min

![Pong learning curve, rl_games 1.6 or older](pictures/atari_envpool/pong_envpool.png)
![Breakout learning curve, rl_games 1.6 or older](pictures/atari_envpool/breakout_envpool.png)

### MuJoCo PPO

Runs of 3 to 17 min each.

![HalfCheetah learning curve, rl_games 1.6 or older](pictures/mujoco/mujoco_halfcheetah_envpool.png)
![Hopper learning curve, rl_games 1.6 or older](pictures/mujoco/mujoco_hopper_envpool.png)
![Walker2d learning curve, rl_games 1.6 or older](pictures/mujoco/mujoco_walker2d_envpool.png)
![Ant learning curve, rl_games 1.6 or older](pictures/mujoco/mujoco_ant_envpool.png)
![Humanoid learning curve, rl_games 1.6 or older](pictures/mujoco/mujoco_humanoid_envpool.png)

### DeepMind Control PPO

No tuning, 4000 epochs (~32M steps) for most envs; the Humanoid Run config trains for 100M steps. All of them train on `log(reward + 1)` (`log_val: True`).

| Env | Reward |
|---|---|
| Ball In Cup Catch | 938 |
| Cartpole Balance | 988 |
| Cheetah Run | 685 |
| Fish Swim | 600 |
| Hopper Stand | 557 |
| Humanoid Stand | 653 |
| Humanoid Walk | 621 |
| Humanoid Run | 200 |
| Pendulum Swingup | 706 |
| Walker Stand | 907 |
| Walker Walk | 917 |
| Walker Run | 702 |

## Notes

- Do not compare the MPS numbers with the legacy ones: other code, other machines. The legacy runs are older than `torch.compile` support and the Triton GAE kernel, and the MPS runs are older than most PPO changes of 2.0.0.
- EnvPool steps the environments on the CPU. On a workstation with an RTX PRO 6000 this took a third to half of the training time (HalfCheetah and Ant), so a faster GPU shortens only the rest.
- For Atari, envpool's native frame-stack and lives tracking are passed through via the `Envpool` wrapper — see `rl_games/envs/envpool.py`.
- Changed in 2.0.0: for Atari with `has_lives: True`, `scores/mean` counts a game the time limit ends as a game of its own. Before, its points were added to the next game's score: a game of 10 cut off by the time limit and a game of 5 were logged as one game of 15, and are now two games with mean 7.5. Curves of games that hit the time limit are not comparable across the two versions. With `has_lives: False` nothing changed: the score starts over at every `done`, in 1.6.5 and now, so those curves (`ppo_pong_envpool.yaml`, for one) stay comparable.
