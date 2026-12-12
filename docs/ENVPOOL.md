# EnvPool

[EnvPool](https://github.com/sail-sg/envpool) is a high-throughput C++ vectorized environment engine. The `envpool` extra in rl_games provides drop-in support for Atari, MuJoCo, and DeepMind Control families and typically delivers 3–4× faster environment stepping than `gym`/`gymnasium` vector wrappers.

## Install

```bash
pip install -e ".[envpool]"
```

Requires envpool >= 1.2.7 on Python 3.12+ (1.2.6+ ship cp312+ wheels only); Python 3.11 resolves the envpool 1.2.5 fallback, which is fine for Atari/MuJoCo/dm_control but has deterministic MyoSuite resets and no soccer — MyoSuite training needs 1.2.6 and dm_control soccer 1.2.7, see docs/MYOSUITE.md and docs/DMC_SOCCER_SELFPLAY.md. The wrapper refuses MyoSuite tasks on envpool < 1.2.6 unless `env_config: allow_deterministic_resets: true` is set (warns instead).

macOS: Apple Silicon wheels are published (`macosx_11_0_arm64` since envpool 1.0.0). envpool 1.2.6+ need macOS 13+ (`macosx_13_0_arm64`, Python 3.12+); 1.2.5 needs macOS 11+ (Python 3.11–3.14). On macOS 11/12 with Python 3.12+ install `envpool==1.2.5` instead of the extra, which requires >= 1.2.7 there. No Intel (x86_64) macOS wheels at any envpool version — torch >= 2.7 ships none either.

Headless Linux: `import envpool` fails with `libEGL.so.1: cannot open shared object file` until `libegl1` is installed (`apt-get install -y libegl1`). Seen on Ubuntu 24.04 with envpool 1.2.7 and 1.2.8.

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

# dm_control soccer self-play (envpool >= 1.2.7)
python runner.py --train --file rl_games/configs/dm_control/boxhead_soccer_2v2_selfplay.yaml
```

### dm_control soccer (envpool >= 1.2.7)

envpool 1.2.7 registers DeepMind Control locomotion soccer natively:
`DmcSoccerBoxhead-v1`, `DmcSoccerAnt-v1`, `DmcSoccerHumanoid-v1` (aliases
`dm_control/locomotion/soccer_boxhead` / `_ant` / `_humanoid`). These are
multi-agent: obs *and reward* are batched per player
(`num_envs * 2 * team_size` rows) while `terminated`/`truncated` stay
per-match. rl_games drives them through the self-play adapter — see
[docs/DMC_SOCCER_SELFPLAY.md](DMC_SOCCER_SELFPLAY.md) for the row contract and
the config keys.

envpool 1.2.7 also lists native `Mjlab-*` task ids (e.g.
`Mjlab-Cartpole-Balance-v0`, `Mjlab-Lift-Cube-Yam-v0`). They are not wired
into rl_games and are untested here.

To target Apple Silicon, add `device: mps` to the YAML's `config` block.

## Results — Apple Silicon (M5 Max, MPS)

Single-seed PPO runs on a 16-core M5 Max MacBook (48 GB unified memory) with envpool 1.2.5, torch 2.12 + MPS, on the stock YAML configs from this repo as of that run (the Ant config has since moved to 128 actors / minibatch 4096, 2× the frames per epoch; its row is the pre-2.0 geometry). Charts plot mean episode reward against wall-clock minutes.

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

HalfCheetah is undertrained at 1000 epochs on this seed — Hopper/Ant/Walker2d sit at or near their expected PPO bands. For HalfCheetah, raise `max_epochs` or sweep seeds.

## Results — RTX 3090 (legacy, rl_games ≤ 1.6.5)

Historical learning curves from the rl_games 1.6.x docs (originally trained on an RTX 3090).

### Atari PPO

- **Pong-v5**: 20+ score in ~2 min
- **Breakout-v3**: 400+ score in ~15 min

![Pong 3090](pictures/atari_envpool/pong_envpool.png)
![Breakout 3090](pictures/atari_envpool/breakout_envpool.png)

### MuJoCo PPO

Curves trained to convergence in roughly 5–30 min each.

![HalfCheetah 3090](pictures/mujoco/mujoco_halfcheetah_envpool.png)
![Hopper 3090](pictures/mujoco/mujoco_hopper_envpool.png)
![Walker2d 3090](pictures/mujoco/mujoco_walker2d_envpool.png)
![Ant 3090](pictures/mujoco/mujoco_ant_envpool.png)
![Humanoid 3090](pictures/mujoco/mujoco_humanoid_envpool.png)

### DeepMind Control PPO

No tuning, 4000 epochs (~32M steps) for most envs (HumanoidRun used fewer). The reward transform `log(reward + 1)` reaches the best scores fastest.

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

- The MPS and 3090 numbers above are not a head-to-head benchmark. The 3090 numbers predate `torch.compile` support and the Triton GAE kernel; the MPS numbers are on today's code. A clean comparison would require re-running this branch on a 3090.
- envpool's MuJoCo throughput is CPU-bound for the small MLP policies in these configs, which is why Apple Silicon stays competitive with discrete-GPU wall-clock despite MPS being slower than CUDA per FLOP.
- For Atari, envpool's native frame-stack and lives tracking are passed through via the `Envpool` wrapper — see `rl_games/envs/envpool.py`.
- Changed in 2.0.0: for Atari with `has_lives: True`, `scores/mean` counts a game the time limit ends as a game of its own. Before, its points were added to the next game's score: a game of 10 cut off by the time limit and a game of 5 were logged as one game of 15, and are now two games with mean 7.5. Curves of games that hit the time limit are not comparable across the two versions. With `has_lives: False` nothing changed: the score starts over at every `done`, in 1.6.5 and now, so those curves (`ppo_pong_envpool.yaml`, for one) stay comparable.
