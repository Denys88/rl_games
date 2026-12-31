# SAC Benchmarks (MuJoCo)

Soft Actor-Critic results in rl_games on standard MuJoCo continuous-control tasks,
trained with [envpool](ENVPOOL.md) at 32 parallel environments. Numbers are the mean
of the last 10 logged training-reward points (`rewards/step`); each cell is the mean ± std
over **3 seeds** at **1M environment frames**, against the scores of one open-source
single-environment SAC (named below the table).

Configs: `rl_games/configs/mujoco/sac_*_envpool.yaml` (requires the envpool extra:
`pip install -e ".[mujoco,envpool]"`). Reproduce a single run with

```bash
python runner.py --train --file rl_games/configs/mujoco/sac_ant_envpool.yaml --seed 7
```

Setup: seeds 7 / 17 / 27; envpool 1.2.5 with its built-in MuJoCo 3.6.0, Python 3.11. The shipped Ant
and Humanoid configs set `use_contact_force: False` under `env_config`, as the runs in
the table below did (see Notes); the Humanoid benchmark runs were
capped at `max_frames: 1000000` (the shipped config trains to 2M).

## Results (envpool, v5 tasks, 1M frames, 3 seeds)

| Task | rl_games SAC, v5 tasks | sac-td3-td7 SAC, v4 tasks | Obs dim |
|------|--------------|--------------------|---------|
| HalfCheetah | 11,140 ± 665 | 10,469 ± 1,123 | 17 |
| Ant | 4,706 ± 1,379 | 4,623 ± 984 | 27 |
| Humanoid | 5,195 ± 198 | 5,044 ± 390 | 348 |

All three means are level with the reference,
[seungju-k1m/sac-td3-td7](https://github.com/seungju-k1m/sac-td3-td7): one environment, 1M steps
on the v4 tasks, scored with deterministic test episodes. Our numbers are training rewards, with
exploration noise. Tianshou publishes higher SAC scores on the v3 tasks (best point of the test
curve, 10 seeds): 12,139, 5,850 and 5,489.

| HalfCheetah-v5 | Ant-v5 | Humanoid-v5 |
|:---:|:---:|:---:|
| ![HalfCheetah](pictures/sac/halfcheetah_v5.png) | ![Ant](pictures/sac/ant_v5.png) | ![Humanoid](pictures/sac/humanoid_v5.png) |

## Extended training (Humanoid)

Humanoid keeps improving well past 1M frames. A single run (seed 7) trained to
5M frames — each milestone is scored the same way as the table above (mean of the
last 10 logged reward points at that frame count):

| Frames | 1M | 2M | 3M | 4M | 5M |
|--------|----|----|----|----|----|
| Reward | 5,266 | 5,943 | 6,286 | 6,777 | **7,066** |

That is +34% over the 1M score and ~40% above the reference's score at 1M steps. The last million frames still added 289, against 677 for the second million.

![Humanoid extended training](pictures/sac/humanoid_v5_5M.png)

Trained Humanoid-v5 policy (5M frames):

![Humanoid-v5 trained policy](pictures/sac/humanoid_v5_5M.gif)

## Notes

- **Environment versions.** Results use the v5 MuJoCo tasks. In envpool, HalfCheetah-v5
  is identical to v4. Ant-v5 and Humanoid-v5 are run with `use_contact_force: False`, and Ant-v5
  also with `contact_cost_weight: 0`, which envpool 1.4.0 and later need for the same reward. This
  takes the contact cost out of the reward and, for Ant, the contact forces out of the
  observation (27 instead of 105 dims); Humanoid's 348 dims are the same either way. With
  `use_contact_force: True`, envpool's default, three seeds each reach 2,755 ± 422 on Ant
  and 4,760 ± 610 on Humanoid. The v4 tasks of envpool gave 4,515 ± 1,413 and 4,494 ± 490.
- **Humanoid trains longer.** 1M frames undertrains Humanoid; see the extended-training
  run above, which is still improving at 5M frames.
- **Seed variance.** Ant has the highest seed variance of the three — individual seeds
  occasionally settle into a sub-optimal gait (a known SAC-on-Ant behavior), which widens
  the std; the multi-seed mean stays on the reference.
- **Observation normalization.** `normalize_input: True` is used for HalfCheetah and
  Ant; the Humanoid config runs without it. It was compared on HalfCheetah only, with one
  seed (11,888 with normalization, 11,160 without). Releases
  before 2.0.0 had a bug in SAC's input-normalization statistics update that could
  hurt training — upgrade before enabling it.
