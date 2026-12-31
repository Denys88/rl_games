# MyoSuite

[MyoSuite](https://github.com/MyoHub/myosuite) — musculoskeletal control tasks
(elbow, finger, 39-muscle hand, 80-muscle legs) on MuJoCo. rl_games trains them
through [envpool](ENVPOOL.md); all 398 task ids are available as
`MyoSuite/<task-id>`, e.g. `MyoSuite/myoElbowPose1D6MRandom-v0`.

## Setup

Install rl_games and EnvPool as in the [quick start](../README.md#quick-start), with Python 3.12 or 3.13:
envpool 1.2.6 and later have no wheels for Python 3.11, and myosuite 2.12.2 does not install on Python 3.14.

```bash
pip install "envpool>=1.2.8"      # training; older versions have faults in the MyoSuite tasks, see below
pip install "myosuite==2.12.2"    # playing the policies in the original envs, and video
```

EnvPool's MyoSuite tasks are those of myosuite 2.12.2, and the results below were measured with it. myosuite 3
changed the hand model and some tasks, so a hand reach policy trained in EnvPool succeeds much less often there.
myosuite 2.12.2 installs MuJoCo 3.6. To keep a newer MuJoCo, give myosuite an environment of its own.

## Configs

| config | task | envs | max_epochs | frames | notes |
|---|---|---|---|---|---|
| `ppo_myo_elbow.yaml` | myoElbowPose1D6MRandom-v0 | 128 | 200 | 3.3M | solved; 95% of the final reward by epoch ~30 |
| `ppo_myo_finger_pose.yaml` | myoFingerPoseRandom-v0 | 128 | 300 | 4.9M | still improving at the end |
| `ppo_myo_hand_reach.yaml` | myoHandReachRandom-v0 | 128 | 2000 | 65.5M | the reward stays near 370 until epoch ~250, then jumps |

The other shipped configs (`ppo_myo_hand_pose.yaml`, `ppo_myo_walk.yaml`,
`ppo_myo_die_reorient.yaml`) do not solve their tasks at the shipped
budgets and are not validated.

```bash
python runner.py --train --file rl_games/configs/myosuite/ppo_myo_elbow.yaml
```

## Results

Trained in EnvPool, then played in the native myosuite 2.12.2 for 100 episodes per
policy. Success is myosuite's own rule: `solved` on more than five steps of an
episode. Each policy played with its mean action and with sampled actions.

| task | trainings | success, mean / sampled actions | return, mean / sampled actions |
|---|---|---|---|
| elbow pose | 16 | 100% / 100% | 767–773 / 761–767 |
| finger pose | 16 | 79–94% / 98–100% | 599–659 / 642–678 |
| hand reach | 3 | 83–88% / 85–92% | 677–707 / 688–711 |

- **Elbow and finger pose:** rl_games 2.0.0 with the configs above, the last checkpoint of
  each training. Half of the trainings used the other start of the observation normalizer
  ([`normalize_input_init_count`](CONFIG_PARAMS.md#normalize_input_init_count)); it made no
  measurable difference.
- **Hand reach:** trainings of September 2026 with bf16 autocast, seeds 7 / 17 / 27, the
  checkpoint with the best reward. In TF32, the default of 2.0.0, the training return was the
  same (707 against 703, three seeds each).

![MyoSuite training curves of September 2026, three seeds per task](pictures/myosuite/training_curves.png)

![A trained hand reach policy](pictures/myosuite/hand_reach.gif)

## Known limitations

**envpool <= 1.2.5 resets are deterministic** — no state/target randomization, so the `*Random` variants train against a single fixed target and envpool reward overstates performance on the real task ([envpool#432](https://github.com/sail-sg/envpool/issues/432)). Fixed in envpool 1.2.6; policies trained on 1.2.5 must be retrained. The envpool wrapper refuses MyoSuite tasks on envpool < 1.2.6 (`RuntimeError` at env construction); `env_config: allow_deterministic_resets: true` proceeds with a warning, for evaluation and debugging only. Always evaluate final policies on native myosuite.

**Locomotion can overfit exploration noise** — a walk policy may fall under
deterministic actions despite high training reward. Evaluate stochastically
too, and judge walking by the distance covered: myosuite's `solved` flag for the
walk task is also set while standing still.

**The walk reward of envpool 1.2.6 is too high** — on the same rollouts it gives
`myoLegWalk-v0` about 1.7 times the reward of myosuite 2.12.2. From envpool 1.2.8
on, the two agree, so do not compare walking rewards across this change. The elbow,
finger and hand tasks agree in both.

## Playing a policy in myosuite

Copy the config file and change three lines under `config:`, here for the elbow:

```yaml
    env_name: gymnasium                      # was: envpool
    import_modules: [myosuite]               # new
    env_config:
      env_name: myoElbowPose1D6MRandom-v0    # was: MyoSuite/myoElbowPose1D6MRandom-v0
```

```bash
python runner.py --play --file elbow_native.yaml --num_actors 4 \
    --checkpoint $(ls -t runs/MyoElbowPose1D6MRandom_*/nn/MyoElbowPose1D6MRandom.pth | head -1)
```

Every finished episode prints its return, which you can compare with the table above. `deterministic: false`
under `player:` plays with sampled actions; finger pose needs them to solve nearly every episode.

## Videos

Step the native env in a loop of your own and take the frames with `mujoco.Renderer`. Best
cameras: `hand_side_inter` for hand tasks, `side_view` for locomotion.
