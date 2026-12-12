# AMP (adversarial motion priors)

`amp_continuous` is PPO with a style reward from a discriminator that tells the policy's motion from reference
motion ([Peng et al. 2021](https://arxiv.org/abs/2104.02180)). The discriminator loop is a port of
[MimicKit](https://github.com/xbpeng/MimicKit)'s `amp_agent.py` (Peng lab, commit a2c4152); the policy side is
rl_games' own PPO, so networks, schedules, checkpoints and self-play work as with `a2c_continuous`.

Code: `rl_games/algos_torch/amp.py` (discriminator, loss, reward, replay buffer),
`rl_games/algos_torch/amp_continuous.py` (the agent). Tests: `tests/test_amp.py`, `tests/test_amp_agent.py`.

## What one epoch does

1. Rollout, as in PPO. The discriminator observation the env sends with every step is kept.
2. The reward of each step becomes `task_reward_weight * task + disc_reward_weight * style`, where
   `style = -log(1 - D(obs)) * disc_reward_scale` and `D` is the discriminator's probability that the
   observation is reference motion. The episode rewards that are logged stay the task reward.
3. The PPO update, unchanged.
4. The env is asked for as many reference observations as the rollout has rows.
5. The discriminator takes its own optimizer steps: cross entropy between agent rows (the rollout's, plus as
   many from a replay buffer of earlier rollouts) and reference rows, a gradient penalty on both, and an L2
   penalty on its last layer.
6. The discriminator's observation normalizer is updated.

## What the environment provides

| | |
|---|---|
| `env_info['disc_obs_space']` | `gym.spaces.Box` of shape `(D,)` |
| `infos['disc_obs']` at every step | `[num_actors * num_agents, D]`, rows in the order of the observation rows: the window of states that ends at the state this step produced, taken before any reset |
| `vec_env.fetch_disc_obs_demo(n)` | `[n, D]` windows from the reference motion, computed the same way |

A window is usually several consecutive frames (MimicKit: 10) of root height, rotation and velocities, joint
rotations and velocities and key body positions, relative to the character's heading. The env must reset
within the step (same-step autoreset) and report time limits in `infos['time_outs']`.

Missing or misshapen `disc_obs` and non-finite values, in the env's rows or in the reference rows, stop the
run with an error that says which.

## Settings

A dict `amp` in the `config` section. The defaults are MimicKit's `amp_task_humanoid_agent.yaml`.

| setting | default | |
|---|---|---|
| `task_reward_weight`, `disc_reward_weight` | 0.5, 0.5 | the blend; 0 and 1 is pure imitation |
| `disc_reward_scale` | 2.0 | |
| `disc_units` | [1024, 512] | hidden layers, ReLU |
| `disc_optimizer` | sgd | `sgd` (momentum 0.9) or `adam` (AdamW) |
| `disc_learning_rate`, `disc_weight_decay` | 2.5e-4, 1e-4 | |
| `disc_epochs` | 2 | passes over the rollout per epoch |
| `disc_minibatch_size` | the PPO `minibatch_size` | rollout rows per step; as many replay rows and reference rows are added |
| `disc_buffer_size` | 200000 | replay of past agent rows |
| `disc_replay_samples` | 1000 | rows of each rollout that enter the replay once it is full |
| `disc_grad_penalty` | 5.0 | |
| `disc_logit_reg` | 0.01 | |
| `freeze_sigma` | False | rl_games' `fixed_sigma: True` is one action std per joint that is still trained; True stops training it, which is MimicKit's fixed std (0.05 in its humanoid configs) |

TensorBoard: `losses/disc_loss` and `amp/disc_reward_mean`, `disc_reward_std`, `disc_agent_acc`,
`disc_demo_acc`, `disc_agent_logit`, `disc_demo_logit`, `disc_grad_penalty`, `disc_logit_loss`. An accuracy
near 1.0 on both sides with a low style reward means the discriminator is winning.

Checkpoints carry the discriminator, its optimizer and its normalizer under the key `amp`; the replay buffer
is not saved and refills within a few rollouts. `get_weights()` is the policy only, so league snapshots and
players are the same as for PPO, and `amp_continuous` checkpoints play with the standard continuous player. A
PPO checkpoint without the `amp` key can be restored: the discriminator then starts fresh.

Not supported: `multi_gpu`, envs with next-step autoreset, more than one value head.

## Differences from MimicKit

Kept on purpose:

- The policy update is rl_games' PPO: one Adam optimizer on a joint actor and critic loss. MimicKit has
  separate SGD optimizers (momentum 0.9) for actor and critic with different epoch counts. The targets are the
  same thing: MimicKit's TD(lambda) return minus the value is GAE.
- Normalised advantages are not clipped (MimicKit clips them at 4).
- The action bound loss starts where the action mean leaves [-1.1, 1.1] (MimicKit [-1, 1]).
- The action std is trained unless `freeze_sigma` is set (MimicKit's is fixed).
- Time limits bootstrap from the value of the last observation before the limit (`value_bootstrap`), MimicKit
  from the value of the observation after it.
- Both observation normalizers, the policy's and the discriminator's, clip at 5 standard deviations (MimicKit
  10), keep updating (MimicKit stops after 100M samples) and divide by `sqrt(var + 1e-5)` (MimicKit by
  `max(std, 1e-4)`).
- Replay rows are drawn with replacement.
- A rollout larger than the replay buffer is subsampled; MimicKit asserts.

The same as MimicKit: the discriminator network and its initialisation, the loss (checked against MimicKit's
`_compute_disc_loss`, values and gradients, by `tests/test_amp.py::test_disc_loss_matches_mimickit`), the
reward formula, the order of the steps in an epoch, the replay rule, the defaults.

## MimicKit's environments in rl_games

`rl_games/envs/mimickit_env.py` wraps any MimicKit environment as the vec env `mimickit` (tests:
`tests/test_mimickit_env.py`). MimicKit is not a dependency: it needs a checkout with its data archive
extracted into `data/`, named by `MIMICKIT_ROOT`, and a Python environment with its simulator. On this
project's machine that is `/mnt/d/ubuntu/git/mimickit_ref/MimicKit` and `~/venvs/mimickit` (Newton 1.6.1,
MuJoCo Warp 3.12, this repository installed with `pip install -e`).

```
MIMICKIT_ROOT=/mnt/d/ubuntu/git/mimickit_ref/MimicKit LD_LIBRARY_PATH=/usr/lib/wsl/lib \
  ~/venvs/mimickit/bin/python runner.py --train --file rl_games/configs/mimickit/amp_steering_humanoid.yaml
```

MimicKit's own agent on the same task, for comparison:

```
cd /mnt/d/ubuntu/git/mimickit_ref/MimicKit && LD_LIBRARY_PATH=/usr/lib/wsl/lib ~/venvs/mimickit/bin/python \
  mimickit/run.py --arg_file args/amp_steering_humanoid_args.txt --engine_config data/engines/newton_engine.yaml \
  --visualize false --num_envs 4096 --max_samples 210000000 --logger txt --out_dir <dir>
```

## The port, measured

MimicKit's steering humanoid (`amp_steering_humanoid`: run in a commanded direction at a commanded speed, in
the style of its locomotion clips), Newton engine, 4,096 environments, 210M samples, one RTX 5090, 2026-12-10.
One seed per column. Both agents were trained and evaluated on the same environment code.

| | MimicKit's own agent | `amp_continuous` |
|---|---|---|
| Training return at 210M (sampled actions; task reward only, at most 300) | 123 | 184 |
| Training episode length (of 300 steps) | 283 | 298 |
| Style reward, training mean | 0.81 | 0.97 |
| Discriminator accuracy on agent rows / reference rows | 0.977 / 0.995 | 0.970 / 0.983 |
| Samples to reach return 123 | 210M | 26M |
| Throughput alone on the GPU, samples per second | about 118,000 | about 130,000 |

The same evaluation applied to both final policies (`~/amp_port_runs/tools/evaluate.py`: 1,024 environments,
620 steps, so about two episodes each):

| | MimicKit's own agent | `amp_continuous` |
|---|---|---|
| Return, mean actions | 142.5 | 183.6 |
| Episodes ending in a fall, mean actions | 0.7% | 0.2% |
| Return, sampled actions | 127.2 | 183.8 |
| Episodes ending in a fall, sampled actions | 10.3% | 1.5% |
| Style reward of the sampled-action rollout, scored by MimicKit's discriminator | 0.82 | 1.38 |
| The same, scored by the port's discriminator | 0.85 | 0.98 |

MimicKit's own numbers from this evaluation agree with its training log (test return 141, training return
123), so the evaluation measures what its log measures.

What these numbers do and do not show:

- The port learns the task several times faster in samples and ends higher. The likely cause is the optimizer
  (Adam on a joint loss against MimicKit's SGD with momentum at the same learning rate); this was not isolated
  by an experiment. MimicKit's published log for this task, on Isaac Gym, has test return 168 at 210M samples
  and 196 at 1.05B, so its agent is still improving where this comparison stops.
- The style reward is 20% above MimicKit's. Each discriminator is lenient towards a policy it was not trained
  against, so the cross scores are not a neutral judgment; what they do show is that the port's own
  discriminator scores MimicKit's policy lower than the port's, which a merely weaker discriminator would not.
  Whether the motion looks as natural is for the videos: `~/amp_port_runs/videos/amp_steering_rl_games_210M.mp4`
  and `amp_steering_mimickit_210M.mp4` (20 s, mean actions, 4 environments, no falls in either).
- An earlier run with the action std left trainable (`freeze_sigma: False`) reached return 180, episode length
  296 and style reward 1.01; its std ended at 0.036 on average (0.027 on the lowest joint) instead of 0.050.

Run outputs are in `~/amp_port_runs` (`mimickit_ref`, `rlg_run1` trainable std, `rlg_run2` frozen std,
`evaluate.txt`).
