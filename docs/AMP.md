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
| `disc_reward_schedule` | None | `{to, start_frame, frames}`: from frame `start_frame`, over `frames` frames, the style weight goes in a straight line from `disc_reward_weight` to `to` (for a run whose task reward should take over from the style reward). Logged as `amp/disc_reward_weight` |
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
| `norm_adv_clip` | None | MimicKit's `norm_adv_clip` (4.0 in its configs): normalised advantages are clamped to ± this. Set it where a rare reward is far larger than the rest (a goal): without it one such step can own an update |
| `noise_hold` | 1 | The steps an actor keeps its random numbers for, each actor at its own time: a try lasts long enough for something to come of it. An action still comes with its own probability, as if its noise were new. With `skills_actor`'s `act: skill` in G1 soccer, tries of .03 to .06 held 25 steps (.5 s) showed a push of the real outcome where new noise on the joints at every step showed none |
| `noise_keep` | 0 | Noise that fades: the share of its noise an actor keeps from step to step, so it lasts about 1 / (1 - share) steps. PPO is told only what each step adds (the policy's sigma), the rest reaches the env like a wind; the std in play is sigma / sqrt(1 - share^2). Unlike `noise_hold` it does not push the policy along noise its observation gives away. Not together with `noise_hold` |
| `restore_warmup_epochs` | 0 | Epochs after a restore in which the policy's learning rate is 0 while rollouts go on and the discriminator and its replay train. A restored run starts with every env freshly reset and an empty replay; in the G1 soccer runs the first policy updates on that reached a KL of 12.9 in one epoch and wiped out the get-up. Give it at least one episode's worth of epochs |
| `controller_lr_scale` | 1.0 | For a run that starts from a pretrained controller: every optimiser step of the actor's weights (`actor_mlp`, `mu`) is this share of the full step; 0 freezes them. The critic and the discriminator take the full step. Applied after the step (`w = before + scale * (after - before)`), which for Adam without weight decay is a learning rate per weight. With a shared trunk the critic's trunk is the actor's and is scaled with it |
| `controller_inputs` | None | With `controller_lr_scale`: the number of leading observation numbers the controller read. The first layer's columns for the inputs after them (new in this run) take the full step |
| `controller_hold_epochs` | 0 | In the run's first epochs (rl_games' count, which a restore carries on) the same weights take no step at all, and `controller_lr_scale` after that. For a run whose critic and discriminator are new: they learn what the pretrained actor is worth before their first guesses can move it |
| `head_lr_scale` | 1.0 | The same for the head of the network `skills_actor` (`high_mlp`, `high_out`: what names the skill): the share of every step it takes. With a team network beside it (`skills.team_units`) the head can be kept nearly still while the new network takes the full step |
| `grad_agreement` | False | A readout, no effect on training. While a restored policy is held (`restore_warmup_epochs`) its weights do not move, so the gradients of an epoch's minibatches (contiguous blocks of actors: different envs) estimate one and the same gradient. Their mean cosine, by part of the policy (`actor`: `actor_mlp` and `mu`; `head`: `skills_actor`'s head; `team`: its team network), is printed and written to `info/grad_agreement_<part>`. With n minibatches and a mean cosine c, a full-batch step is about `n c / (1 - c)` parts signal to one part noise: near 0 the steps are noise and a tuned policy is walked downhill. One epoch's value has an sd near 0.007 at 8 minibatches of 32,768 rows; average 25 or more, after the critic has settled |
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

## ASE: skills conditioned on a latent (`ase_continuous`)

`ase_continuous` is MimicKit's ASE agent on top of `amp_continuous` (`rl_games/algos_torch/ase_continuous.py`,
`ase.py`). The policy is shown a latent skill vector `z`, a unit vector. Besides the style reward it is paid a
skill reward, `max(0, z · enc(window))`, where the encoder `enc` is a network trained to tell from a window of
motion which `z` the policy was shown. Different latents so become different behaviours, all in the style of the
reference motion. A diversity loss on the actor (the actions under two latents should differ as the latents do)
keeps it from ignoring `z`. With no task in the reward this trains a repertoire; a second policy that outputs
`z` is then trained on a task.

    reward = task_reward_weight * task + disc_reward_weight * style + enc_reward_weight * skill

Unlike MimicKit the latent lives in the environment, so that the network, the player and the tools all see one
observation. On top of the AMP protocol the environment gives:

| | |
|---|---|
| `env_info['latent_dim']` | L: the last L numbers of `obs` are the latent the next action is chosen under (the critic's `states` should hold it too) |
| `infos['latents']` | `[rows, L]`: the latent the step's action was chosen under |

Settings, `config['ase']` (AMP's stay in `config['amp']`):

| Setting | Default | Meaning |
|---|---|---|
| `enc_units` | `[1024, 1024]` | the encoder's hidden layers (ReLU); its output is normalised to a unit vector |
| `enc_learning_rate` | 5e-5 | Adam |
| `enc_epochs`, `enc_minibatch_size` | 2, the discriminator's | passes over the rollout after the PPO and discriminator updates |
| `enc_reward_weight` | 0.5 | weight of the skill reward |
| `diversity_weight`, `diversity_target` | 0.01, 1.0 | the diversity loss (logged with its weight as `losses/diversity_loss`); 0 turns it off |

Logged: `ase/enc_loss`, `ase/enc_reward_mean`, `ase/enc_reward_std`. A checkpoint keeps the encoder and its
optimiser under `ase`. Not supported: recurrent policies. Example: `rl_games/configs/mjlab/g1_skills_ase.yaml`
(the G1's skills, no game). Tests: `tests/test_ase_agent.py`.

### A task policy on the skills: the network `skills_actor`

`rl_games/algos_torch/skills_network.py`. A head reads the whole observation (the robot's own sensors and the
task) and names a skill; the skills run's actor turns the sensors and that skill into the action:

    z      = unit(high_out(high_mlp(normalise(obs))))
    action = mu(actor_mlp(normalise_as_the_skills_were([obs[:proprio_dim], z])))

The action is still the joints' targets, and PPO (`amp_continuous`: task and style, no skill reward) trains all
of it as one network. So the skills are a start and not a frozen layer, which is where this differs from ASE's
own second stage (there a policy outputs `z` as its action over a frozen low level). `actor_mlp`, `mu` and
`sigma` are the skills' and keep their names: `amp.controller_hold_epochs` and `amp.controller_lr_scale` hold
them still at first and then shrink their step, while the head takes the full step from the start.

| `network.skills` | Meaning |
|---|---|
| `checkpoint` | a checkpoint of the skills run; `network.mlp` must describe its actor. None: nothing is loaded (a network for a saved run of this network to be loaded into) |
| `proprio_dim` | the first numbers of the observation are the robot's own sensors: what the skills read |
| `latent_dim` | the size of the skill vector |
| `high_units` | the head's hidden layers |
| `act` | `joints` (default): the action is the joints' targets, as above. `skill`: the action is the skill vector `z`, with the noise in that space, and the env plays the skills (env setting `skills`, the same checkpoint); the skills are then frozen. The weights and their names are the same in both, so a run of one loads into the other |
| `joints` | with `act: skill`: the number of joints the skills move (the env's action is then `latent_dim` wide) |
| `skill_sigma` | with `act: skill`: the std of the noise on each number of `z` (fixed) |
| `team_units` | hidden layers of a second network on top of the skills, beside the head, with two outputs. It reads the same normalised observation and runs every step. One output (`team_out`) is added to the head's before the skill is made a unit vector, `z = unit(head + team_out)`; the other (`team_last`, as wide as the skills' last hidden layer) is added to what that layer gives, and the skills' output layer makes the joint targets of the sum: a way to a movement that no skill vector names. Both start at zero, so the network plays as it did without it. For a game the head was not trained in (2v2 on a head from the solo drills): give the head and the skills a small step (`amp.head_lr_scale`, `amp.controller_lr_scale`) and this network the whole of it. Not with `act: skill`. Default: none |
| `team_norm` | `rms`: an RMS norm (learnable gain, starts at 1) on the team network's last hidden features, before its two outputs read them. Without it those features shrank from rms 0.18 to 0.07 in the first 100 epochs of a 2v2 run. With it the same learning rate moves the outputs several times faster, so take a smaller step. Needs `team_units`; `add_team(..., norm='rms')` puts it into a saved run. Default: none |
| `hold_norm` | true: the head's input normaliser stays as it was loaded. For a saved run that goes on in another game: the statistics otherwise follow the new game at the same pace whatever the learning rate, and the weights then read the changed inputs at another scale than they were trained with. Default: false |

`network.mlp.activation` (`relu` or `elu`) is the activation of the skills, the head and the team network; it has
to be the one the skills were trained with. An `elu` network says so in its checkpoints (the empty buffer `elu`),
so a frozen opponent is played as it was trained, and a run of one does not load into a network of the other. The
discriminator and the encoder have their own layers and stay ReLU.

The network normalises its two inputs itself: the head's with running statistics of its own, the skills' with
the skills run's, which do not move. The config needs `normalize_input: False` (refused otherwise) and a
`central_value_config`: the network's own value head reads only what the skills read, and reads the skill
vector detached, so its loss does not train the head. Set `use_experimental_cv: False` with it: rl_games'
default trains that value head next to the central one. A new run needs no
`--checkpoint`; a saved run of this network is restored as any other. A run saved without a team network
goes on with one after `skills_network.add_team(checkpoint, out, units)`, which writes the checkpoint with the
new weights and plays as before. The league's opponents and the measuring tools play the team network too. Examples:
`rl_games/configs/mjlab/g1_soccer_controller_ase.yaml`, `g1_soccer_2v2_ase.yaml`. Tests: `tests/test_skills_network.py`.
