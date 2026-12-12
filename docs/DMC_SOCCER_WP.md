# dm_control soccer on the GPU: the env step as Warp kernels, and a population in one batch

Two additions to the GPU soccer env of [DMC_SOCCER_WARP.md](DMC_SOCCER_WARP.md):

- **`env_name: dmc_soccer_wp`** is the same game with the whole env step in one CUDA graph. The physics is
  `SoccerWarpSim`'s, unchanged; everything that `dmc_soccer_warp` does in torch around it (scripted
  opponents, throw-ins, goals, respawns, restarts, observations, rewards, score counters) is Warp kernels
  recorded with the physics. Observations, rewards and dones come back as torch views of the kernels'
  memory. The env step is 1.2 to 1.6 times faster, and 95 to 98% of it is MuJoCo Warp's own step.
- **`rl_games.envs.dmc_soccer_wp_population`** trains several PPO policies in one batch of that env: each
  policy is a team, the teams play each other, and PBT (rl_games' own rule and mutations) runs inside the
  process.

Experimental. BoxHead walkers, feed-forward policies. Install as for `dmc_soccer_warp`; both need CUDA.

## Run

```bash
# one policy against the league, 8,192 matches
python runner.py --train --file rl_games/configs/dm_control/boxhead_soccer_2v2_wp.yaml

# 8 policies in one batch: 36,864 matches, 16,384 rows per policy
python -m rl_games.envs.dmc_soccer_wp_population \
    --cfg rl_games/configs/dm_control/boxhead_soccer_2v2_wp.yaml --run-dir runs/population \
    --learners 8 --cross 448 --own 448 --frozen 2 --versus 512
```

Checkpoints are those of `dmc_soccer_warp` and envpool (same policy input, same reward), so
`dmc_soccer_warp_tools play` and `video` work on them.

## The env

`SoccerWp` builds a `SoccerWarpSim` once, with its own graph off, for the model, the pitch bank, the layout
and the physics passes, and does not use its torch `step` and `observe`.

- **In the graph:** the opponents' scripted actions, the five physics substeps, throw-ins, goal checks, the
  end of an episode, respawns, restarts on a new pitch, observations, rewards, the infos' counters. A control
  step is one graph launch.
- **Outside it:** the policy's actions (one copy of rows x 3 floats into the graph's action array, because a
  recorded graph reads fixed addresses) and the frozen league snapshots, which are policy networks and stay
  torch: they read a slice of the kernels' observation array and write into the kernels' action array.
- **Nothing else is copied.** Physics state and game kernels share the same Warp arrays. What `step` returns
  are torch views of the kernels' output arrays, valid until the next step (rl_games copies them into its
  rollout buffers). Warp's device stream is a blocking CUDA stream and torch runs on the legacy default
  stream, so a torch read after the launch needs no explicit synchronisation.
- **`fused: true`** (the default) drops physics passes that only a game inside the graph can drop: sensors
  are read once per control step instead of after each substep, and the last substep's goal check reads the
  ball from `qpos`, so the one refresh after the placements serves the whole step. `fused: false` runs
  `SoccerWarpSim`'s passes unchanged.
- **A broken match never reaches training.** A match whose positions or velocities are not finite, or finite
  but far outside the game (a position beyond 1e5, a velocity beyond 1e3; play stays under 50), is cut short
  as a time-out in the same step and restarted. That step counts no goal and pays nothing; every other
  reward is made finite and kept within +-1e3. See "A non-finite reward" below for why.

`env_config` keys are those of `dmc_soccer_warp`. New: `fused`, `cuda_graph` (default true; false launches
the kernels one by one) and `population` (below). Refused with an error: `central_state`,
`ball_potential_w`, the scripted `smart` team, recurrent league snapshots, `physics: mujoco`.

rl_games' "fps step" line is not usable with this env: `step` returns when the graph is launched, not when
it has run. Read "fps total".

### Checked against `dmc_soccer_warp`

`tests/test_dmc_soccer_wp.py` copies the torch env's state into this env before every step, gives both the
same actions and compares what they return. What a random draw decides (a spawn, a throw-in, a random
opponent) cannot match, the generators differ: those matches are left out of the comparison of observations
and are checked against the game's rules instead (clearances, spawn range, kick-off share, pitch sizes).

| Compared over all tests | Largest difference |
| --- | --- |
| Observations (about 91,000 player-steps without a draw) | 0.0017 |
| Rewards | 0.00002 |
| Actions sent to the physics for scripted and snapshot opponents | 0.000004 |
| done, time-outs, scores, goal difference, kick-off counters, off-court flag | none |

The snapshots' forward passes are compared at full float32 precision. rl_games' `Runner` turns TF32 matrix
products on for the process, and with them a snapshot's output depends on the batch it is computed in at the
1e-3 level (0.00066 in the same test); the two envs batch the snapshots' rows differently.

The tests force the cases: goals with respawns, time-outs and restarts on a new pitch in the league game;
goals that end the episode with kick-off spawns in self-play; throw-ins on a 60% and a full pitch; 3v3; the
other reward options. They need CUDA and `mujoco_warp` and are skipped without them.

One policy on three envs (trained on envpool for 4.5B frames; 1,024 one-minute matches on each GPU env):
against the scripted chaser it takes 88.2% of the goals here, 88.3% on `dmc_soccer_warp` and 87.4% on
envpool; against a second trained policy 47.9%, 46.9% and 46.4%.

### Speed

One RTX PRO 6000 Blackwell Max-Q, otherwise idle; mujoco-warp 3.12.0, warp-lang 1.16.0. The shipped game (60%
pitch, field box, 2.5 m margin, the league with three snapshots), a trained home policy with its forward pass
outside the timed region, each step timed with a device synchronisation before and after. A frame is one
controlled player's step, 2 per match.

| Matches (2v2) | `dmc_soccer_warp` | `dmc_soccer_wp`, `fused: false` | `dmc_soccer_wp` | Ratio |
| --- | --- | --- | --- | --- |
| 2,048 | 10.16 ms, 403k frames/s | 6.93 ms, 591k | 6.41 ms, 639k | 1.58 |
| 8,192 | 18.19 ms, 901k | 14.77 ms, 1,109k | 13.49 ms, 1,214k | 1.35 |
| 16,384 | 29.72 ms, 1,102k | 26.04 ms, 1,259k | 23.65 ms, 1,386k | 1.26 |
| 32,768 | 56.64 ms, 1,157k | 53.14 ms, 1,233k | 48.21 ms, 1,359k | 1.17 |

Where the step goes at 16,384 matches: physics substeps 22.72 ms, the refresh after placements 1.13 ms, all
game kernels 0.15 ms, the league snapshots' forward passes 0.30 ms, the action copy 0.01 ms. The game layer
is 0.11 to 0.25 ms at every size, so what is left to gain is in the simulator.

Training end to end with rl_games PPO (32-step rollouts, minibatches of 32,768, 4 mini-epochs):

| Matches (2v2) | `dmc_soccer_warp` | `dmc_soccer_wp` | Ratio |
| --- | --- | --- | --- |
| 2,048 | 382k frames/s | 536k | 1.40 |
| 8,192 | 751k | 926k | 1.23 |
| 16,384 | 860k | 1,009k | 1.17 |
| 32,768 | 889k | 991k | 1.11 |

Throughput per card peaks near 16,384 matches. At that size the PPO update takes 23% of the time.

### How many matches, how long a rollout

From scratch, 524M frames per run, the same number of gradient steps per frame in every arm (minibatches of
32,768, 4 mini-epochs). Each run's final snapshot then plays 512 one-minute matches against a fixed
reference policy from the envpool runs (about 3.2B frames of training). Share of all goals in those matches,
one number per seed; a share from 512 matches is good to about 2 points.

| Env | Matches | 32-step rollouts | 16 steps | 8 steps |
| --- | --- | --- | --- | --- |
| `dmc_soccer_warp` | 2,048 | 30.3%, 45.3% | not run | not run |
| `dmc_soccer_warp` | 8,192 | 37.2%, 37.0% | 31.9%, 36.6% | 26.8%, 28.1% |
| `dmc_soccer_warp` | 16,384 | 34.2%, 33.6% | 33.9%, 30.1% | 20.6% |
| `dmc_soccer_wp` | 2,048 | 37.6% | not run | not run |
| `dmc_soccer_wp` | 16,384 | 38.0% | not run | not run |

- Policies trained on this env are as strong as those trained on `dmc_soccer_warp` (one seed each).
- Rollouts of 8 steps are clearly weaker at the same number of frames (9 to 14 points); 16 steps are between
  level and 5 points behind.
- At 32 steps 16,384 matches end about 3 points behind 8,192 on both seeds, and train 15% faster. The two
  seeds at 2,048 matches are 15 points apart, so that arm cannot be ranked.

The shipped config uses 8,192 matches and 32 steps.

### A non-finite reward

Two of the fifteen `dmc_soccer_warp` runs of that test stopped with
`RuntimeError: normal expects all elements of std >= 0.0`, after 117M and 497M frames. They are not in the
table (the 8,192-match, 16-step arm got a third seed; the 16,384-match, 8-step arm has one). In the last
epoch of each run the mean episode reward and every loss are NaN and some matches were cut short (mean
episode length 1,798 and 1,779 of 1,800); every logged curve is finite before that epoch, and the next
rollout fails on the NaN action noise. So the env handed out a non-finite reward. Which physics event
broke the state was not isolated. `dmc_soccer_warp` then cut a match short when a position was not finite
and zeroed and clipped its observations, but did not guard that step's reward. It has its own guard since:
a match whose state is not finite, or with a velocity beyond 1e4, counts no goal and pays nothing on that
step (see `DMC_SOCCER_WARP.md`, "Long runs"). The runs of the table were made before it.

On this env the hole was shown directly, before the guard: velocities of 1e3 to 1e5 written into a few
matches stayed finite through a step and paid rewards up to 3.5e6 (a goal is 150). The guard above closes it
here (`test_an_exploded_physics_state_never_reaches_the_outputs`,
`test_a_broken_match_pays_nothing_and_counts_no_goal`). The two envs treat a broken match alike and draw the
line in different places: this one also cuts on a position beyond 1e5, puts the velocity line at 1e3 instead
of 1e4, and keeps every other reward within +-1e3.

## A population in one batch

A process per PBT member costs speed when the members share a card: the same 16,384 matches step at 1,316k
frames/s as one batch, 1,081k as two processes, 839k as four and 576k as eight. Together the processes reach
about 90% of what one of them steps alone at its batch size (639k at 2,048 matches, 1,214k at 8,192), as
taking turns on the card would give. The population trainer keeps every member in one batch instead.

### The env side: `population`

```yaml
env_config:
  opponent: self
  population:
    teams: 3
    pairs: [[0, 1, 8], [1, 2, 8], [2, 0, 8], [0, 0, 4]]   # [home team, away team, matches]
```

The pairs must hold all matches (`num_actors / (2 x team_size)`). The matches are laid out in these blocks,
and the output rows are grouped by team (a team's home appearances block by block, then its away
appearances), so each team's observations, actions, rewards and dones are one slice of the env's arrays:
`env.team_rows[team] = (first row, end)`. Also per team: a row of reward weights, writable while training
(`env.weights[team] = [goal scored, goal conceded, ball velocity, player velocity, time]`), and per match
the goals of each side (`env.tally`; `env.results()[team, opponent]` sums them). The game is otherwise the
self-play game, and the tests hold it to that row by row.

### The trainer

- **Each learner is a plain rl_games agent** (`a2c_continuous`) built on a `TeamView`: its team's rows of the
  shared env, as views. Nothing in rl_games' PPO is changed.
- **One thread per agent**, running rl_games' own `train()`. A view's `step` writes the agent's actions into
  its slice of the env's action array and waits. When every agent has, the main thread steps the env once
  and lets them go on. At the end of every epoch the agents wait again, and the main thread does what
  concerns the population: frozen teams, log, PBT.
- **Frozen teams** play snapshots of the population, as the league does: the first one the newest checkpoint
  any member saved, the others a checkpoint drawn from all of them; weak random play until the first
  checkpoint exists.
- **PBT in the process.** Fitness is a member's goal difference per game against the other learners, counted
  by the env over the last `--window-epochs` epochs before an iteration. `select_dexpbt` decides for every
  member on the same ranking; a replaced member takes a deep copy of the donor's weights, normalizers,
  optimizer and learning rate and goes on in its own rows, with values mutated by `mutate` and
  `clamp_to_bounds`. No process restarts.
- **Evolved** (`EVOLVED` in the module): `gamma` in [0.98, 0.999], `kl_threshold` in [0.004, 0.016], and the
  team's `vel_ball_w` in [0.05, 2.0], `vel_player_w` in [0.02, 1.0], `time_w` in [0.005, 0.2]. The first
  mutation changes the agent's two values only, as rl_games' PBT does at the start.

| Flag | Meaning |
| --- | --- |
| `--cfg` | an rl_games yaml: its `env_config` is the game, the rest every learner's recipe |
| `--learners` | policies that train (default 8) |
| `--cross` | matches of every learner at home to every other learner |
| `--own` | matches of every learner against itself |
| `--frozen`, `--versus` | teams that play snapshots, and every learner's matches against each of them |
| `--interval-frames`, `--window-epochs` | a member's frames between PBT iterations (100e6), epochs counted for the fitness (10) |
| `--no-pbt`, `--set KEY=VALUE` | no PBT; a value of the rule (`RULE` in the module), e.g. `replace_threshold_absolute=0.2` |
| `--seed`, `--device`, `--max-epochs`, `--frozen-refresh`, `--log-every` | as named |

A learner has `team_size x (2 (learners - 1) cross + 2 own + frozen x versus)` rows. With the command above:
16,384 rows, 77% of them against the other learners, 11% against itself, 12% against snapshots. The config's
`num_actors`, `opponent` and `league_*` keys are replaced; its minibatch must divide `rows x horizon`.

Written to `--run-dir`: `member<i>/nn/` and `member<i>/summaries/` (rl_games' own files per member),
`population.log`, and `pbt.jsonl` with one record per iteration (fitness, the table of goals between all
teams, every decision, every member's values).

### What the tests hold it to

`tests/test_dmc_soccer_wp_population.py`; the first two groups run without a GPU.

- The meeting point of the threads: a member that fails stops the others and its error comes out; members
  that fall out of step are an error; an error in the env step stops the members.
- An agent behind a view, on a small deterministic env, ends with weights and optimizer state bit-identical
  to an agent that steps the env itself.
- On the real env, where two identical runs differ a little (the physics on the card is not exactly
  repeatable): a population of one differs from rl_games alone by no more than rl_games alone differs from
  itself (0.00056 against 0.00057 in the network's weights after 3 epochs, which moved by 0.0056).
- A transfer gives the recipient the donor's whole state and shares no memory with it; a PBT iteration
  replaces the worst member from a top one and leaves the others alone; the fitness counts neither a
  learner's matches against itself nor those against frozen teams; a frozen team plays the newest checkpoint.
- A small population trains to the end with PBT and a frozen team.

### Measured so far, and what is not

- A run of 60 epochs at full size (8 learners, 36,864 matches, about 15 GB on the card) ran without an error.
  The learners score against each other early (about 1,800 goals between them in 5 epochs after 20M frames),
  and a member 0.26 goals per game behind the leader was replaced by a copy of it in place.
- **No standalone speed number yet:** that run shared its card with four other training processes.
- **No strength result yet.** A full-length run (8 learners, 4.5B frames each) and an 8-member run of
  rl_games' process-per-member PBT on the same recipe and env have finished; their comparison is not
  written up here yet.
- For comparison, rl_games' process-per-member PBT on this env: 4 members of 8,192 matches on one card train
  at 219k frames/s each, 874k in all; 8 members at 112k each, 897k in all.

### Not built

- Scripted opponents inside a population (a population has `opponent: self`, so every player is a learner's
  or a snapshot's); a learner here never meets the chaser or the keeper.
- Resuming a population: the members save rl_games checkpoints, the trainer cannot restart from them.
- A population across several GPUs, recurrent policies, a central value.
