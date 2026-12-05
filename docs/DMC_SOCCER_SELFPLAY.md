# dm_control soccer self-play (envpool)

> **Status: experimental.** Research feature; interfaces and reward shaping
> may change.

Trains dm_control locomotion soccer 2v2 (BoxHead walkers) with PPO and
**symmetric self-play**: a single shared policy controls the home team while
an **opponent league** plays the away team. Observations are egocentric and
team-relative, so the same policy plays either side.

What it reaches, in short (details under [Results](#results)): trained for
2.8B frames on a 60% pitch, the shipped recipe takes 93% of the goals from a
scripted ball-chasing team and 99% from an idle one. The two players of a
team share the work but do not pass, and nothing tried so far has changed
that.

## Install

dm_control soccer is **native in envpool >= 1.2.7** — no fork is needed (the
earlier `BoxheadSoccer2v2-v1` fork build is gone). envpool 1.2.7 ships
cp312–cp314 wheels, so soccer needs **Python >= 3.12**:

```bash
pip install -e ".[envpool]"     # resolves envpool >= 1.2.7 on Python 3.12+
```

On Python 3.11 the extra falls back to envpool 1.2.5, which has no soccer;
use a 3.12+ interpreter for this feature.

On headless Linux `import envpool` needs `libegl1` (see
[ENVPOOL.md](ENVPOOL.md#install)).

**Memory.** Plan for it before raising `num_actors`. Measured on envpool
1.2.8 with the shipped 256 matches: about 8 GB on 4 threads and 11 GB on 64
threads after the first reset, growing to 12 GB and 19–23 GB once episodes
end and reset. The shipped config was killed for memory on a 16 GB machine:
use 32 GB, or fewer matches (64 matches took 2.4 GB on 4 threads). A run of
2,048 matches used 66–78 GB.

**Pitch size.** `pitch_scale` and `goal_scale` were added to envpool after
1.2.8 ([sail-sg/envpool#446](https://github.com/sail-sg/envpool/pull/446));
envpool 1.2.8 rejects them. The shipped config therefore plays the stock
pitch. Once your envpool has the options, set `pitch_scale: 0.6`: see
[Results](#results) for what it buys.

Registered env ids (`envpool.list_all_envs()`), aliased
`dm_control/locomotion/soccer_*`:

| env id | walker | action dim | scripted opponents |
| --- | --- | --- | --- |
| `DmcSoccerBoxhead-v1` | BoxHead | 3 (`roll`, `steer`, `kick`) | yes |
| `DmcSoccerAnt-v1` | Ant | 8 | no (see below) |
| `DmcSoccerHumanoid-v1` | Humanoid | 56 | no (see below) |

The shipped config and the scripted league opponents (`chaser`, `keeper`)
encode the 3-DoF BoxHead action layout; the league asserts this and refuses
those types on a wider action space. `random`/`zero`/`league_*` work on any
walker.

### env_config keys

`env_name` (default `DmcSoccerBoxhead-v1`), `team_size` (default 2 — a match
has `2 * team_size` players), and any envpool option, forwarded as-is:
`terminate_on_goal` (envpool's default is true; the shipped config sets
false), `time_limit` (seconds; 45.0 = 1800 steps at the 0.025 s control
timestep), `enable_field_box`, `disable_walker_contacts`, `num_threads`,
and `pitch_scale` / `goal_scale` where envpool has them.
`max_episode_steps` (the adapter defaults it to 600; the shipped config sets
1800) is forwarded to envpool, which truncates the episode.
`max_num_players` is **not** a knob: envpool derives it as `2 * team_size`
and ignores any override.

`opponent` is `self`, `random` or `league`; any other value is rejected at
construction. With `league`: `league_types` (default: the eight types under
[Architecture](#architecture), one per match in turn), `league_ckpt_dir`,
`league_refresh` (steps between looks at the directory, default 500).

Reward keys: `goal_w_score`, `goal_w_concede`, `vel_ball_w`, `vel_player_w`,
`time_w`, `team_chase`, `dense_anneal_steps`, `dense_floor`, and the optional
`ball_potential_w` / `potential_gamma` (see the reward section).

`central_state` adds an input for a central value network (see
[Optional features](#optional-features)).

## Run

```bash
python runner.py --train --file rl_games/configs/dm_control/boxhead_soccer_2v2_selfplay.yaml
python runner.py --play  --file rl_games/configs/dm_control/boxhead_soccer_2v2_selfplay.yaml \
    --checkpoint runs/boxhead_soccer_2v2_selfplay/nn/boxhead_soccer_2v2_selfplay.pth

# render a match to mp4 / run a checkpoint tournament
python -m rl_games.envs.dmc_soccer_tools video --camera 3 --out match.mp4
python -m rl_games.envs.dmc_soccer_tools tournament --run-dir runs/boxhead_soccer_2v2_selfplay/nn
```

The trainer runs on `device` and `--play` on `device_name`; the shipped config
sets both to `cpu`. Set both to move to a GPU.

## Architecture

- One envpool env = one 2v2 match. `num_actors = matches x 2` controlled home
  players; rl_games sees each player as an independent actor sharing one policy.
- The away team is played by the **league** (`rl_games/envs/dmc_soccer_opponents.py`),
  one type per match: `zero`, `random_weak`, `random`, `chaser_weak`, `chaser`,
  `keeper`, `league_latest`, `league_old`. The last two are **frozen past
  checkpoints** of the training policy (lagged self-play), auto-refreshed from
  the run's checkpoint dir.
- The league plays whatever `*.pth` files `league_ckpt_dir` holds, from the
  first step. Give every run its own `full_experiment_name` and
  `league_ckpt_dir`: a dir left by an earlier run puts that run's policy in
  the league, and the league warns at start when the dir is not empty (which
  is expected on a resume). A snapshot trained on another observation width
  (another `team_size`) is skipped with a warning.
- A snapshot is played by a re-implementation of the actor (input
  normalizer, ELU MLP, mean action). A policy with memory (`network.rnn`,
  LSTM, shared trunk) is played with its LSTM: one hidden state per row,
  cleared when the row's episode ends.
- Observations add a **within-team one-hot player id** (home_i and away_i share
  an id), so players can specialize into roles without breaking the home/away
  symmetry that shared-policy self-play needs.

### What a player observes

113 numbers per step for two a side, all in the player's own frame:

| Block | Numbers |
| --- | --- |
| Own body and last action | 21 |
| Ball (position, linear and angular velocity) | 9 |
| Teammate (position, velocity, orientation, end effectors) | 21 |
| Two opponents, the same five keys each | 42 |
| Pitch (both goals and two field corners) | 18 |
| Slot within the team (one-hot, added by the adapter) | 2 |

The teammate is known by its fixed place in the vector. Not observed: the
score, the clock, anyone's action but the player's own last one, and the
kind of opponent.

### What `step` reports

Besides `time_outs`, the info dict holds one value per controlled row, read
when the row's episode ends:

- `scores`: goals of the episode. With `opponent: self` every goal counts;
  otherwise the home team's.
- `goal_diff`: home goals minus away goals, in every mode.
- `vs_snapshot`: true where the away team is a snapshot held in memory.
- `kickoff_spells`, `kickoff_goal_diff`: the count and the signed result of
  the goals that ended a spell begun in kick-off formation (every player
  facing the centre spot). envpool 1.2.8 spawns every player at a random
  place and heading, at reset and after a goal, so both stay 0 there.

`snapshot_goal_difference`, `snapshot_kickoff_result` and
`snapshot_balanced_result` in `rl_games/envs/dmc_soccer_selfplay.py` turn
these into one number per finished game against a snapshot, in the form
`(infos, done_indices, num_agents, algo) -> (values, counted indices)`.
They are meant as objectives for population-based training, where members
with different reward weights cannot be ranked by reward; rl_games' PBT does
not take an objective function yet.

### The native envpool row contract

Verified against envpool 1.2.7 and 1.2.8; `rl_games/envs/dmc_soccer_selfplay.py` is
written to it and `tests/test_dmc_soccer.py` pins it.

- **Per-player batching.** Every observation value *and the reward* is
  batched over `num_envs * 2 * team_size` rows — `reward` is `(rows,)`
  float32, not one entry per env. `terminated` / `truncated` stay
  **per-match** (`num_envs`), so termination is a property of the match, not
  of a player: a goal ends the episode for all four players at once. The
  adapter repeats each match's `done` across its controlled rows.
- **Row layout.** Rows arrive grouped per match, `2 * team_size` contiguous
  rows each, **home team first** (upstream indexes `team = player /
  team_size`). `info["players"]["env_id"]` labels every row,
  `info["env_id"]` every match.
- **The batch order is permuted.** envpool returns match blocks in
  thread-completion order, so `info["env_id"]` is an arbitrary permutation
  that changes step to step. The adapter moves every batch back to
  env-major order — without that an rl_games row would mean a different
  match each step, corrupting per-row episode bookkeeping and RNN state. It
  flattens the features first and moves them as one array, since moving the
  observation dict costs one scatter per key, about 45 of them.
- **Actions are not permuted.** With `env_id=None` envpool fills it with
  `arange(num_envs)`, so the action rows are always read env-major
  regardless of the order the last batch arrived in. Only the returned batch
  needs sorting.
- **Goal signal.** On a goal every player of the scoring team gets `+1` and
  every player of the other `-1` (upstream `rewards[player] = team ==
  scoring_team ? 1 : -1`); with `terminate_on_goal` the match also reports
  `terminated=True`. `stats_home_score` / `stats_away_score` are per-player
  **flags for that step** ("my team just scored" / "just conceded"), not
  running scores — the adapter accumulates goals itself for `scores`.
- **Shaping inputs.** `stats_vel_ball_to_goal` is the ball's velocity
  projected on the ball→opponent-goal direction. `stats_closest_vel_to_ball`
  is zero for every player that is not its team's nearest to the ball, which
  is what makes the `team_chase` sum-broadcast exact.
- **Autoreset is next-step.** The obs returned with `done=True` is the
  terminal obs; the following `step()` ignores its action and returns the new
  episode's first obs with a zero reward. The adapter declares
  `autoreset_mode: "next_step"` so the trainer masks that row.
- **Seeding.** envpool seeds match `i` with `seed + i` (checked on 1.2.8:
  given the same actions, match `i + 1` of a `seed: 1` env and match `i` of a
  `seed: 2` env stay identical through resets). Runs or evaluations whose
  seeds differ by less than the number of matches share most of their
  matches, so space the seeds of independent repeats by more than that.
- **Feature keys.** Upstream names other players `teammate_i_*` /
  `opponent_i_*` (5 suffixes each: `ego_position`, `ego_linear_velocity`,
  `ego_end_effectors_pos`, `ego_orientation`, `end_effectors_pos`), so team
  membership is carried by the key layout and needs no `is_teammate` flag.
  Flat obs width is 113 for `team_size: 2`, 70 for `team_size: 1`.

## Reward design — and the failure mode each piece prevents

```
r = goal_w_score * max(player_reward, 0)
  + dense(t) * vel_ball_w   * max(vel_ball_to_goal, 0)
  + dense(t) * vel_player_w * team_chase
  - time_w
```

`dense(t)` is 1 for the whole run in the shipped config (item 6). Most of
the return is the dense part: a 256-match run at 100M frames returned about
2,970 per 1,800-step episode, of which 2.07 goals x 150 = 310 came from
goals.

1. **No concede penalty** (`goal_w_concede: 0`). Punishing concedes teaches
   ball-avoidance — the policy avoids `-goal_w` by never touching the ball.
   Measured with the shipped recipe: from scratch a penalty of 150 was
   level with none (0.01 and 0.02 behind head to head at 98M and 197M
   frames), and added to a trained policy it did not lower the goals
   conceded.
2. **Goal against the dense stream.** Where a goal *ends* the episode
   (`terminate_on_goal: true`), scoring also cuts off the dense stream, so
   if the discounted stream outweighs the goal reward, *not finishing* is
   optimal (dribble-farming: reward rises while goals fall). A scripted
   chaser collects about 1.3 per step: a discounted stream of about 258 at
   `gamma: 0.995`, against 150 for a goal. In the shipped config the game
   continues after a goal: the players respawn and the stream goes on, so
   scoring does not end it.
3. **One-sided ball progress** (`max(vel_ball_to_goal, 0)`). The two-sided
   version punishes the team whenever the *opponent* attacks — uncontrollable
   negatives teach learned helplessness.
4. **Team-level chase** (`team_chase: true`). Per-player chase rewards make
   everyone crowd the ball. One player near the ball is enough: the closest
   player's vel-to-ball is shared with the whole team, freeing the teammate
   to position.
5. **Opponent league.** Training against a single opponent type collapses
   late (overfit + defense lock). Scripted anchors + lagged self-play keep
   the optimization target diverse.
6. **No dense anneal** (`dense_anneal_steps: 0`). The option decays the two
   dense terms linearly to `dense_floor` over that many vectorized `step()`
   calls (not agent frames), so that goals weigh more late in training. In
   the continuing game it made a long run decline: with the weight annealed
   to 0.15 over the first 512M frames, play peaked between 200M and 330M
   frames and then fell below the run's own 98M-frame checkpoint, while the
   training curves looked healthy. Copies of that run that froze the weight
   at 0.62 or put it back to 1.0 kept their level (numbers in the table
   below). The anneal has not been measured again with
   `terminate_on_goal: true`, where item 2 applies.
7. **`entropy_coef: 0`.** With `fixed_sigma` an entropy bonus eventually
   dominates the mastered-reward gradient and inflates log-sigma without
   bound (observed entropy 5.5 -> 44), melting the policy into noise. The
   league provides exploration.
8. **Noise floor** (`min_sigma: 0.2`, with the learned sigma starting at
   0.3). The action std is the floor plus the learned sigma. Without a
   floor the learned sigma shrinks through training and the adaptive
   learning rate decays with it (the same change of the mean action is a
   larger KL at a smaller sigma). With the floor the rate holds near 2e-4.
   Against the scripted chaser the floor lifts the score at 98M frames from
   +0.25 to +0.48, and the gain holds with the noise switched off in play.

### The shipped recipe and what each choice rests on

Each row is one test of the choice against an alternative, everything else
equal. Unless marked, runs have 256 matches and 98M frames, and the score is
the goal difference per episode in the *first-goal game*: an episode ends at
the first goal or after 15 s, so the score is the share of episodes won
minus the share lost. Action noise is off, each pairing is played home and
away on three evaluation seeds. "Head to head" is that score with the two
arms playing each other.

| Choice | Compared with | Result |
| --- | --- | --- |
| Continuing game (`terminate_on_goal: false`, 1,800-step episode) | a goal ends the episode, 600-step cap | level head to head (0.03 apart, three seeds per arm); 34k–38k frames per second against 21k–25k |
| `min_sigma: 0.2` | no floor | +0.48 against the scripted chaser, no floor +0.25; +0.10 head to head (one run with the floor, three without). A floor of 0.3 or 0.4 was not clearly different from 0.2 |
| No dense anneal | weight annealed to 0.15 | at 505M frames +0.51 against the chaser with the weight kept, +0.34 and +0.31 for the two annealing runs; the kept-weight runs win head to head by 0.29 and 0.37 |
| `gamma: 0.995` | 0.998, 0.999 | behind head to head by 0.13 and 0.23 at 98M frames, by 0.14 and 0.31 at 197M |
| `lr_schedule: adaptive`, `kl_threshold: 0.008` | KL target 0.016 (measured without the noise floor) | 0.05 behind head to head, ahead in one of nine pairings |
| | linear from 3e-4, constant 1.3e-4, constant 3e-4 (60% pitch, two seeds each) | share of the goals against two fixed policies: adaptive 52%, linear 48%, constant 46% and 38% |
| Shared trunk 512-256-128 | 1024-512-256 (60% pitch) | level (0.00 head to head) |
| | separate actor and critic networks | 0.26 behind head to head |
| 60% pitch (`pitch_scale: 0.6`) | stock pitch | played on the stock pitch: level (within 0.04). Played on the 60% pitch: 0.15 to 0.17 ahead, in four of four pairings |
| | 50% and 40% pitch | on the stock pitch 0.20 and 0.38 behind the 60% arm |
| | 60% pitch with stock-width goals (`goal_scale: 1.667`) | level |
| Default league (two of eight matches against own snapshots) | six of eight against snapshots, no idle or random teams (a copy of the long run below, trained 524M frames further) | level head to head (0.01 apart); 0.07 lower against the scripted chaser and 0.11 against the idle team it no longer meets |

On batch size: 2,048 matches with `horizon_length: 32` and
`minibatch_size: 32768` is behind 256 matches at 98M frames (0.09 head to
head), level from 197M frames on, and 2.7 times faster per run. When a
policy trained at one batch size is continued at a smaller one, shrink the
KL target with it: a policy from 2,048 matches continued at 512 matches lost
strength at `kl_threshold: 0.008` (43% of the goals against its starting
point) and held it at 0.002 (48% to 50%).

### Optional: potential-based ball term

Off by default and not yet compared in training. `ball_potential_w: w` adds

```
potential_gamma * phi(s') - phi(s),   phi = -w * distance(ball, opponent goal)
```

to every player's reward, in reward units per metre; set `vel_ball_w: 0` to
use it in place of the one-sided ball term. Its discounted sum over an
episode is fixed by the first and last state, so moving the ball back and
forth earns nothing and the term needs no clip and no anneal.

- `potential_gamma` (default 0.995) must equal the trainer's `gamma`.
- `phi(s')` is 0 after a goal that ends the episode and keeps its value at a
  time-out, which the trainer bootstraps. With `terminate_on_goal: false` the
  re-kick-off is paid like any other move of the ball: the scoring team gives
  back what the approach earned, and the goal reward is what remains.
- The term is two-sided: a team loses reward while the opponent moves the
  ball toward its goal (compare item 3 above).
- Pitches are randomized, 59–89 m between the goal centres in a sample of 32
  matches, so `w: 2` makes a kick-off-to-goal move worth roughly 60–90, under
  the 150 of a goal.

`flatten_obs` additionally zeroes NaN/inf and clips features to ±1e3: strong
kicks can destabilize MuJoCo, and the clip keeps diverged physics out of the
observation normalizer.

## Optional features

### Central value input (`central_state`)

rl_games' multi-agent central value path does not accept envs with
next-step autoreset, which envpool is. The single-agent path does: with
`central_state` set, `reset` and `step` return `{"obs", "states"}` and
`get_env_info` has a `state_space`, so `central_value_config` trains a
separate value network on `states`. Per row the state is:

| `central_state` | State | Width for two a side |
| --- | --- | --- |
| `team` (or `true`) | own observation, the teammate's, the opponent's kind (one-hot over the eight league types), the episode clock in [0, 1] | 2 x 113 + 8 + 1 = 235 |
| `full` | the same plus both opponents' observations | 4 x 113 + 8 + 1 = 461 |
| `kind` | own observation, the opponent's kind and the clock | 113 + 8 + 1 = 122 |

Measured on the 60% pitch, 98M frames from scratch, two seeds each, by the
share of the goals in 128 one-minute matches: `team` is level with the plain
critic head to head (49%) and 3 to 4 points behind it against two fixed
policies; `full` is 11 to 12 points behind on every measure. Measured on
the long run's final policy, the shared critic already explains 58% of the
return's variance, and of the inputs it lacks only the opponent's kind adds
to that (0.06). So the option is there for experiments; the shipped config
does not use it.

A central value network cannot be added to a trained policy as it is: its
values replace those of a critic the policy was trained with, and in the one
attempt (20M frames of warm-up for the new network) the policy fell to 19%
and 24% of the goals against its starting point.

## Results

Measured on a 32-core workstation with two GPUs, envpool 1.2.8. The
60%-pitch numbers come from a build of 1.2.8 with the pitch option as first
proposed upstream; the merged version places about one start in 90
differently on the small pitch, and a trained policy scores the same on
both builds. On the stock pitch the two builds are bit-identical.

### Speed and memory

| Set-up | Frames per second | Memory |
| --- | --- | --- |
| Shipped config, CPU only (8 simulation threads, 4 learner threads) | 22k | 12–23 GB |
| 256 matches, GPU learner, 20 simulation threads | 43k | 17 GB |
| 256 matches, eight runs side by side, 8 threads each | 30k–34k each | about 19 GB each |
| 2,048 matches (`horizon_length: 32`, `minibatch_size: 32768`), GPU learner, 28 threads | 87k–93k | 66–78 GB |

98M frames of the shipped recipe take 51 to 65 minutes with a GPU learner
when six to eight runs share the machine.

### A long run on the 60% pitch

One run of the recipe with 2,048 matches, stopped at 2.84B frames after
530 minutes. Scores are the first-goal game on the 60% pitch; the last
column is head to head against a 256-match run of the same recipe on the
same pitch.

| Frames | Against the scripted chaser | Against an idle team | Against the 256-match run at 98M frames |
| --- | --- | --- | --- |
| 98M | +0.43 | +0.70 | −0.09 |
| 197M | +0.58 | +0.80 | +0.03 |
| 524M | +0.62 | +0.93 | +0.14 |
| 1.05B | +0.64 | +0.93 | +0.19 |
| 1.57B | +0.66 | +0.94 | +0.21 |
| 2.10B | +0.74 | +0.97 | +0.28 |
| 2.84B | +0.71 | +0.95 | +0.35 |

Fast to about 800M frames, slow after. Played on the stock pitch, which it
never saw, the final policy scores +0.58 against the chaser and +0.88
against the idle team.

The final policy in uncapped play: 256 one-minute matches on the 60% pitch,
random spawns, the game continuing after every goal, action noise off.

| Opponent | Goals per minute, for : against | Share of the goals |
| --- | --- | --- |
| Idle team | 8.49 : 0.05 | 99.4% |
| Scripted chaser | 4.61 : 0.32 | 93.4% |
| The 256-match run at 98M frames | 3.38 : 1.62 | 67.5% |
| Its own checkpoint at 1.05B frames | 2.95 : 2.12 | 58.2% |
| Itself | 2.57 : 2.48 | 50.9% |

### What did not improve the trained policy

Each of these was tried on the final policy of the long run, as a copy
trained 100M frames further and scored on 512 uncapped matches against its
starting point. Continued with nothing changed, the policy takes 51% of the
goals from its starting point.

- **A smaller step.** `kl_threshold: 0.002` gives 53%, and the lead fades to
  51% over 300M more frames; at 0.0005 it holds at 52%. It is the one-off
  gain a learning-rate anneal gives at the end of a run, not a new slope.
- **A cost for conceding** (150): 48% at the old step, 51% at the small one,
  and no fewer goals conceded.
- **More action noise** (`min_sigma: 0.3`) and a half-size concede cost: both
  below the unchanged copy.
- **Playing only against itself.** Two copies trained against the frozen
  final policy alone reach 48% and 51% against it: this training finds no
  weakness in it.
- **A central value network**: see above.
- **Rewards for team play.** A reward for completed forward passes and one
  for standing between the ball and the own goal, at one to ten times a
  moderate weight, added to the trained policy and learned from scratch
  (30 runs): neither changed how much a team passes or covers, none made a
  team stronger, and the large weights made it weaker. They are not part of
  this code.

### What the trained team does, and what limits the numbers

- **Both players matter.** Two active players against one take 80% to 82% of
  the goals from the policy playing itself.
- **No passing.** The trained team completes 0.2 to 0.3 forward passes of
  3 m or more per minute, about one for every ten goals. Training spreads
  the two players out (8 m apart at the median, against 6 m at 98M frames);
  it does not produce a pass or a defender.
- **The spawn decides between equal teams.** Players and ball start at
  random places. When the final policy plays itself, the side that starts
  nearer the ball and with the ball nearer the opponent's goal scores 75% of
  the time. The median time from a spawn to the goal is 8 s.
- **Seeds differ.** Four seeds of the 256-match recipe at 98M frames take
  50%, 53%, 60% and 51% of the goals from the same two fixed policies, so
  two seeds per arm cannot establish a gap under about 5 points.
- **One comparison is noisy.** A head-to-head share from 128 one-minute
  matches is good to about ±3 points, from 512 to about ±1.

Monitoring note: in self-play the goal *difference* averages zero and league
opponents harden with the policy, so the training curves do not show
strength: the annealed run above declined in play while its curves looked
healthy. Score checkpoints against fixed opponents (`dmc_soccer_tools
tournament`) and against each other.
