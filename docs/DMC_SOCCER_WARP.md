# dm_control soccer on the GPU (MuJoCo Warp)

`env_name: dmc_soccer_warp` plays the BoxHead soccer game of [DMC_SOCCER_SELFPLAY.md](DMC_SOCCER_SELFPLAY.md)
with the physics in [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) and everything else
(spawns, goals, rewards, observations, the opponent league) in torch on the same device. It is the same
game as the envpool one: the same model, the same rules, the same policy input and reward, so a config or a
checkpoint moves between the two by changing `env_name`.

Experimental, like the envpool soccer env it mirrors. BoxHead walkers only.

## Install

```bash
pip install mujoco mujoco-warp warp-lang dm_control
```

dm_control builds the model (walkers, ball, pitch, sensors); nothing of it runs during training. Measured
with mujoco 3.12.0, mujoco-warp 3.12.0, warp-lang 1.16.0, dm_control 1.0.41 on an RTX 5090. envpool is not
needed. On WSL2, Warp needs `LD_LIBRARY_PATH=/usr/lib/wsl/lib`.

## Run

```bash
python runner.py --train --file rl_games/configs/dm_control/boxhead_soccer_2v2_warp.yaml

# two teams play 256 one-minute matches; a team is a checkpoint or chaser | keeper | zero | random | smart
python -m rl_games.envs.dmc_soccer_warp_tools play runs/.../nn/last.pth chaser \
    --matches 256 --pitch-scale 0.6 --field-box --player-margin 2.5
# one match rendered to mp4 (on the CPU backend)
python -m rl_games.envs.dmc_soccer_warp_tools video runs/.../nn/last.pth chaser --out match.mp4 \
    --seconds 30 --pitch-scale 0.6 --field-box --player-margin 2.5
```

The shipped config is the recipe of `boxhead_soccer_2v2_selfplay.yaml` with 2,048 matches in the game that
recipe settled on: a 60% pitch, the field box, walls 2.5 m beyond the lines, random spawns.

### env_config keys

The keys of the envpool env keep their meaning: `team_size`, `opponent` (`self`, `random`, `league`),
`league_types`, `league_ckpt_dir`, `league_refresh`, the reward weights (`goal_w_score`, `goal_w_concede`,
`vel_ball_w`, `vel_player_w`, `time_w`, `team_chase`, `dense_anneal_steps`, `dense_floor`,
`ball_potential_w`, `potential_gamma`), `central_state`, `max_episode_steps`, `seed`, and the game's
`pitch_scale`, `enable_field_box`, `player_margin`, `kickoff_prob`, `kickoff_ball_radius`,
`terminate_on_goal`, `time_limit`, `keep_aspect_ratio`, `disable_walker_contacts`. `goal_scale` is not
implemented. New here:

| Key | Default | Meaning |
| --- | --- | --- |
| `device` | `cuda:0` | where the matches run |
| `pitch_grid` | 8 | pitch sizes per axis that an episode draws from (see below) |
| `physics` | `warp` | `mujoco` steps the same game on the CPU with MuJoCo itself |
| `noslip_iterations` | the model's 5 | CPU backend only |
| `threads` | 1 | CPU backend only |
| `nconmax`, `njmax` | 12 and 40 per player | contact and constraint room per match |

## How it is built

- **`dmc_soccer_warp_sim.py`: the game.** `SoccerWarpSim` holds `num_matches` matches of `2 * team_size`
  players and keeps envpool's contract: per-player observations and rewards, per-match `terminated` and
  `truncated`, next-step autoreset. dm_control builds the model; it is compiled on the CPU once per pitch
  size, and each match carries its own pitch in the model's per-world fields.
- **Two physics backends behind one interface.** `WarpPhysics` steps all matches on the GPU, the control
  step recorded as one CUDA graph. `MujocoPhysics` steps the same matches on the CPU with MuJoCo, one
  `MjData` per match, and can run the model's noslip pass. It is the reference the GPU game is measured
  against and what the tests use, so they need no GPU.
- **`dmc_soccer_warp.py`: the vecenv.** `SoccerWarp` is `SoccerSelfPlay` in torch: the flat policy input
  in the same key order, the same reward, the same opponent modes and info keys. `TorchOpponentLeague`
  keeps the league's assignment and snapshot refresh and moves the snapshots' weights to the device.
- **`dmc_soccer_warp_tools.py`**: matches between two teams, and a match rendered to mp4.

A control step follows envpool's order: five times `mj_step2`, `mj_step1`, goal detection. So positions,
velocities and their sensors are those of the state returned, and the accelerometer is the last solve's,
as upstream.

## Where it differs from envpool

| Difference | Effect measured |
| --- | --- |
| No noslip pass on the GPU (MuJoCo Warp has none; the model asks for 5 iterations) | One control step from 4,000 reference states: the ball's velocity differs by more than 0.1 m/s in 379 of them, all with the ball pressed between players, ground and a wall. At game level nothing: see the table below |
| float32 physics | One control step against MuJoCo without noslip: ball velocity within 0.035 m/s in all 4,000 states (median 5e-7), player position within 0.8 mm |
| An episode's pitch is one of `pitch_grid`² sizes (cell centres of the size range), not a draw from the continuous range | not measured separately; the game-level numbers below use the default 8 x 8 |
| A spawn is rejected on distances (players 1.7 m apart, the ball 1.2 m from a player, both clear of the goal posts), not on the contacts of the spawned pose; the ball is spawned upright | none expected: the ball's orientation is not observed |
| A throw-in on a reduced pitch does not lift the ball over a player standing on the spot | only without the field box |
| A match whose state becomes non-finite, or whose velocities pass 10,000, is truncated, pays no reward on that step and is counted in `sim.diverged` | 0 in every run here; 2 of 15 runs of 524M frames on Viktor's workstation ended on a NaN reward before the reward was guarded |

Not differences: the observations (below), the rewards, the kick-off rule, the respawn after a goal
(limb velocities are kept, as upstream), the step cap and the next-step autoreset.

## Checks against the original

Reference: dm_control 1.0.41 with mujoco 3.8.1, `soccer.load(team_size=2, enable_field_box=True,
terminate_on_goal=False)`, four players chasing the ball with noise, 4,000 control steps.

- **Observations.** The reference's states loaded into the GPU game: every key a policy reads, and the two
  `stats_*` keys of the reward, agree with dm_control's own observations to 1.5e-4 at most (values up to
  320), most to 1e-5. The CPU backend reproduces the accelerometer to 9e-4 at most over one step (values up
  to 400).
- **One step.** The CPU backend with noslip reproduces dm_control's next state to 8e-5 in the ball's
  velocity. MuJoCo Warp reproduces MuJoCo without noslip as in the table above.
- **The game.** Policies trained on envpool (the long run and the earlier best policy of
  DMC_SOCCER_SELFPLAY.md), one-minute matches, 60% pitch, field box, random spawns:

| Match | envpool, as posted (256 matches) | GPU (1,024 matches) |
| --- | --- | --- |
| long run against the earlier best policy, 2.5 m margin | 46.4% of the goals, 2.12 : 2.45 a minute | 46.3%, 2.16 : 2.50 |
| earlier best policy against the scripted chaser, no margin | 91.5% | 92.2%, 4.09 : 0.35 |
| long run against the scripted chaser, no margin | 87.4% | 88.5%, 3.51 : 0.46 |

- **The noslip pass at game level.** The earlier best policy against the chaser on the CPU backend, 128
  matches, 2.5 m margin: with the model's 5 noslip iterations 91.0% (3.80 : 0.38 a minute), without
  90.8% (3.77 : 0.38). The GPU on the same game: 92.1% (4.08 : 0.35, 256 matches).

## Long runs

A match whose physics blows up (a state that is not finite, or a generalized velocity above 10,000) is
truncated, restarted and counted (`sim.diverged`, `sim.broken` for the last step), and the vecenv pays its
players nothing on that step: the dense reward is read off velocity sensors, which are NaN or of any size in
such a match. MuJoCo Warp also flags, per match, a contact or constraint buffer that overflowed. `SoccerWarpSim.health()` reports
both, and the vecenv prints a warning every 2,000 steps when either happened and stays silent otherwise.
The physics clock of a match restarts with its episode, since a float32 clock stops advancing after some
hours.

```bash
python -m rl_games.envs.dmc_soccer_warp_tools soak --matches 8192 --steps 60000 \
    --checkpoint runs/.../nn/last.pth --pitch-scale 0.6 --field-box --player-margin 2.5
```

`soak` plays 45 s episodes with a quarter of the matches under each of: uniform random actions, full-scale
actions of random sign, all players chasing the ball (pile-ups against the walls), and a checkpoint on both
sides. It counts non-finite matches, overflows, and players or balls more than 1 m outside the outer walls
or under the ground.

| Game | Match steps | Non-finite | Escaped | Overflow | Peak use of the contact buffer | Fastest ball |
| --- | --- | --- | --- | --- | --- | --- |
| 2v2, 60% pitch, field box, margin (8,192 matches) | 491.5M (142 days of play) | 0 | 0 | 0 | 8.6% | 52 m/s |
| 3v3, the same pitch, half the starts kick-offs (4,096) | 61.4M | 0 | 0 | 0 | 10.1% | 46 m/s |
| 2v2, stock pitch, throw-ins (4,096) | 61.4M | 0 | 0 | 0 | 7.1% | 42 m/s |

One match in the first run had a solve stop at its line-search limit; nothing else was flagged. The ball
rose to 48.6 m at most; the field box is 40 m high and open at the top, here as upstream.

## Speed

RTX 5090, 2v2, the game of the shipped config, opponent league. A frame is one step of one learner player
(two per match).

| Matches | Env step | Training, end to end | GPU memory |
| --- | --- | --- | --- |
| 2,048 | 334k frames/s | 275k | 3.4 GB |
| 8,192 | 728k | 604k | 6.2 GB |
| 16,384 | 921k | 758k | 10.0 GB |
| 32,768 | 1,038k | 851k | 17.9 GB |

"Env step" is `env.step` alone inside training (physics, game, the opponents' policies). The 2,048 row is
the median of a 524M-frame run; the others are the last 10 epochs of short benchmarks, so they may come in
somewhat lower over a long run. 3v3 does 446k / 355k at 2,048 matches and 979k / 780k at 8,192.

For comparison, envpool with 2,048 matches on 28 simulation threads and one GPU for the learner does 116k
in the env and 109k end to end (medians of Viktor's long run), so the GPU env trains 2.5 times faster at
the same number of matches and about 7 times faster at 16,384. Whether more matches per update learn
faster per hour was not tested.

MuJoCo Warp fact worth knowing: it places geoms welded to the world once, when its data is made, and does
not read their `geom_pos` again. A per-world pitch therefore writes `geom_xpos` and `geom_xmat` of the
static geoms itself (`WarpPhysics.set_pitch`). Before that fix every match played inside the first
pitch's walls and goals while the game looked for goals at its own pitch's, and a policy scored 1.45
goals a minute where it scores 4.08.

## The scripted team

`rl_games/envs/dmc_soccer_scripted.py` has `SmartTeam`, a hand-written team for one to three players a
side. It acts on the players' own observations, all matches at once on their device, and learns nothing.
It is a team name in the tools (`smart`, or `smart:FILE.json` for other parameters) and an opponent type
of the league (`league_types: [smart, ...]`).

```bash
python -m rl_games.envs.dmc_soccer_warp_tools play smart runs/.../nn/last.pth \
    --matches 1024 --pitch-scale 0.6 --field-box --player-margin 2.5
```

Every control step it:

1. Turns the team's egocentric observations into one field frame: players, ball and opponents with their
   velocities. The frame is exact (the goal sites give the axes and the player's own place). The velocity
   sensors are relative to the moving, turning player, so a seen velocity is the sensed one plus the own
   velocity plus the yaw rate times the offset.
2. Predicts the ball: straight, slowing by a constant, bouncing off the field box.
3. Makes the player who can be behind the ball soonest the striker. The striker picks a target (one of
   three parts of the goal by how clear the lane is, or a team-mate nearer the goal), runs at the ball on
   a curve that ends behind it on the line to the target, and drives through it.
4. Puts the rearmost of the others on the line from the ball to the own goal, where it steps into shots.
   With three, the third player keeps beside the ball.

Its numbers are in `PARAMS` (and `PARAMS_3` for what a team of three does differently). Each can be a
per-match tensor, which is how they were tuned: a cross-entropy search with 64 parameter sets times 64
matches in one batch, about a minute a generation. The 2v2 values come from 30 generations of one player
on an empty pitch and then 150 generations against the best envpool-trained network (`st6_kl05_long`, the
one the long run of DMC_SOCCER_SELFPLAY.md is measured against), the 3v3 values from 30 generations
against the 2v2-tuned team itself.

Results, one-minute matches on the 60% pitch with the field box, 2.5 m margin and random spawns; the
scripted team plays at home in half the matches:

| Team size | Opponent | Matches | Goals a minute | Share of goals | Won / drawn / lost |
| --- | --- | --- | --- | --- | --- |
| 2 | best envpool network (`st6_kl05_long`) | 2 x 2,048 | 2.58 : 1.96 | 56.9% | 2,229 / 719 / 1,148 |
| 2 | the long run's last network | 2,048 | 2.84 : 1.68 | 62.8% | 1,318 / 303 / 427 |
| 2 | GPU env, from scratch, 524M frames | 2,048 | 3.18 : 1.44 | 68.9% | 1,516 / 274 / 258 |
| 2 | scripted chaser | 2,048 | 3.82 : 0.26 | 93.6% | 1,883 / 155 / 10 |
| 3 | 3v3 pilot network (envpool, 3,000 epochs) | 2,048 | 4.25 : 0.57 | 88.2% | 1,976 / 56 / 16 |
| 3 | scripted chaser | 1,024 | 3.56 : 0.22 | 94.2% | 918 / 93 / 13 |

The first row is the opponent the parameters were tuned on; the other rows were not tuned on. On the CPU
backend (MuJoCo with its noslip pass), an earlier version of the parameters took 53.3% of the goals from
the best network as the home team and 57.1% as the away team, 128 matches each.

What the tuning and the measurements showed:

- Against nobody, the scripted pair scores 7.8 to 8.1 goals a minute (one scripted player alone 8.5)
  and the best network's pair 7.7 to 7.9. Both reach the ball about 2.9 s after a respawn. The network
  hits it faster (5.8 m/s against 4.3); 38% of its first touches go at the goal mouth and 43% of the
  scripted team's.
- In 43% of the goals against, the scripted team never touched the ball after the respawn (the network:
  26% of the goals it concedes): with random spawns the ball often lands next to one side's player. Much
  of that is a coin toss for both sides and limits how far any team can win.
- Players lock into each other, the ball and the walls. Before the team had a way out (a player that
  pushes for half a second without moving drives the other way for a moment), 14% of its matches against
  the best network froze for more than 15 s and 10% of the match time was spent frozen; with it, 2.6%
  and 4%. The share of goals did not change, the number of goals went up on both sides.
- Passing does not pay as written. In 2v2 the second player is a guard behind the ball, so there is
  nobody to pass to (0.5 completed passes of 5 m or more a minute against 0.4 accidental ones for the
  network). In 3v3 the tuner moved the third player from ahead of the ball to beside it, and more passing
  lost goals against the team's own copy (43.9% of the goals with the pass value raised, 52.0% with it
  lowered). The team of three completes about 0.9 passes a minute against the 3v3 network.
- Tried and removed, because the tuner left each switched off: treating a ball as carried when an
  opponent is on it, striking early from a poor angle when an opponent is about to arrive, a second
  player running at the ball, the guard leading the ball's motion, and the guard going forward when the
  team has the ball.
