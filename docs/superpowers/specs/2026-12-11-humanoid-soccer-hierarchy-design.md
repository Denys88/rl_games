# Humanoid soccer, 2v2: a command-following body and a team policy on top

Status: approved by Denys on 2026-12-11 ("1": the steering command; "2-if viktors machine is free use it", "if not use
5090"); stage L is being built (plan `docs/superpowers/plans/2026-12-11-humanoid-command-body.md`). First written as a draft
for Denys to approve. Read once by a fresh builder; its four questions (what commands
stage L trains on, which pitch, which steering reward, what the budgets count) are answered in the text. Follows the run stage and the get-up stage
(`2026-12-09-humanoid-soccer-amp-design.md`, `2026-12-11-humanoid-getup-design.md`), both passed.

## What Denys asked for

- The target is 2v2 self-play "like boxheads" (his words), not a single-player drill and not 1v1.
- Built as a hierarchy "similar to paper but with our pretraining like you just did": a low-level module that
  moves the body, frozen, and a high-level policy that plays on top of it, with the low-level coming from the
  running and get-up policy we have rather than from DeepMind's motor module.

Everything below this section that he did not say is my proposal.

## Why

The humanoids run at a ball (2.58 m/s towards it) and get up after a fall (99% within 10 s, median 1.1 s).
They have never touched a ball, never met another player's body, and have no notion of a goal. The BoxHead
work shows that 2v2 play can be learned by league self-play when each player controls two or three numbers.
A humanoid controls 56. The hierarchy gives the team policy a BoxHead-sized action and keeps the 56 joints
under a module that cannot forget how to run or get up while the game is learned.

## Goals

Two stages, each with numbers that say pass or fail. Measured as before: 2,048 players, mean actions, no
training help, three seeds for the headline numbers.

**Stage L, the body (low-level).** A policy that follows a command: a direction and a speed.

1. Speed: for commanded speeds from 1 to 4 m/s, the mean speed along the commanded direction is within
   0.5 m/s of the command, measured from 2 s after the command to its end.
2. Turning: 2 s after a new direction, at least 90% of players move within 20 degrees of it.
3. Stopping: on a command of speed 0, ground speed is below 0.3 m/s from 2 s on, and the player is standing.
4. Staying up: under the training mix of commands (below), with a ball that stays on the pitch and the other
   players' bodies solid, at least 300 s between falls; and with every player commanded at the ball at 3 m/s
   for 60 s, the way the scripted team of goal 7 will drive it, at least 120 s between falls.
5. Getting up: the get-up stage's measure, at least 90% standing from 8 s to 10 s after a start on the ground.
6. A video in which it runs, turns, stops and gets up like a person.

**Stage H, the team (high-level).** A policy that plays 2v2 through that body.

7. The interface works before anything is learned: a scripted team that commands "run at the ball, then at
   the goal" scores against an idle team at least once a minute.
8. The trained team takes at least 60% of the goals against that scripted team.
9. Players are upright at least 95% of the time in matches.
10. A video of a 2v2 match that reads as football: players go for the ball, move it towards the goal, score.

## Non-goals

- Passing and positional play. DeepMind report 8e10 steps for it; a day of this GPU is about 7e9 low-level
  steps. If it appears, good; it is not a gate.
- A deliberate kick. The players move the ball by running into it. The motion capture file has no kicks.
- A learned skill space (ASE) or tracked motor primitives (NPMP). See Approaches.
- 3v3 and larger; the stock full-size pitch.

## Anti-goals

- A team policy that wins by exploiting the body: making opponents fall by commands that the low-level
  follows badly, or scoring from players lying on the ball. Goal 9 guards the first.
- A low-level that follows commands but no longer looks like a person. The style reward stays in stage L.
- Training the low-level any further during stage H. It is frozen; if it is not good enough, stage L is redone.

## Constraints

- One RTX 5090, about 83k humanoid steps a second with 8,192 humanoids. Two trainings side by side fill the
  card; measurements are not run beside two trainings.
- The soccer humanoid of dm_control as it is: 56 position servos, control step 0.03 s.
- Reference motion: dm_control's CMU 2019 file only.
- Nothing is committed or pushed unless Denys asks.

## Approaches

For reaching 2v2:

- **A. Straight to 2v2** with the flat policy and the BoxHead reward. Least to build; four players who fall at
  the ball, contacts new at the same time, and no way to tell which of those failed.
- **B. Staged with the flat policy**: ball drill, 1v1 league, 2v2 league. My recommendation. Each stage has a
  gate; the risk is that soccer training wears away the running and the get-up.
- **C. A hierarchy**: a frozen low-level and a team policy on top. **Denys chose this.**

For what the team policy sends to the body:

- **1. A steering command**: a direction and a speed. Built by continuing the policy we have with MimicKit's
  steering task, which is already ported and validated. The team policy explores three numbers. No kick; the
  interface is designed, not learned. **Chosen**: Denys's "with our pretraining like you just did" fits this
  one only, since the other two start the low-level again from nothing. Denys confirmed this reading ("1",
  2026-12-11).
- **2. A learned latent (ASE)**: port MimicKit's ASE, retrain the low-level from scratch on the clips. As in the
  papers; about 1e10 samples in ASE's own paper, a 64-dimensional action for the team policy, and with
  locomotion-only clips little for the latent to hold beyond direction and speed.
- **3. Motor primitives from tracking (NPMP)**: a tracker per clip distilled into one module. The largest build;
  its payoff needs football motion capture.

## Stage L: the body

**The command.** Three numbers in the player's own heading frame: a unit direction (2) and a speed in
[0, 4] m/s. At speed 0 the direction means "stand facing this way".

**How commands are drawn in stage L.** The body must be trained on what the team policy and the scripted team
will send it, not only on tidy random commands: a body that passes its gates on those and falls at the ball is
found out only a GPU day later. The sampler may use what the policy cannot see. Each player's command source
is drawn anew every 1 to 5 s:
- 40%: a direction uniform over the circle, held;
- 30%: at the ball, re-aimed every step, as "run at the ball" will be;
- 15%: at another player, re-aimed every step;
- 15%: jitter, a new direction and speed every 5 steps (0.15 s), as an exploring team policy sends.
The speed is 0 with probability 0.15 and otherwise uniform in [0.5, 4] (jitter draws its own each time).

**What it sees.** Its own body (the proprioceptive part of today's observation, previous action included) and
the command. Not the ball, the goals or the other players: it has to work unchanged for any team size, and
anything it can see it can come to depend on.

**Reward.** Task and style, 0.5 / 0.5, as now.
- Task: MimicKit's steering reward as its code has it (`task_steering_env.compute_steering_reward` with
  `amp_steering_humanoid_env.yaml`): `0.7 * exp(-0.5 * |commanded velocity - root velocity|^2)`, zero when
  moving against the direction, plus `0.3 * max(0, facing . direction)`: the body faces where it is told to
  go. At speed 0 the against-the-direction rule is dropped and the facing term turns the standing player.
  Plus the head-height term of the get-up stage, unchanged.
- Style: the AMP discriminator. Reference motion widens from the 57 jog and run clips to all locomotion clips
  above 0.7 m/s (115, the set the run stage started from) plus the get-up clips, so that slow commands have
  walking to be like. Standing still has only the ends of the get-up clips as reference; if goal 3 fails for
  want of it, standing clips from the same file are added.

**Starting point.** The get-up stage's final policy. Its input changes (the world is replaced by the command),
so its first layer cannot be reused as it is. The builder chooses how to carry the weights over; one way that
needs no new learning to start with is to feed the command into the columns that today hold the ball's
position, as a ball placed far away in the commanded direction, since "run at the ball" is what the policy
already does. If carrying over costs more than it saves, train it from scratch with the same recipe
(2B steps for running, then the get-up recipe).

**What it trains among.** The soccer pitch with a ball that stays where it is pushed, and 2v2's other three
players with solid bodies, each following its own random command. Running into the ball and into people is
part of the task from the first step. Fallen starts and falls left lying as in the get-up stage; the pull on
the chest is available if getting up is lost, and is not expected to be needed.

**Player contacts.** On. Placement keeps players apart by a lying body's length, not a standing one's
(a deferred item of the get-up review). Constraint room is sized for four bodies on the ground.

## Stage H: the team

**The loop.** The env holds the frozen low-level. The team policy acts every 5 control steps (0.15 s): it
gives each of its players a command, the env runs the low-level for 5 steps on it, and returns the next
observation and the reward summed over those steps. The command is in the player's own frame; a speed below
0.25 m/s counts as 0.

**What the team policy sees.** The BoxHead soccer observation built for the humanoid's root: the ball's
position and velocity, both goals, the pitch corners, the teammate and the two opponents (position and
velocity), its own velocity, all in its own frame, plus one number per player it sees saying whether that
player is down. No joints.

**Reward.** Denys, 2026-12-11: "use Vikotr's reward setup". Viktor's current runs (`warp_runs/mix/mix90w1.yaml` on
his machine) use the weights of the shipped BoxHead recipe (`boxhead_soccer_2v2_warp.yaml`), and those are taken: 150 for a goal scored, nothing for
one conceded, the ball's speed towards the opponents' goal (0.5), the team's best speed towards the ball
(0.25, shared), a time cost (0.05 a step, per high-level step scaled to the same per-second rate). No style
reward: the motion belongs to the low-level.

**The game.** The BoxHead recipe's rules: the ball kept in by the field box, walls 2.5 m beyond the lines,
random spawns, 60 s episodes, play goes on after a goal. The pitch is dm_control's own for humanoids
(mini-football: for 2v2 between about 23 x 17 m and 43 x 32 m), at full size, `pitch_scale: 1.0`. BoxHead's
"60%" was measured on BoxHead's pitch, which is about 38 x 29 to 58 x 43 m at that scale: the humanoid pitch
is already smaller than that, and 60% of it would be 14 x 10 m, where a 4 m/s body is at a wall within
seconds. Stage L trains on the same pitch with the same walls. If goal 7 fails because the goal is too far
for a body that only bumps the ball, the first thing to try is `pitch_scale: 0.75`. A player that falls gets up by itself; one
that is still down after 10 s is put back on its feet where it is.

**Opponents.** The BoxHead league (`OpponentLeague`): snapshots of the learner's own past, an idle team, a
random team, and a scripted team, which here is the command-level script of goal 7.

**Algorithm.** `a2c_continuous` with the BoxHead config's settings (shared trunk 512-256-128, noise floor 0.2,
adaptive learning rate, gamma 0.995 per high-level step to be rescaled for the longer step: the builder sets
the value that gives the same horizon in seconds).

**Speed.** 2,048 matches are 8,192 humanoids: about 83k low-level steps a second before player contacts, so
about 16k team-policy steps a second over the four players, half of them the learner's: about 0.7B learner
frames a day. The BoxHead run was playable between 100M and 500M learner frames.

## Found while building stage L (2026-12-11)

- 2v2 costs twice as much per humanoid step as 1v1 (53k against 115k physics steps a second for 8,192
  humanoids): the cost is the size of a match's model, not the contacts. Stage L therefore trains in 1v1
  matches and gate 4 is measured once more in 2v2. Stage H will run at about half the speed assumed below:
  about 0.35B learner frames a day, not 0.7B. Its budget is looked at again in its own plan.
- The low-level reads its command as a point 5 m away in the commanded direction, the way its ball sensors
  would report a ball at rest there (position, velocity and turning in its own frame), plus the speed: 203
  inputs. The get-up policy's ball columns carry over, and it needs the point's velocity: it balances by it.
- dm_control's player-contact switch also switches each body's collisions with itself. The policy was trained
  without them and falls over its own limbs with them. The players are made solid to each other only
  (`self_contacts: False`).
- The players' walls stay 1.2 m beyond the lines, as the humanoid model has them, for stage L.
- Viktor's runs also set `own_half_prob: 0.9` (a start rule); for stage H's plan.

## dm_control's humanoid game against its BoxHead game (Denys, 2026-12-11: "check env setup in deepmind for humanoids")

Read from `dm_control/locomotion/soccer` (`load`, `pitch.py`, `soccer_ball.py`, `task.py`, `initializers.py`).
Stage H plays the humanoid game; the BoxHead recipe gives the reward and the league only.

| | BoxHead | Humanoid | Our humanoid sim |
| --- | --- | --- | --- |
| Pitch (full size) | 64 x 48 m to 96 x 72 m, any team size | 100 to 350 m2 a player: 2v2 is 23 x 17 m to 43 x 32 m | as dm_control |
| Goal | a third of the pitch's width (16 to 24 m) | fixed: 3.66 m wide, 1.22 m high | as dm_control |
| Ball | radius 0.35 m, 45 g | radius 0.117 m, 450 g, less damped bounce | as dm_control |
| Ball out of play | throw-in: put back at rest at 70 to 90% of where it left | the same; the field box is off by default | the field box keeps it in, no throw-in |
| After a goal (continuing game) | everyone and the ball are placed anew | the same | only the ball is placed anew |
| Start | uniform over the middle 60% of the pitch, standing | the same | middle 80%, on a clip frame |
| Players' contacts | on (default) | on, self-collision included | solid to each other, not to themselves |
| Episode | 45 s, a goal ends it by default | the same | 60 s planned, play goes on |
| Control step | 0.025 s | 0.025 s | 0.03 s (one mocap frame) |
| Reward | +1 scoring team, -1 conceding | the same | Viktor's shaped recipe |

What follows for stage H: the goal is 11 to 21% of the pitch's width, not a third, so goals are much rarer
than in the BoxHead runs and the dense terms carry more of the learning; gate 7's "a goal a minute" for the
scripted team is checked against a measurement before it is kept. Throw-in against field box, and placing
everyone anew after a goal, are settled in stage H's plan.

## Order of work and budget

1. Stage L: build, train, gates 1 to 6. Budget 2B low-level steps an attempt (about 7 hours of GPU), two
   attempts. Training the low-level from scratch (2B for running and 1.3B for getting up, as it took) does not
   fit one attempt: if carrying the get-up policy's weights over fails, that goes back to Denys.
2. The scripted team through the frozen low-level, goal 7. No training. This is the test of the interface.
3. Stage H: build, train, gates 8 to 10. Budget 0.7B learner frames an attempt (about a day of GPU: the
   league plays the other team, so the learner gets half of the 16k team-policy steps a second), two attempts.
   BoxHead's "playable between 100M and 500M" is in learner frames too.

At most about three GPU days if every attempt is used.

A stage that misses its gates within its budget stops there, with the best run's numbers and video, and the
decision goes back to Denys.

## Left to the builder

- How the get-up policy's weights are carried into the command-following network.
- The scripted team's exact rule.
- The contact and constraint room for four bodies, and placement distances.
- The discount for the longer high-level step.
- Where the frozen low-level lives in the code (inside the vecenv, as the league opponents do).

## Calls that are mine, not Denys's

- The command's range and how it is drawn (the mix aimed at the ball and at players, and the jitter); the
  low-level seeing nothing of the world; the facing term and what the direction means at speed 0.
- The pitch: the humanoid's own at full size, not 60% of it.
- The team policy acting every 0.15 s and seeing no joints.
- The BoxHead game and reward taken over unchanged.
- All the gates' numbers and the budgets.
- Putting a player back on its feet after 10 s down.
