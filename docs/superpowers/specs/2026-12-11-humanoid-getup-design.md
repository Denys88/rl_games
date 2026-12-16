# Humanoids that get up, before soccer

Date: 2026-12-11. Status: approved by Denys on 2026-12-11 ("Get-up first", approach A, from this document); being
built from `docs/superpowers/plans/2026-12-11-humanoid-getup-stage.md`.

Result (2026-12-11): goals 1 to 3 met on the fourth run (99.2% standing from fallen starts, nobody down after 60 s
left alone, 3.38 m/s over the ground); Denys passed goal 4 on the video the same day. 1.89B of the 4B steps used. Numbers in
`docs/DMC_SOCCER_HUMANOID.md`, "Getting up" under Results.

Changes made while building it (2026-12-11), after two runs in which nobody got up:

- A head-height term in the task reward (`reward.head_height`): lying still was a local optimum of the style
  reward, because the clips start lying still.
- The run checkpoint's normalisers are loosened before continuing (`loosen`): after 2B steps of running they
  clipped the height and tilt of a player on the ground.
- A share of episodes starts on frames inside the get-up clips (`demo_init_prob`), which this document had
  ruled out.
- After a third run that stalled with players sitting on the ground: an upward pull on the chest of
  recovering players, taken away over training (`recovery_assist`, `recovery_assist_steps`).
- The budget is counted in steps (4B in all), not in attempts: flat runs are stopped early.

## Why

Denys, 2026-12-10: "When they are running and getting up fine next step is soccer training". The run stage
(`docs/DMC_SOCCER_HUMANOID.md`) taught running. It did not teach getting up: a player that falls is lifted
back onto a frame of a running clip. In soccer a player that cannot get up is either out of the game after
its first tackle or keeps being lifted by the environment, which is not soccer.

Measured on the 2B run checkpoint with the fall rule switched off (2,048 players, 60 s,
`~/humanoid_soccer_runs/no_reset.py`): 24 players went to the ground and none of them got up again; 4 more
stumbled (head down to 0.85 m) and recovered within a second.

This document rests on my reading of "getting up" as standing up from the ground after a fall. I asked
Denys; he has not answered. If he meant only "up and running", this stage is not needed.

## Goal

The run-stage policy, continued, gets up from the ground and runs on, and still runs as it does now.

Measured with `evaluate` on 2,048 players, mean actions:

1. **Getting up.** Every player starts in a fallen state. At least 90% are standing (head above 1.0 m) within
   8 s and still standing 2 s later.
2. **Its own falls.** 60 s of the run task with falls left alone (nobody is lifted): players are upright at
   least 99.5% of the time and nobody is on the ground at the end. Today 24 of 2,048 are, and upright time
   is 99.4% only because falls are rare.
3. **Running kept.** On the run-stage measure (falls end the episode), speed over the ground at least 2.8 m/s
   and at least 300 s between falls. Today: 3.0 m/s and 1,555 s.
4. A video of a fall and a get-up that reads as a person getting up, not a twitch back to the feet.

## Non-goals

- Ball contact, kicking, goals: the soccer stage.
- Diving, tackling, or falling well.
- A separate get-up policy with a switch. One policy does both.

## Approaches

**A. ASE's recovery episodes, continued from the run checkpoint (my pick).** ASE (Peng et al. 2022,
`ase/env/tasks/humanoid_amp_getup.py`) teaches get-up inside the same training with three settings, and its
values are the starting point here:

- `fall_init_prob` 0.1: this share of new episodes starts from a fallen state instead of a reference frame.
  The fallen states are made once: the humanoid is dropped with a random orientation under random actions
  for 150 steps, and the end states are kept as a bank.
- `recovery_episode_prob` 0.2: when a player falls, its episode ends, and with this probability its next
  episode starts from where it lies instead of from a reference frame. (The first version of this document
  and of the code let the episode go on with its clock running; the review caught that ASE ends it, which
  gives every recovery a full clock and makes every fall a terminal.)
- `recovery_steps` 60: for this many steps after either event a fall does not end the episode. After that
  the fall rule applies again, so a player still on the ground is re-placed.

The discriminator's reference data gets the 7 CMU get-up clips (`cmu_subsets.GET_UP`, 46 s) beside the 57
jog and run clips. The task reward stays the speed towards the ball: lying still pays nothing, so getting up
is what the task reward asks for, and the get-up clips say how.

Costs: the clips take 5.4 to 7.7 s to get up, slower than ASE's, so `recovery_steps` has to be longer here
(start at 250 steps, 7.5 s). 46 s of get-up against 75 s of running may pull the running style; the share
of get-up windows among the reference samples is a setting to tune.

**B. The same, from scratch.** Removes the risk that a policy trained only on running cannot change, at the
price of the 100 minutes run 3 took, and it is the fallback if A stalls.

**C. Train get-up alone, then both.** A curriculum with no evidence it is needed. Not proposed.

A first because it is the cheapest test of the recipe, and continuing a checkpoint under a changed task is
what the soccer stage has to do anyway.

## What changes

- **Motion.** `MotionLibrary` today drops clips whose root goes below 0.7 m and the sim refuses reference
  clips that go below the fall thresholds. Two sets are needed: the clips players are placed on (jog and run,
  as now) and the clips the discriminator learns from (those plus get-up).
- **Sim.** A bank of fallen states built at start-up (drop, random orientation, random actions, 150 steps;
  settled states only). `fall_init_prob`, `recovery_episode_prob`, `recovery_steps` as settings, all 0 by
  default so the run stage is unchanged. A per-player recovery counter that masks the fall rule.
- **Vecenv.** A fallen start has no reference history: its discriminator window is filled with its own first
  frame. Statistics: time upright, get-ups completed, time from fall to standing.
- **Tools.** `evaluate` gains the fallen-start measure of Goal 1 and the "falls left alone" measure of Goal 2.

The policy's observation does not change (265 numbers), so the run checkpoint loads as it is.

## Risks

- **Fixed action noise.** The run stage uses MimicKit's fixed action std of 0.05. Getting up may need more
  exploration than that. If A and B both fail to get off the ground, the first thing to try is a larger std.
- **The fall rule when lying is normal.** Head below 0.9 m ends an episode today. With the counter masking
  it, the value function sees long episodes on the ground; time-outs must stay time-outs.
- **Clips against the model.** The get-up clips have the root 5 cm above the ground at their lowest, so the
  retargeted body is partly in the floor. They are only shown to the discriminator, never simulated, but the
  discriminator may learn to tell reference from simulation by that alone.
- **Dropped states.** A drop under random actions gives sprawls a person does not land in. ASE lives with
  that; recovery episodes from the policy's own falls cover the realistic ones.

## Budget and stop rule

Up to 1B player steps a run, up to 4 runs (A, then tuning or B). If Goal 1 is not met within that, stop and
report with numbers and videos. The soccer stage starts only when Denys says so.

## For the builder

Left open: the size of the fallen-state bank, how "settled" is tested, the head height that counts as
standing (1.0 m here: the fall rule is 0.9 m and the head never goes below 1.11 m in the jog and run clips),
and the share of get-up windows in the reference samples.
