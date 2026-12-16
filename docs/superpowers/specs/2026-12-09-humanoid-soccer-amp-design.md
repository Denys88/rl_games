# Humanoids that run in GPU soccer, with AMP

Date: 2026-12-09. Status (2026-12-11): the MimicKit AMP port is done (`docs/AMP.md`); the run stage is built
and trained (`docs/DMC_SOCCER_HUMANOID.md`, Results): at 2B steps the humanoids run at 3.4 m/s and fall once in
98 player-minutes; the speed towards the ball is 2.49 m/s against Goal 3's 2.5 (the ball now moves when
reached and the average includes the turns). Denys (2026-12-10): soccer training is next once they run and get
up; getting up is not trained yet. Where this document and the code
differ in names, the code has the port's: `infos['disc_obs']`, `fetch_disc_obs_demo`, `disc_obs_space`.

## Intent

Denys wants the humanoids of dm_control soccer to run like people, inside the soccer environment, as the base
for humanoid soccer. The running skill comes from motion capture through AMP (adversarial motion priors), "like
in the initial AMP research": the policy is trained from scratch and a discriminator rewards motion that looks
like the reference clips. The same policy then carries the skill into the soccer task.

## What Denys decided

- The GPU soccer (MuJoCo Warp, worktree `soccer-warp`), not the CPU `dm_soccer` wrapper.
- The CMU humanoid, the soccer environment's own humanoid walker.
- AMP, training from scratch (no pretrained controller).
- The AMP agent is MimicKit's, ported into rl_games, and that port comes first ("okay port mimicKit first",
  2026-12-09), before any humanoid soccer work.

## What was found

- The AMP code is in `github.com/Denys88/IsaacGymEnvs`, branch `main` (`isaacgymenvs/learning/amp_*.py`,
  `common_agent.py`, `replay_buffer.py`; his commits add an LSTM variant). No rl_games branch has AMP code; the
  old soccer branch `DM/sp_env` is BoxHead self-play without AMP. The fork is cloned for reference at
  `<scratchpad>/ige_fork/repo`.
- Denys said a later AMP implementation was used with his own CPU soccer (the envpool fork,
  `Denys88/envpool#1`, which has `HumanoidSoccer-v1`, and `rl_games#354` on top of it). Searched on
  2026-12-09 and not found: every branch and every pull request head of `Denys88/rl_games`, the envpool fork,
  his GitHub pull requests, the local repos and the shared machine hold no AMP agent. The later AMP code that
  does exist is MimicKit (`github.com/xbpeng/MimicKit`, Peng lab; cloned at `<scratchpad>/mimickit/repo`),
  which a June review on the shared machine (`docs/reviews/2026-06-10/13-mimickit-timechamber.md`) recommended
  porting: discriminator with its own optimizer and update loop, gradient penalty on demo and agent samples,
  K-step observation windows. Denys chose MimicKit.
- MimicKit runs on this machine: its data archive (motions, models, published training logs) is in
  `/mnt/d/ubuntu/git/mimickit_ref/MimicKit/data`, and a separate environment `~/venvs/mimickit` has the
  Newton version it was tested with (1.6.1; the main venv has 1.0.0). Its published log for the AMP steering
  humanoid reaches a test return of 168 and full 300-step episodes at 210M samples, 196 at 1.05B.
- The soccer humanoid is `CMUHumanoidPositionControlled`, the 2019 model: 56 position actuators with
  controls in [-1, 1], a free root joint.
- dm_control's CMU 2019 motion capture file fits that exact model, so no retargeting. It is downloaded
  (`venv/.../dm_control/locomotion/mocap/cmu_2019_08756c01.h5`, 466 MB, about 3.3 hours of motion, clips at
  dt = 0.03 s). Running, walking and turning clips are under subjects 009, 016, 035 and 127.
- MuJoCo Warp steps 2v2 humanoid soccer at about 96,000 agent steps per second on the 5090 (4,096 matches, 5
  substeps of 5 ms, small random controls, players standing or falling). It needs about 160 contacts per
  match in the buffers; with 120 the broadphase overflowed. That measurement used BoxHead's ball and pitch;
  the builder repeats it with the humanoid setup below before sizing a run.
- dm_control's own humanoid soccer (`soccer.load(walker_type=HUMANOID)`) does not use BoxHead's ball and
  pitch: it has a regulation ball (radius 0.117 m, 0.45 kg; BoxHead's is 0.35 m and 45 g), the mini football
  goal (`MINI_FOOTBALL_GOAL_SIZE`) and a pitch of 100 to 350 m2 per humanoid.
- The GPU sim today is BoxHead only: `ACTION_DIM = 3`, `WalkerType.BOXHEAD`, a root made of slide and hinge
  joints, BoxHead's own observations and spawn code.

## Goals

1. The GPU soccer sim runs CMU humanoids (`walker_type: humanoid`), BoxHead unchanged.
2. An AMP agent in rl_games, with the discriminator, replay buffer, losses and style reward of Denys's code.
3. **Run.** A humanoid trained from scratch runs to the ball on the soccer pitch with a gait that reads as the
   reference running. Measured: mean speed toward the ball of at least 2.5 m/s while the ball is more than 3 m
   away, mean time between falls of at least 20 s, and a video.
4. **Into soccer.** The same checkpoint continues with the soccer reward switched on (ball toward the goal,
   goals) and keeps the gait. Measured against the frozen run-stage checkpoint as the opponent (it chases the
   ball but does not aim): at least 65% of the goals over 1,024 one-minute matches, the mean style reward
   within 15% of the run stage's, and a video.

## Non-goals

- The league, opponent pools, 3v3, beating any trained opponent. That is the project after this one. (In
  the soccer stage the two players of a match share the learning policy; that is the only self-play here.)
- Getting up from the ground. A fallen player is put back on its feet by the environment.
- The LSTM and transformer variants of the AMP network. MLP first.
- Kicking style from kick clips. Only locomotion clips are used now.

## Anti-goals

- A humanoid that reaches the ball fast with a gait that is not human (shuffling, hopping, sliding): the task
  reward must not be allowed to win over the style reward.
- Breaking the BoxHead game or its tests.

## Approaches

Where the skill comes from:

- **A. AMP from scratch on the soccer pitch (chosen).** One policy, task reward plus style reward, trained in
  the soccer sim from the first step. This is what Denys asked for and what the AMP paper did for its
  target and dribble tasks. Nothing has to be moved between environments.
- B. Track the clips first (DeepMimic style), then distil or fine-tune in soccer. Gives the best motion
  quality, but needs a tracking environment, a second training stage and a transfer step.
- C. Train a runner with plain RL, record it, and use its rollouts as the AMP reference. No motion capture
  needed, but the gait of a plain-RL CMU humanoid is exactly the thing we are trying to avoid.

Where the AMP agent lives (my call):

- **Subclass today's `A2CAgent` (chosen).** The fork's `CommonAgent` is a copy of the 2022 training loop;
  rl_games has changed since. The agent overrides the rollout and the loss, and the discriminator maths
  (losses, gradient penalty, logit regularization, replay buffer, reward `-log(1 - sigmoid(logit))`) is carried
  over as it is. This keeps current features working (checkpoints, observers, compile).
- Copy the fork's agent files whole: quicker to start, but a second training loop to maintain.

## Design

### The sim: a walker behind the game

`dmc_soccer_warp_sim.py` gets a `walker_type` option (`boxhead` default, `humanoid`). What is BoxHead
specific moves behind a small walker object: the action size, where the root sits in `qpos` and `qvel`, how a
player is placed, which observations are read. The game code (goals, throw-ins, rewards) and the other-player
observations (ball, goals, teammates and opponents in the player's frame) are shared: the soccer task adds
the same sensors to any walker.

The humanoid plays with dm_control's own humanoid setup, not BoxHead's: the regulation ball, the mini
football goal, and the pitch sized by area per humanoid (for 1v1, 200 to 700 m2). My call: it is what the
soccer environment defines for this walker, and feet finding a small ball is the skill humanoid soccer needs.
So the ball radius, goal size, pitch range, spawn heights and clearances that are constants in the sim today
become values of the walker setup. `pitch_scale` keeps working on top of it.

For the humanoid:

- Actions: 56 controls in [-1, 1], passed to the position actuators.
- Control step 0.03 s (6 substeps of 5 ms) instead of BoxHead's 0.025 s, so one control step is one motion
  capture frame. My call; DeepMind's humanoid football used 0.03 s too.
- Observations: the walker's own (joint positions and velocities, body height, the world up axis in the body
  frame, the positions of hands, feet and head in the body frame, gyro, velocimeter, accelerometer) followed
  by the soccer observations in the same order as for BoxHead.
- Spawn: a random frame of a reference clip (pose and velocities), at a random place and heading on the pitch.
  This is AMP's reference state initialization.
- Fall: a player whose head or torso is below a height threshold has fallen. That player alone is put back on
  its feet at a new spot (a new reference frame); the match goes on. For the learner it is the end of an
  episode for that agent (`done`, and `terminate` so that the value is not bootstrapped).
- Contact and constraint buffers sized for humanoids, checked with the sim's existing overflow health check.

The vecenv `dmc_soccer_warp.py` exposes per-agent `done` for the humanoid (BoxHead's are per match), the AMP
observation in `infos['amp_obs']`, `infos['terminate']`, `fetch_amp_obs_demo(n)`, and
`amp_observation_space` in the env info: the interface Denys's agent already expects.

### The reference motion

A motion library loaded once from the CMU file: for a list of clips given in the config, the joint positions
and velocities, root position, orientation and velocities for every frame, and the body-frame positions of
hands, feet and head computed once on the CPU with MuJoCo's kinematics. It is held as tensors on the GPU and
serves both uses: spawn states and discriminator samples.

First clip list: the running, walking and turning clips of subjects 009, 016, 035 and 127. The builder picks
the exact list by looking at the clips' speeds and may trim standing starts.

### The AMP observation

As in the IsaacGym humanoid, for the CMU skeleton, with the heading removed so it does not depend on where the
player faces: root height, root orientation (6 numbers), root linear and angular velocity in the heading
frame, 56 joint positions, 56 joint velocities, and the 5 body-frame positions of hands, feet and head: 140
numbers a frame. MimicKit's discriminator looks at a window of 10 consecutive frames (0.33 s at its 30 Hz);
the window length is a setting of the environment and starts at 10 here too, 1,400 numbers in all. The same function computes it from the sim state and from
the motion library, and a test checks they agree on a reference frame placed in the sim.

### The agent

MimicKit's AMP, ported into rl_games as the `amp_continuous` algo (plan:
`docs/superpowers/plans/2026-12-09-mimickit-amp-port.md`). The policy side stays rl_games' PPO, so the
league, checkpoints, schedules and every network keep working. The discriminator side is MimicKit's: its own
network (MLP [1024, 512]), its own optimizer and update loop after the PPO update, gradient penalty on both
demo and agent samples, a replay buffer of past agent samples, its own observation normalizer, the style
reward `-log(1 - D)` times 2. The environment hands the agent a window of discriminator observations at every
step and reference windows on request. Starting values are MimicKit's `amp_task_humanoid_agent.yaml`: action
std 0.05 fixed, discriminator lr 2.5e-4, gradient penalty 5, logit regularisation 0.01, replay 200k, task and
style weights 0.5 and 0.5, horizon 32. The port is checked on MimicKit's own steering humanoid against
MimicKit's own agent before it is used on the soccer humanoid.

### Training

- **Run stage.** 1v1 worlds, both players are learners with the shared policy, walker contacts between players
  disabled so they do not block each other (the sim already has the option). Task reward: the player's speed
  toward the ball. When a player reaches the ball it knocks it on and keeps chasing, so the task is running
  and turning without any target of our own invention, and the observations are already the soccer ones.
- **Soccer stage.** The run checkpoint continues with the lean soccer reward that worked for BoxHead (speed to
  the ball, ball speed to the goal, goal), the style reward kept on, contacts between players enabled. Still
  1v1 with both players learning, attacking opposite goals. No passive or pinned player mode is built: a
  humanoid with zero controls just falls. The evaluation opponent is the frozen run-stage checkpoint, through
  the vecenv's existing frozen-policy opponent.

Each stage ends with the measurements under Goals and a video.

### Budget and stop points

My calls, for Denys to check:

- The run stage is a gate: the soccer stage starts only after Goal 3 is met.
- A run is up to 2 billion agent steps (about 6 hours at the measured speed). Up to 5 runs of tuning for the
  run stage, 3 for the soccer stage.
- If the run stage does not meet Goal 3 within that, stop and report with numbers and videos of the best
  run. A slower gait that reads as human (walking or jogging) is reported as a partial result, not passed off
  as done. Switching to approach B is Denys's decision, not the builder's.

### Testing

Unit tests on the CPU physics backend, as for BoxHead: the humanoid model builds and steps, a reference frame
placed in the sim reproduces the library's AMP observation, a fall is detected and only that player is reset,
observations and actions have the declared sizes, the BoxHead tests still pass. A short training smoke run of
the AMP agent (discriminator loss finite, style reward in (0, 1) range of its scale).

## Constraints

- Work in the `soccer-warp` worktree on top of the uncommitted GPU soccer. Nothing is committed or pushed
  unless Denys asks.
- Main venv (`mujoco` 3.12, `mujoco-warp` 3.12, `dm_control` 1.0.41); `LD_LIBRARY_PATH=/usr/lib/wsl/lib`.
- The local 5090 is the training machine.

## Left to the builder

- The shape of the walker object and how much of `Layout` and `observe` it takes over.
- The fall threshold, the spawn clearance for humanoids, the buffer sizes.
- The clip list and the number of matches per run (start from 4,096).
- Tuning of the weights and of sigma once the first run shows whether style or task dominates.

## Risks

- The 56-joint position-controlled humanoid may learn slowly under AMP from scratch. First levers: more weight
  on style, a smaller action scale around the reference pose, walking clips before running clips.
- Float32 Warp physics with many humanoid contacts may be less stable than the CPU reference; the health check
  will show it, and the fallback is more solver iterations at a cost in speed.
