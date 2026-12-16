# G1 soccer on mjlab: design

Status: approved by Denys on 2026-12-12 ("yeah reduced seems reasonable", on the controller learning at a reduced rate).

Supersedes `2026-12-11-humanoid-soccer-hierarchy-design.md` (the CMU humanoid with a frozen command-following
body and a team policy). That work stops at stage L; its code stays in the worktree, uncommitted.

## Intent

Denys wants 2v2 humanoid soccer that is a path to the real robot. So the player becomes the Unitree G1, with the
real motor limits and only the observations a real G1 can have, and the game is rebuilt as an mjlab task,
because mjlab's G1 model, motors, randomisation and noise are the ones its authors have run on hardware.

Denys's second point, 12 Dec: "why not set the right reward when you run 2v2, run to the ball is the part of the
reward anyway", and, when I asked what he meant: "I thought we will train controller then freeze/or reduce LR
on this parts of the weights and do regular run". So: stage 1 trains a **controller** (run, get up, go to the
ball); stage 2 is a **regular 2v2 run** on the game reward, like the BoxHead runs, with one network that starts
from the controller and whose controller weights are frozen or learn at a reduced rate. No command interface
and no separate team policy.

## Goals

Stage 0, the ground:

1. One mjlab scene holds four G1s, a ball and a pitch, and rl_games trains on it with `amp_continuous`.
2. Its speed is measured on the idle 5090 at 1, 2 and 4 robots a scene.

Stage 1, pretraining (one G1 and a ball a scene):

All measured in the stage 1 task itself: a ball that stays in play and two empty goals.

3. The G1 runs: it reaches a ball 5 m away, on average faster than 1.5 m/s (the number is my call).
4. It gets up: of players that start lying, at least 90% stand from 8 s to 10 s.
5. It stays up with the ball at its feet: at least 120 s between falls, nobody put back.
6. It moves the ball: at least one goal a minute into either empty goal (my call; a low bar, it only shows
   that the ball is not an obstacle).
7. A video Denys passes.

Budget: 3B steps an attempt, two attempts, then the decision goes back to Denys. If running and getting up
stall when learnt together, the stage may be split (run first, get-up second), as for the CMU humanoid.

Stage 2, the game (2v2):

8. The trained team scores at least 60% of the goals against the stage 1 policy (which runs at the ball and
   pushes it at a goal, but has never met another player).
9. Players are upright at least 90% of the time over whole matches, with nobody put back.
10. A video Denys passes.

Stage 3, towards the robot:

11. The stage 2 policy, trained on for at most 1B steps with a motor delay and with noise and delay on the
    game observations, keeps goals 8 and 9 within 10 points.
12. It plays the same in plain MuJoCo on the CPU (another integrator loop than the one it trained in), and
    exports to ONNX.

## Non-goals

- Running on hardware. Stage 3 ends at a policy that is ready to be tried; trying it is a new project.
- Perception. The positions of the ball and the other players are given to the policy, as a localisation
  system would give them (with noise and delay in stage 3). No cameras.
- 3v3 and larger; pitches of several sizes; kicks learned from soccer mocap (there are no such clips).
- The CMU humanoid, the command interface, the hierarchy.

## Anti-goals

- A policy that needs what the robot cannot measure (its linear velocity, its height) or torques beyond the
  motors' limits.
- Players put back on their feet. A player that is down stays where it lies, in training, in measures and in
  videos (Denys, 12 Dec).
- Motion that jitters or looks like nothing in the clips: the style reward and an action-rate penalty stay on
  through stage 2.
- Scoring from the ground: a goal with the scorer's team all down is not what goal 8 means; goal 9 guards it.

## Constraints

- One RTX 5090. Viktor's cards when he offers them.
- mjlab 1.6.1 needs mujoco and mujoco-warp 3.11; the project's main venv has 3.12 for the BoxHead and CMU
  sims, and its mjlab 1.2.0 does not run there. The G1 work has its own venv, `~/venvs/mjlab_g1`
  (torch 2.15, numpy 2.2). The rl_games code it uses must run in both.
- The G1 as mjlab has it: 29 joints, position targets through PD motors with torque limits (5 to 139 N m),
  control at 50 Hz (0.005 s x 4).
- Reference motion: the 40 LAFAN1 clips retargeted to the G1 (30 frames a second: root position, root
  quaternion, 29 joints), in `/mnt/d/ubuntu/git/supermimic_ref/data/lafan1_retarget/g1`.
- Nothing is committed or pushed without Denys's word. Videos are H.264.

## Approaches

For the robot and the simulator (Denys chose B):

- **A. The G1 inside our own soccer sim.** Keeps the game, the tools and the tests; the randomisation, noise
  and delays would be mine and unproven on hardware. My recommendation.
- **B. The game rebuilt as an mjlab task.** The real-robot machinery comes with mjlab; the game, the wrapper
  and the tools are written again. **Denys chose this.**
- **C. mjlab's walking policy as the legs**, a get-up skill beside it, a team policy on top. Closest to what
  runs on G1s today; no AMP, two skills to switch between.

For the policy (Denys's message of 12 Dec, as I read it):

- **Hierarchy** (the design of 11 Dec): a frozen body that follows a direction and a speed, and a team policy.
  The body cannot see the players it runs into, and the game reward only starts in the second stage.
- **One policy**, pretrained on running and getting up, continued in 2v2 on the game reward. It sees the
  other players; the reward is right from the first 2v2 step. The risk is that the game training wears away
  the gait and the get-up.
- **One policy with a protected controller** (Denys, 12 Dec): the same, and in the 2v2 run the weights that
  came from stage 1 are frozen or learn at a reduced rate, while the weights that are new in stage 2 learn at
  the full rate. That is the guard against the risk above, beside the style reward and goal 9. **Chosen.**

## The design

### The scene

- A flat pitch with a wall around it and two goals, as fixed geoms; four G1 entities (`home_0`, `home_1`,
  `away_0`, `away_1`); a ball, radius 0.11 m and 0.43 kg (a size 5 ball).
- Pitch 14 m x 10 m, goals 2.6 m wide and 1.2 m high: my call, about dm_control's smallest 2v2 pitch scaled
  to a player of 1.3 m. One size.
- Players are solid to each other and to themselves (mjlab's full collision preset for the G1).
- Stage 1 uses the same scene with one G1; the three others are absent.

### What the policy sees (per player)

Only what a real G1 has, with mjlab's noise:

- gyro, direction of gravity, 29 joint angles, 29 joint speeds, its last action; the last 5 steps of these
  (my call: without a velocity sensor the policy has to feel its speed from a short history);
- the game, in the player's own heading frame: the ball's position and velocity, each other player's
  position, velocity and heading, both goals, and the distance to the four walls. On the robot these come
  from localisation. A player that is absent (stage 1) reads as zeros with a "present" flag of 0, so the
  network keeps its shape from stage 1 to stage 2.

Not seen: its own linear velocity and height. mjlab's walking task gives the policy a noisy linear velocity;
I leave it out because the robot has no such sensor (my call).

The value function sees more (true velocities, heights, contacts): it is not needed on the robot.

### What it does

29 joint targets around the standing pose, scaled as mjlab scales them for the G1.

### Style (AMP)

- The discriminator sees what MimicKit's sees, 10 frames: root height, root orientation, root velocities
  in its frame, joint angles and speeds, the positions of the feet, hands and head. Sim only.
- Reference clips: walk 12, run 4, sprint 2, fallAndGetUp 6, resampled to 50 Hz, body positions by forward
  kinematics. The dance, fight and jump clips are left out; whether `fightAndSports` holds anything like a
  kick is for the builder to look at.

### Reward

Stage 2, per player: Viktor's weights (his `mix90w1` run): 150 for a goal scored, 0 for one conceded,
0.5 x the ball's speed towards the opponents' goal, 0.25 x the speed towards the ball of the team's player
closest to it, 0.05 a step for the time term, all scaled by 0.1; gamma 0.995. Beside it the style reward at
equal weight, and mjlab's penalties for action rate and joint limits.

Stage 1: the same terms with nobody else on the pitch: run to the ball, move it to a goal (either one).

Three calls of mine on the reward:

- **Balance with the style reward.** Viktor's numbers are for a game without a style term: with his 0.1
  scale, running at the ball at 2 m/s pays about 0.05 a step, and the style reward is of order 1. At equal
  weights the style would outweigh the game ten times or more, and the policy would stroll like the clips and
  ignore the ball. So Viktor's ratios between the game terms are kept, and the style weight is set so that a
  player running at the ball earns about as much from the game as from the style; the starting point is
  tuned in stage 1 against the video.
- **Being upright is paid.** A term for the height of the head (mjlab's upright term or ours), as in the CMU
  get-up stage: without it lying still is a place where the style reward is content (the get-up clips spend
  15% to 54% of their frames on the floor).
- **A helping pull is allowed in stage 1 only**: the upward pull on the chest that taught the CMU humanoid
  to get up, annealed to zero before any goal is measured. It moves nobody anywhere; if Denys reads "nobody
  put back" as excluding it, stage 1 goes without and goal 4 is at risk.

Clips may be trimmed and reweighted (fast running is a few percent of the frames; three walk clips go to the
floor).

### Episodes

- A match lasts 30 s (my call), then the whole scene starts anew. After a goal only the ball is put back; play
  goes on.
- Nobody is put back after a fall, and a fall does not end anything.
- Starts: on reference frames of the clips; 20% lying, from a bank of fallen states gathered by dropping
  players (as for the CMU humanoid), so that getting up is practised from the first step.

### rl_games side

- `MjlabSoccerVecEnv`: every player is an actor of one shared policy (four a scene), with the AMP hooks
  (`disc_obs`, reference windows).
- Stage 2 self-play as for BoxHead: the away team is played by a league of earlier checkpoints.
- The protected controller. The stage 2 network is the stage 1 network with more inputs (the other players):
  the new first-layer columns start at zero, so that at its first step it plays exactly as the controller
  does. The optimiser has two groups: the weights that came from stage 1, with `controller_lr_scale` times the
  learning rate, and the new ones (the new input columns, and the value function, which has a new reward to
  learn) at the full rate. `controller_lr_scale: 0` freezes the controller. My call for the first run: 0.1,
  not 0: with the controller frozen the only way the game can change what the robot does is through the new
  input columns of one layer, which may be too little to learn to turn towards a goal or to avoid a player.
  If the gait or the get-up wears away at 0.1 (goal 9), the next run is at 0.
- Tools: a measure (falls, time upright, get-ups, goals; nobody put back) and a video tool (H.264).

### Speed

Measured on the idle 5090 (goal 2, 12 Dec; physics and game, every robot driven by random actions): one G1 a
scene: 228k robot steps a second at 4,096 scenes, 351k at 8,192, 482k at 16,384. Four G1s a scene: 109k robot
steps a second at 1,024 scenes, 163k at 2,048, 236k at 4,096. So four in a scene cost about twice per robot
what one alone costs (the throwaway spike, run beside a training, had suggested no extra cost). Two robots a
scene were not measured: the scene has the solo and the 2v2 layouts only. Table in `docs/MJLAB_G1_SOCCER.md`.

### Stage 3

mjlab's randomisation for the G1 (floor friction, encoder bias, centre of mass, pushes) and its noise on the
robot's own sensors are on from stage 1: they are cheap and the policy should never learn without them. Stage
3 adds a motor command delay and noise and delay on the game observations, trains on, and runs the checks of
goals 11 and 12.

## Left to the builder

- How the pitch, the goals and goal detection are expressed in mjlab's managers.
- The exact discriminator features and the choice among mjlab's reward penalties.
- Network size, PPO and AMP settings (start from the CMU get-up config).
- How the league code of BoxHead is attached.

## Order of work

Two plans. First stages 0 and 1; stage 2 gets its plan when goals 3 to 7 are passed; stage 3 after stage 2.

## Settled with Denys

- "One policy" and a solo stage 1: yes, as "train controller, then freeze or reduce LR on those weights and
  do a regular run" (12 Dec).
