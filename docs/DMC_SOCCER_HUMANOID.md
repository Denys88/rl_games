# dm_control soccer with CMU humanoids on the GPU

`env_name: dmc_soccer_warp` with `walker_type: humanoid` in `env_config` runs dm_control's humanoid soccer
(the position-controlled CMU humanoid, the regulation ball, the mini football goal) in
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), for training with `amp_continuous`
([AMP.md](AMP.md)): the style reward comes from a discriminator trained on CMU motion capture clips.

Experimental. The BoxHead game of [DMC_SOCCER_WARP.md](DMC_SOCCER_WARP.md) is untouched; the humanoid has its
own sim and vecenv on the same two physics backends.

## Install and run

```bash
pip install mujoco mujoco-warp warp-lang dm_control h5py opencv-python   # opencv: only for `video`
python runner.py --train --file rl_games/configs/dm_control/humanoid_soccer_run_amp.yaml

python -m rl_games.envs.dmc_soccer_humanoid_tools evaluate --config CONFIG.yaml --checkpoint CKPT.pth
python -m rl_games.envs.dmc_soccer_humanoid_tools video --config CONFIG.yaml --checkpoint CKPT.pth --out run.mp4
python -m rl_games.envs.dmc_soccer_humanoid_tools getup --config CONFIG.yaml --checkpoint CKPT.pth        # everybody starts on the ground
python -m rl_games.envs.dmc_soccer_humanoid_tools left_alone --config CONFIG.yaml --checkpoint CKPT.pth   # nobody is put back after a fall
python -m rl_games.envs.dmc_soccer_humanoid_tools loosen --checkpoint CKPT.pth --out LOOSE.pth            # normalisers that follow new data
```

The reference motion is dm_control's CMU 2019 file (`cmu_mocap_data.get_path_for_cmu('2019')`, 466 MB,
downloaded by dm_control on first use). It was made for this very model, so nothing is retargeted. On WSL2,
Warp needs `LD_LIBRARY_PATH=/usr/lib/wsl/lib`.

## How it is built

- **`dmc_soccer_motion.py`: the reference motion.** `MotionLibrary` loads clips of the CMU file as tensors.
  By default it takes subjects 009, 016, 035 and 127 and keeps the clips that move (mean speed at least
  0.7 m/s) and stay upright: 115 clips, 273 s, of which 45 walks, 33 jogs and 37 runs (3 to 4.5 m/s).
  `amp_frame` turns a humanoid state into the discriminator's frame, for the library and the sim alike.
- **`dmc_soccer_humanoid_sim.py`: the game.** `HumanoidSoccerSim` steps `num_matches` matches. A match never
  ends. Each player has its own episode: it ends when the player falls (head below 0.9 m or root below
  0.55 m) or reaches its time limit, and that player alone is put back on a frame of a reference clip, pose
  and velocities, at a new place and heading. A goal puts the ball back at a random spot; so does a player
  reaching the ball when `ball_reach_radius` is set, which turns the game into running from ball to ball.
- **`dmc_soccer_humanoid.py`: the vecenv.** Every player is an actor of one shared policy. It keeps each
  player's last 10 discriminator frames and hands them to the agent (`infos['disc_obs']`, 1,400 numbers),
  serves reference windows (`fetch_disc_obs_demo`), and resets within the step (`autoreset_mode: same_step`).
- **`dmc_soccer_humanoid_tools.py`**: `evaluate`, `video`, `getup`, `left_alone` and `loosen`.

### Getting up

Off by default; `humanoid_soccer_getup_amp.yaml` turns it on. It is ASE's recipe (Peng et al. 2022,
`humanoid_amp_getup.py`):

- **Fallen states.** At start-up every player is dropped from 1 m with a random orientation under one random
  action, for 150 steps; those that end on the ground and at rest are kept (`sim.fall_bank`, up to
  `fall_bank_size` states).
- **Fallen starts.** With probability `fall_init_prob` a new episode starts from one of those states instead
  of a reference frame. Its discriminator window is its own first frame, repeated.
- **Players left lying.** A fall always ends the episode, as a terminal. With probability
  `recovery_episode_prob` the player is not put back on a reference frame: its next episode starts where it
  lies, with a new clock, and its discriminator window goes on.
- **The recovery counter.** In both cases the fall rule is held off for that player for `recovery_steps`
  steps. If it is still down when they run out, that is a fall again, with the same draw.
- **Reference data.** `demo_clips: get_up` adds the 7 CMU get-up clips (47 s, lying to standing) to what the
  discriminator learns from, `demo_share` of the reference windows.
- **A pull that is taken away.** `recovery_assist: 1.5` pulls a recovering player up by the chest until its
  feet are under it, from where standing up is easy; `recovery_assist_steps` takes the pull away over training,
  so the policy has to do more and more of the lifting itself. The schedule is kept in the checkpoint: a
  continued run goes on where it was. The pull has no damping: above 1.0 of the weight it bounces a body that
  does nothing between 0.35 and 1.2 m of head height, so while it is that strong the report line's falls,
  get-ups and upright share are the pull's as much as the policy's, and doing nothing earns 0.7 of the
  head-height reward. Judge a policy with the tools, which give no pull. Without it nothing in the reward leads from the ground
  to a crouch: lying still and sitting up are both local optima.
- **Starts inside those clips.** With probability `demo_init_prob` a new episode starts on a frame of a
  get-up clip, with the clip's frames as its window and the fall rule held off as for a fallen start. The
  policy meets the end of the motion first and works back. The clips' lowest frames are up to 5 cm in the
  floor; the physics pushes the body out within a few steps.

`sim.fallen` is the players whose episode ended by a fall, `sim.left_lying` those of them that stay where
they are. The statistics count every time a player goes down, also while the rule is held off (`falls`), the
players put back after a fall (`resets_by_fall`), the share of steps players were not down
(`upright_fraction`) and the get-ups (a player that was down has its head above 1 m again).

A control step is 0.03 s (6 physics steps of 5 ms): one motion capture frame.

### Actions and observations

Actions are dm_control's: 56 position targets in [-1, 1] over each joint's range, in the model's actuator
order (alphabetical, not the joint order). With `action_center: mean_pose` the policy's output is added to the
controls of the reference clips' mean pose before the clamp, so a zero action is an upright pose.

The policy input, 265 numbers for 1v1: joint angles (56) and velocities (56), root height, the world's up
axis in the root frame, the positions of hands, feet and head in the root frame (15), gyro, velocimeter, the
previous action (56, as the policy gave it, zero when the player has just been placed); then the soccer part: the ball's position and velocities, eight pitch landmarks, and
for every other player its position, velocity, orientation and end effectors. The soccer part is in the
frame the model's own soccer sensors use (the root body's inertial frame). The accelerometer is left out: it
keeps the value of the last solve, so it is stale after every re-placement.

### The discriminator's frame

140 numbers, none of which depends on where the humanoid stands or faces: root height; the root's rotation
with the heading removed (6); its linear and angular velocity in the heading frame; joint angles and
velocities (56 each); hands, feet and head relative to the root in the heading frame (15).

### env_config keys

| Key | Default | Meaning |
| --- | --- | --- |
| `walker_type` | `boxhead` | `humanoid` selects this env |
| `team_size` | 1 | players a side |
| `disable_walker_contacts` | True | players pass through each other |
| `episode_seconds` | 10 | a player's time limit |
| `fall_head_height`, `fall_root_height` | 0.9, 0.55 | a player below either has fallen |
| `action_center` | `mid_range` | what a zero action means: the middle of every joint's range (dm_control's convention, a deep crouch) or `mean_pose`, the mean pose of the reference clips |
| `ball_reach_radius` | 0 (off) | when a player's root comes within this many metres of the ball, the ball is put somewhere at least 4 m from every player |
| `fall_init_prob` | 0 | share of episodes that start on the ground |
| `recovery_episode_prob` | 0 | share of falls after which the player is left lying: its next episode starts there |
| `recovery_steps` | 0 | steps the fall rule is held off for a player after either; required with the two above |
| `fall_bank_size` | 1024 | fallen states kept for the fallen starts |
| `demo_clips`, `demo_share` | none, 0.3 | clips beside the placing ones (`get_up`, or a list of names) and their share of the discriminator's reference windows |
| `demo_init_prob` | 0 | share of episodes that start on a frame of the `demo_clips` |
| `recovery_assist`, `recovery_assist_steps` | 0, 0 | an upward pull on the chest of a player whose fall rule is held off, as a share of its weight: whole with the head at 0.5 m or lower, gone at 1.0 m. Taken away linearly over `recovery_assist_steps` env steps (0: it stays). The tools measure without it |
| `recovery_assist_adapt` | none | instead of `recovery_assist_steps`: `{upright, step, every}` lowers the assist by `step` every `every` env steps, but only if at least `upright` of the player steps since the last decision were not down |
| `disc_obs_steps` | 10 | frames in the discriminator's window |
| `reward` | `speed_to_ball: 1.0, speed_cap: 4.0, head_height: 0` | task reward `speed_to_ball * clip(v / speed_cap, 0, 1)`, `v` the speed towards the ball, plus `head_height * clip((h - 0.1) / 1.0, 0, 1)`, `h` the height of the head: nothing on the ground, the full weight on one's feet |
| `motion` | the rule above | `MotionLibrary` arguments: `subjects` (quote them: YAML reads `016` as a number), `clips`, `min_mean_speed`, `min_root_height`, `path` |
| `pitch_scale`, `pitch_grid` | 1.0, 4 | pitch of 100 to 350 m2 a player, scaled; sizes per axis a match draws from |
| `physics` | `warp` | `mujoco` steps the same game on the CPU (tests, video) |
| `nconmax`, `njmax` | 32 and 100 a player | contact and constraint room per match. Players lying on the ground need more constraints: up to 315 a match for two, so the get-up config sets `njmax: 400` |
| `report`, `health_every` | False, 2000 | print falls and speed every so many steps |
| `seed`, `device` | 0, `cuda:0` | the env's own random stream (spawns, reference windows) and where it lives |
| `noslip_iterations`, `threads` | None, 1 | CPU physics only: MuJoCo's noslip pass (default 5 iterations) and stepping threads |
| `impratio` | None | ratio of friction to normal contact impedance, MuJoCo's `opt.impratio` (None: the model's own 1.0), for both kinds of physics; above 1 makes a planted foot hold on the GPU physics, which has no noslip pass. See [Feet sliding on the GPU physics](#feet-sliding-on-the-gpu-physics) |
| `ball_damp_ratio` | 0.3 | damping ratio of the ball's contacts with the ground, the walls and the players: lower is livelier. 0.3 gives back about a quarter of a 2 m drop, 0.2 about 0.4, 0.1 about 0.6; 0.4 is dm_control's regulation ball unchanged (about a sixth). At least 0.02. See [The ball's bounce](#the-balls-bounce) |
| `cuda_graph` | True | replay the control step as one CUDA graph |

## Facts about the model worth knowing

- The root body's axes are x sideways, y up, z forward.
- In the motion file, `velocity` is the root's world velocity and `angular_velocity` is in the root's own
  frame (MuJoCo's free joint convention). A frame's velocities integrated over 0.03 s give the next frame.
- Reference frames sink into the ground by up to 12 cm. The contact pushes the feet out softly; no fix is made.
- The servos are soft (kp 20 to 150 N m/rad). A reference pose held as targets falls in about 0.4 s.
- The ball's body origin is its lowest point, not its centre.
- The pitch has four wall planes 1.2 m beyond the field lines that the players collide with. The goal frame
  is solid.
- The model's soccer sensors measure in the root body's inertial frame, not the root body frame.

## Feet sliding on the GPU physics

dm_control's model asks for MuJoCo's noslip pass (5 iterations). MuJoCo Warp 3.12 has no such pass, so with
`physics: warp` the env runs without it, and a foot that carries weight creeps under a horizontal load: 5 to
35 mm/s under a pull of 0.2 to 0.8 of body weight, where the noslip pass holds it to about 0.1 mm/s. Raising
`impratio` (the model's friction cone is already elliptic) reduces the creep in proportion: 10 gives about
10 times less, 100 about 100 times less. MuJoCo's [modeling guide](https://mujoco.readthedocs.io/en/stable/modeling.html)
names elliptic cones with impratio 10 as the value to start from, and 10 to 100 for legged locomotion.

The set-up: the model stands on its position servos with its trunk kept from turning, and a horizontal pull
forward on its two feet, given as a share of its body weight, tries to slide them (foot against pitch has
friction 1.0, so every pull below 1.0 should be held). Measured is the sliding speed at the foot contacts along
the pull, on CPU MuJoCo, with the solver's tolerance at 0 for the rows without the noslip pass.

Columns: the pull as a share of body weight. Cells: the sliding speed in mm/s; 0 is a foot that holds.

| setting | 0.2 | 0.4 | 0.6 | 0.8 |
|---|---|---|---|---|
| noslip 5, impratio 1 (dm_control's own) | 0.0 | -0.1 | 0.0 | 0.1 |
| noslip 0, impratio 1 | 5.3 | 15.3 | 26.8 | 35.5 |
| noslip 0, impratio 10 | 0.7 | 1.5 | 2.7 | 3.6 |
| noslip 0, impratio 20 | 0.4 | 0.8 | 1.3 | 1.8 |
| noslip 0, impratio 50 | 0.2 | 0.3 | 0.5 | 0.8 |
| noslip 0, impratio 100 | 0.1 | 0.2 | 0.3 | 0.4 |

On MuJoCo Warp the foot bodies moved 5.0 / 16.3 / 27.9 mm/s at impratio 1, 1.2 / 1.5 / 2.8 at 10,
1.1 / 0.7 / 1.3 at 20 and 1.1 / 0.1 / 0.1 at 50, at pulls of 0.2 / 0.4 / 0.6: equal to the CPU at tolerance 0,
whose foot bodies moved 5.0 / 16.3 / 28.0, 1.2 / 1.5 / 2.8, 1.1 / 0.7 / 1.3 and 1.1 / 0.1 / 0.1 mm/s.

- **On the CPU, keep the noslip pass.** With `physics: mujoco` leave `noslip_iterations` at its default; with it
  the contacts slid 0.1 mm/s or less at impratio 10 and 20, and 0.15 or less at 50. With `noslip_iterations: 0` and the model's solver
  tolerance (1e-8) the solver stops early and a higher impratio can make the sliding worse: at a pull of 0.2,
  6.4 mm/s at impratio 1, 7.8 at 10 and 14.0 at 100.
- **Limits.** The sliding speeds are those of a standing humanoid under a steady pull, the speeds below those of
  random actions: a trained policy's contacts differ. What `impratio` does to training is not measured.
- **The configs.** `humanoid_soccer_run_amp.yaml` and `humanoid_soccer_getup_amp.yaml` set `impratio: 10`, the
  value MuJoCo's modeling guide names to start from: about 90% less creep than at 1.0 for 12% to 18% of the
  simulator's speed (the tables here). 20 halves the creep that is left for 2 to 3 points more. The runs reported
  under Results were trained before that, at 1.0; continuing one of their checkpoints at 10 is not tested.
- **A newer MuJoCo Warp.** Version 4.1.0 has a noslip solver. This env does not run on it as it is (its data
  holds quaternions where the rotation matrices read here were). Tried on the bare model, 5 noslip iterations held
  the feet about as well as impratio 10 and cost about 65% of the physics step's speed (1 iteration: 36%),
  against 18% for impratio 10 and 22% for 20 in the same measurement, which ran beside another job on the card.

What it costs on the GPU physics: the simulator alone, 4,096 matches (8,192 players) on one RTX PRO 6000
Blackwell Max-Q, random actions, 200 control steps, twice (the two rounds agree within 1%). Two set-ups: a
player that falls is put back on a reference frame (the default), or left lying (`recovery_episode_prob: 1`).
MuJoCo Warp iterates its solver until the slowest match is done, and a higher impratio needs more iterations.
Most of the cost comes with the first step from 1 to 10; from 10 to 20 it is 2 to 3 points more.

Columns: the set-up. Cells: player steps a second, the change against impratio 1, and in brackets the solver's
iterations (mean over the matches; the largest seen; the limit is 100).

| impratio | players put back when they fall | players left lying |
|---|---|---|
| 1 | 103,400 (3.2; 13) | 90,800 (4.7; 15) |
| 10 | 91,300, -11.7% (3.6; 16) | 74,900, -17.5% (5.6; 21) |
| 20 | 88,900, -14.0% (3.7; 16) | 72,200, -20.5% (5.7; 24) |
| 50 | 85,200, -17.6% (3.8; 20) | 69,500, -23.4% (5.9; 25) |
| 100 | 82,300, -20.4% (3.9; 19) | 68,100, -25.1% (6.0; 24) |

No match diverged in these runs. A match reached the line search's iteration limit in three of the twenty runs:
both runs at impratio 100 with the players left lying, and one run at impratio 1 during its warm-up.

## The ball's bounce

The ball is dm_control's regulation ball (radius 0.117 m, 0.45 kg). Its contacts are a spring and damper that
MuJoCo describes by a time constant and a damping ratio (`solref`); dm_control sets 0.02 s and 0.4, and such a ball
gives back a sixth of a 2 m drop. `ball_damp_ratio` sets the ratio; the env's default is 0.3, a ball that gives
back about a quarter of that drop. The ball has contact priority 1, so its setting is the one used in every contact
it has.

What comes back of a drop: the ball let go at rest with its underside 1 m and 2 m above the pitch, in the env's
own sim on the CPU physics, read at the control steps. Columns: the setting; the contact's time constant that
goes with it; the top of the first bounce from each height, in metres and as a share of the drop.

| `ball_damp_ratio` | time constant | from 1 m | from 2 m |
|---|---|---|---|
| 0.4 (dm_control's ball) | 0.02 s | 0.06 m (6%) | 0.33 m (16%) |
| 0.3 (the default) | 0.027 s | 0.13 m (13%) | 0.46 m (23%) |
| 0.2 | 0.04 s | 0.24 m (24%) | 0.75 m (38%) |
| 0.1 | 0.08 s | 0.51 m (51%) | 1.21 m (61%) |
| 0.05 | 0.16 s | 0.73 m (73%) | 1.47 m (74%) |

At 0.2 the second bounce is 0.08 m and 0.25 m, at 0.1 it is 0.26 m and 0.63 m; every bounce is lower than the one
before, down to 0.02 too. The default was 0.1 at first and then 0.2; in match videos of the BoxHead soccer env 0.1
looked too jumpy and 0.2 still a little too lively, and 0.3 was chosen for both envs.
On the GPU physics the first bounces are the same to the millimetre at 0.4 and 0.1 (0.060 and 0.329 m; 0.511
and 1.212 m).

- **Why the time constant changes below 0.4.** MuJoCo's contact stiffness goes with
  1 / (time constant x ratio)^2, so lowering the ratio alone also makes the contact stiffer. At 0.1 with the
  0.02 s kept, the contact is too short for the 5 ms physics step and the ball gains height: dropped from 1 m it
  came back 0.51, 0.73, 1.03 and then 5.9 m, and from 2 m its first bounce was 39.5 m. So from 0.4 up the time
  constant stays 0.02 s, and below 0.4 it is 0.008 / ratio: the contact keeps the regulation ball's hardness
  and loses only damping.
- **`ball_damp_ratio: 0.4`** builds the same models as before the option, array for array.
- **Limits.** The runs reported under Results were trained with dm_control's 0.4. Training with a ball other than 0.4
  is not tested, nor is continuing a checkpoint trained at 0.4 on it. In `humanoid_soccer_run_amp.yaml` and
  `humanoid_soccer_getup_amp.yaml` the ball is put somewhere else when a player's root comes within 1 m of it
  (`ball_reach_radius`), so in those two tasks the players rarely touch the ball; both configs name
  `ball_damp_ratio: 0.3`. The bounce off a wall, off the goal frame and off a player is not measured.

## Speed

RTX 5090, 1v1, 4,096 matches (8,192 players): the env alone steps about 122,000 player steps a second, and
training with `amp_continuous` runs at about 85,000. 14 GB of GPU memory.

## Results

The run stage, `rl_games/configs/dm_control/humanoid_soccer_run_amp.yaml`, from scratch (run 3), at 500M, 1B
and 2B player steps (500M take about 1 h 40 min with the RTX 5090 to itself). Measured with `evaluate`: 2,048
players, 60 s, one episode each, mean actions; sampled actions in brackets.

| | 500M | 1B | 2B |
|---|---|---|---|
| speed over the ground | 3.00 m/s (2.89) | 3.11 m/s (3.05) | 3.37 m/s (3.32) |
| speed towards the ball while more than 3 m from it | 2.10 m/s (2.04) | 2.31 m/s (2.26) | 2.49 m/s (2.45) |
| falls in 2,048 player-minutes | 79 (214) | 30 (151) | 21 (95) |
| time between falls | 1,555 s (574 s) | 4,096 s (814 s) | 5,851 s (1,293 s) |
| balls reached a player-minute | 9.3 (9.0) | 10.0 (9.8) | 10.8 (10.7) |
| style reward (0 to 1) | 0.73 (0.60) | 0.82 (0.54) | 0.91 (0.42) |

At 2B, five evaluation seeds give 2.485 to 2.495 m/s towards the ball and 17 to 22 falls. The style reward
under sampled actions falls as training goes on while under mean actions it rises; not looked into.

The gait is a run: flight phases, forward lean, arm swing (`~/humanoid_soccer_runs/videos/run3_2B.mp4`,
`run3_500M.mp4`).

**Against the pass mark** (2.5 m/s towards the ball while more than 3 m from it, 20 s between falls, a gait
that reads as running): falls and gait pass; the speed towards the ball is 2.49 m/s at 2B, 0.01 below the
mark, and 2B is the budget of one run. The mark was set for a ball that stays. Here the ball moves every
5.5 s and the average includes the turn that follows. The same 60 s split by the time since the ball last
moved (`~/humanoid_soccer_runs/turns.py`), speed towards the ball / over the ground in m/s:

| time since the ball moved | 500M | 1B | 2B |
|---|---|---|---|
| 0 to 0.5 s | -0.76 / 2.61 | -0.62 / 2.54 | -0.56 / 2.74 |
| 0.5 to 1 s | 1.01 / 2.06 | 1.75 / 2.30 | 2.26 / 2.64 |
| 1 to 1.5 s | 2.68 / 2.84 | 3.21 / 3.28 | 3.59 / 3.67 |
| 1.5 to 2 s | 3.38 / 3.44 | 3.68 / 3.72 | 3.98 / 4.03 |
| 2 to 3 s | 3.70 / 3.74 | 3.84 / 3.86 | 3.99 / 4.03 |
| over 3 s | 3.76 / 3.79 | 3.67 / 3.69 | 3.80 / 3.82 |

The first second after a move is 39% of the far steps at 500M and 46% at 2B (the chases get shorter). A turn
takes about a second; from then on the player runs straight at the ball, at 3.3 m/s on average at 500M,
3.6 at 1B and 3.8 at 2B. The reference clips average 3.2 m/s and the reward stops paying above 4 m/s.

**What this policy cannot do.** It has never been at the ball: in training the ball leaves when a player
comes within 1 m. With `ball_reach_radius: 0` the same checkpoints fall every 5 to 7 s, at the ball. Ball
contact is for the soccer stage to teach. It also has never got up: a fallen player is put back standing.

### Getting up: results

The get-up stage, `rl_games/configs/dm_control/humanoid_soccer_getup_amp.yaml`, continued from the 2B run
checkpoint (normalisers loosened) for 1.27B player steps: 366M without the pull on the chest, then 904M with
it, the last 300M of those at zero. Measured without any pull, 2,048 players, mean actions, seed 5 (seeds 1
and 2 in brackets).

| measure | goal | result |
|---|---|---|
| `getup`: every player starts on the ground, share standing (head above 1 m) from 8 s to 10 s | 0.90 | 0.992 (0.991, 0.991); sampled actions 0.986 |
| `getup`: median time until the head is above 1 m | | 1.14 s (1.05, 1.08) |
| `left_alone`, 60 s, nobody put back after a fall: share of steps not down | 0.995 | 1.000 (1.000, 1.000) |
| `left_alone`: players down at the end | 0 | 0 (0, 0), after 49 (57, 41) falls |
| `evaluate` on the run config: speed over the ground | 2.8 m/s | 3.38 m/s |
| `evaluate` on the run config: seconds between falls | 300 | 2,858 |
| `evaluate` on the run config: speed towards the ball when far | | 2.58 m/s (the run checkpoint: 2.49) |

A player on the ground pushes up on its hands, brings its feet under it and is running again within about
1.5 s. That is faster than the reference clips (3 to 4.6 s) and not their motion: the discriminator pays 3 to
6 for the clips and under 1 for anything the policy does on the ground, so the style reward shapes the
get-up little. The style reward of the running is 0.86 (the run checkpoint: 0.91).

**What it took.** Runs continued from the run checkpoint, in order; each kept what the one before had:

| run | added | result |
|---|---|---|
| getup1, 208M | ASE's recovery episodes, the get-up clips as reference data | nobody gets up. The policy lies still: the clips start that way, so lying still is paid a style reward of 0.45 and moving 0.10. The run checkpoint's normalisers clip the height and tilt of a player on the ground |
| getup2, 134M | head-height reward, loosened normalisers, falls end the episode as in ASE | nobody gets up; heads lifted from 10 to 15 cm |
| getup3, 424M | 20% of episodes start on a frame inside a get-up clip | stands up from a crouch (66 to 96% of starts in the upper half of the clips), never from lower. Low starts sit up and stay: the head-height reward pays 0.39 for sitting. No change between 110M and 380M |
| probe, 100M | getup3 with every start on the ground or in a clip | the same boundary: more data on the ground does not move it |
| getup4, 904M | the pull on the chest, 1.5 of the weight, taken away over 600M | the table above. With the pull at 1.5 the getup3 policy stood from 64 to 73% of the lowest starts before any training; a pull at the hips did nothing |

During getup4 the policy followed the pull down with a lag of 0.1 to 0.15 of the weight: trained to 1.05 it
stood from 97% of low starts at 0.8, trained to 0.5 from 80% at 0.4, trained to 0.22 from 12% at zero, and at
zero the share went from 12% to 98% within about 60M steps. One seed. Which of the earlier additions the final
recipe needs was not tested: the pull was added last, on top of all of them.

Two players lying on the ground need up to 315 constraints; with the default room of 200 a match the physics
drops some (`njmax: 400` in the config). Checkpoint:
`~/humanoid_soccer_runs/getup4/nn/last_getup4_frame_3270246400_rew__542.024_.pth`.

### What was tried

All runs: 8,192 players, seed 7, MimicKit's AMP settings. Steps are player steps.

| run | settings | result |
|---|---|---|
| run 2 | ball moves when reached (`ball_reach_radius: 1.0`), all 115 clips | 300M: 252 s between falls, 1.33 m/s towards the ball, 5.9 balls a player-minute. Stopped there |
| run 3 | run 2 with jog and run clips only (`min_mean_speed: 2.0`, 57 clips) | 300M: 159 s, 1.62 m/s, 7.8 balls. 500M: the table above |
| control | run 2 with `action_center: mid_range` | 98M: 0.8 s between falls; run 2 had 8.2 s there and 39 s at 131M. Stopped at 105M |

- **Clips.** With the 45 walks among the reference clips the policy is steadier and slower at every report.
- **Action centre.** One seed each, and the control was not run further, so this shows that `mean_pose`
  learns to stay up much sooner, not that `mid_range` never does.
- **Ball that stays.** Before the reach rule a run of 500M steps (run 1) walked to the ball at 1.8 m/s and
  stood by it: with a ball that stays, the speed-to-ball reward adds up to the distance covered, whatever the
  speed. That run and two shorter ones before it trained with a bug since fixed (the discriminator was given
  reference motion for the step in which a player fell), so their numbers are not in the table.

Checkpoints: 500M `~/humanoid_soccer_runs/run3/nn/last_run3_frame_500170752_rew__180.33353_.pth`, 1B
`~/humanoid_soccer_runs/run3b/nn/last_run3b_frame_1000079360_rew__199.25421_.pth`, 2B
`~/humanoid_soccer_runs/run3c/nn/last_run3c_frame_2000158720_rew__217.01964_.pth` (run 3 continued twice; each
continuation starts with an empty discriminator replay buffer), run 2 in `~/humanoid_soccer_runs/run2/nn/`.
