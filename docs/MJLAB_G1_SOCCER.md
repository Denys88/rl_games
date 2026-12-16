# G1 soccer on mjlab

Unitree G1 humanoids play soccer in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp on the GPU),
trained in rl_games with AMP (`amp_continuous`). The aim is a policy that can go on a real G1, so the robot is
mjlab's G1 with its motor limits, and the policy sees only what the robot can measure plus what a localisation
system would give it. Design: `docs/superpowers/specs/2026-12-12-g1-soccer-mjlab-design.md`.

Two stages share one network:

1. **Controller** (`rl_games/configs/mjlab/g1_soccer_controller_amp.yaml`): one G1 and a ball on the pitch. It
   learns to run, to get up, to go to the ball and to push it into the goal it attacks.
2. **2v2** (not built yet): a regular self-play run on the game's reward that starts from the controller, with
   the controller's weights learning at a reduced rate.

## Setup

mjlab 1.6 needs MuJoCo and MuJoCo Warp 3.11, which is not what rl_games' other MuJoCo Warp envs use, so it has
its own environment:

    python3.11 -m venv ~/venvs/mjlab_g1
    ~/venvs/mjlab_g1/bin/pip install mjlab==1.6.1 gymnasium tensorboardX pyyaml psutil setproctitle \
        opencv-python-headless imageio-ffmpeg pytest

The reference motion is LAFAN1 retargeted to the G1 by Unitree (40 clips, 30 frames a second, `*.csv` with the
root position, the root quaternion as x, y, z, w, and 29 joint angles). `motion.DEFAULT_DIRECTORY` says where
they are looked for; `env_config.motion.directory` overrides it. The clips are resampled to the control rate
(50 Hz) and cached in `~/.cache/rl_games_g1_motion`.

## The environment

`env_name: mjlab_soccer` (`rl_games/envs/mjlab_soccer_vecenv.py`). Code in `rl_games/envs/mjlab_soccer/`:
`scene.py` (pitch, goals, ball, players), `env_cfg.py` (mjlab's managers), `game.py` (spawning, game
observation, reward, goals), `motion.py` (clips and the discriminator's frame).

- **Pitch** 14 × 10 m; goals 2.6 m wide, 1.2 m high, with sides and a back 1 m behind the line, in the colour
  of the team that defends them. On the lines
  stands the **field box** (as dm_control's): walls 2 m high that stop the ball and nothing else, open at the
  goal mouths, so the ball leaves the field only into a goal. Players walk through the box; their own walls
  stand 2.5 m outside the lines. A ball that gets over the box is put back, without reward;
  ball radius 0.11 m, 0.43 kg, slowing by about 0.5 m/s every second as it rolls. Every scene
  is at the same place of the world (the walls are part of the one shared model), scenes do not see each other.
- **Physics** 200 Hz, control 50 Hz, mjlab's G1 actuators. An action is 29 joint targets in [-1, 1] around the
  standing pose. What 1 is in rad is `env_cfg.ACTION_REACH`, per joint: at least the offset that asks for the
  motor's full torque, and at least 1.25 times what the reference clips move that joint (2.2 rad at a hip,
  2.8 at a knee, 0.65 at a wrist's pitch).
- **Actors**: every player is an actor of one shared policy; `num_actors` counts players.
- **Observation** (479 numbers alone, 500 in 2v2): the robot's own sensors over the last 5 steps (gyro,
  direction of gravity, joint angles, joint speeds, last action: 465) with mjlab's noise, then the game in the
  player's heading frame, mirrored for the side that attacks -x: ball position and velocity, both goals, the
  player's place and heading on the pitch, and for every other player its position, velocity, heading and
  whether it is down.
- **Critic** (`states`): the observation plus the pelvis' linear velocity and height, which the robot cannot
  measure. Only training uses it.
- **Reward** a step, per player (Viktor's BoxHead weights, all × 0.1; the controller config pays the next two
  terms four times as much, 2.0 and 1.0): 150 for a goal, 0.5 × the ball's speed
  towards the attacked goal (never negative), 0.25 × the speed towards the ball of the team's closest player,
  -0.05, plus 1.0 × how upright the pelvis is, -2.0 × the mean squared change of the action and -1.0 × the
  radians its joints are past their soft limits. Speeds are capped in the reward (ball 15 m/s, player 6 m/s).
  `face` pays the team's player closest to the ball for facing it, `(1 + cos bearing) / 2` a step times how
  upright it is: with `face_ball` alone a player with its back to the ball gains nothing by turning.
  `floor` is what a step off its feet (pelvis under 0.6 m) costs a player once it has been off them for
  `floor_grace` seconds on end (default 2): a fall followed by a prompt get-up is free, lying about is not.
  `upright` makes every fall cost instead, and in 2v2 that taught the players to be careful rather than to win
  the ball: they stayed up 91% of the time and lost to the controller they started from.
  `per_player` (0 to 1, default 0) moves the two ball terms from the team to the player: at 1 `to_ball` pays
  the team's closest player for its own speed to the ball only, and `ball_to_goal` only the player who last
  had the ball within 0.6 m. At 0 both are paid to every player of the team. Goals stay the team's either way.
  `ball_to_own_goal` (default 0) is what the ball's speed towards the team's own goal costs, by the same rule:
  with it the ball term has both signs.
  `cover` (default 0) pays for the team's player farthest from the ball, by how near it stands to the point
  halfway between the ball and the goal the team defends: all of it there, nothing 3 m away, times how
  upright it is. To the whole team, or under `per_player` to that player alone; a team of one is paid nothing.
  With `face_ball: 1` (the controller config) speed towards the ball pays only as far as the player faces the
  ball (times the cosine of the ball's bearing): without it the robot learned to run to the ball backwards.
  A goal is a ball past the goal line, between the goal's sides and under its bar. The AMP style reward is
  added by the agent (`amp.task_reward_weight`, `amp.disc_reward_weight`).
- **Discriminator** sees 10 frames (0.2 s) of 86 numbers: root height, orientation without heading, linear and
  angular velocity in the heading frame, joint angles and speeds, feet, hands and torso relative to the root.
- **Episodes**: a match lasts `episode_seconds`. Nothing else ends it. **Nobody is put back on its feet after
  a fall**: a fallen player lies where it fell until it gets up. After a goal only the ball is placed anew, and
  so is a ball that left the field over the field box (without reward). A scene whose physics is not finite starts
  anew by itself.
- **Heading**: the frame of the game observation and of the discriminator turns with the player's heading,
  `motion.heading_vector`: where it faces when upright, where its head points when it lies on its front, where
  its feet point on its back. It does not flip as a player goes down.

Settings (`env_config`):

| setting | default | meaning |
|---|---|---|
| `team_size` | 0 | 0: one player alone; 2: 2v2 |
| `episode_seconds` | 30 | length of a match |
| `spawn` | `{}` | `ball_ahead`: the share of the walking starts that face the ball (within 0.35 rad), so that carrying the stride on is what pays; and shares of starts `lying` on the floor (clip poses dropped from every orientation: fronts, backs, sides) and on a `get_up` clip frame; the rest start on a walk, run or sprint frame |
| `assist` | none | `{start, steps}`: an upward pull on the torso of a player that is down, `start` weights of a player, fading to 0 over `steps` env steps; the checkpoint keeps how far the fade has come |
| `reward` | Viktor's | weights `scale, goal, concede, ball_to_goal, to_ball, time, upright, floor, action_rate, joint_limit, face`, and `face_ball` (0 or 1), `floor_grace` (seconds), `per_player` (0 to 1) |
| `reward_schedule` | none | `{start, steps, to}`: from env step `start`, over `steps` steps, the reward weights named in `to` (for example `{goal: 600.0, to_ball: 0.25}`) go in a straight line from `reward`'s to these; the other terms keep theirs. The step counter is kept in the checkpoint, so a continued run goes on along the line. The report line then ends with `weights now: ...` |
| `latent` | none | for ASE (`ase_continuous`): `{dim, seconds: [shortest, longest]}`. Every player gets a skill vector (uniform on the unit sphere) as the last `dim` numbers of its observation, a new one after a random time in `seconds` (default 0 to 5 s) and at a new match; `infos['latents']` is the one each action was chosen under, `env_info['latent_dim']` its size |
| `game_obs` | True | False: the observation is the robot's own sensors only (465 numbers, plus the latent), for a low-level policy that knows no game |
| `foot_friction` | 0.3 to 1.2 | `[low, high]`: the range every robot's feet draw their friction with the floor from |
| `impratio` | none | MuJoCo's `impratio` with the elliptic friction cone: how much stiffer the friction constraint is than the normal one. MuJoCo Warp has no noslip pass, so with the default (pyramidal cone, 1) a planted foot creeps under load; 10 to 20 stops most of it at some cost in speed. The ASE drills controller, trained without it, stays up as well with 20 (86 s between falls against 65) |
| `skills` | none | a checkpoint of the network `skills_actor`: the env plays its frozen skills, and the policy's action is the skill vector (the checkpoint's `latent_dim` numbers in [-1, 1], put on the unit sphere) instead of the joints' targets. For a policy over the skills with its exploration in the skills' space (`network.skills.act: skill`, docs/AMP.md). Not with `latent` |
| `wall_margin` | 2.5 | metres outside the lines at which the players' walls stand (at least 1.5: the goals are inside). Far out (100) for players that are shown no pitch: the skills run's blind robots otherwise walk into a wall within seconds and stand there |
| `demo_share` | 0.3 | share of the reference windows from the get-up clips |
| `disc_obs_steps` | 10 | frames the discriminator sees |
| `randomize` | True | mjlab's G1 randomisation: foot friction 0.3 to 1.2, encoder bias ±0.015 rad, torso centre of mass ±2.5 cm |
| `pushes` | True | a shove of up to 0.5 m/s every 5 to 10 s |
| `noise` | True | sensor noise: gyro ±0.2 rad/s, gravity ±0.05, joint angle ±0.01 rad, joint speed ±1.5 rad/s |
| `motion` | LAFAN1 | arguments of `motion.G1Motion` (`directory`, `sets`, ...). `min_forward_speed: {set: m/s}` keeps a set's frames that go forward at least that fast, `min_upright_speed: {set: m/s}` drops a set's frames that stand about. The controller config uses both: with standing still in the reference clips AMP pays standing as much as walking, and the robot stood |
| `report` | 2000 | env steps between report lines (0: none) |
| `seed`, `device` | 0, `cuda:0` | |
| `opponent` | `self` | `self`: every player is an actor of the training policy. `league`: the policy plays the home team only and `num_actors` counts its players; the away team is played inside the env by frozen checkpoints, and observations, rewards, discriminator windows and the report are the home players' |
| `league` | | for `opponent: league`: `start` (a checkpoint; required), `ckpt_dir` (where the run saves), `types` (by scene, repeated: `latest` the newest checkpoint of `ckpt_dir`, `old` another one drawn at each refresh, `rival` the newest checkpoint of another run, `start`; default `[latest, latest, old, start]`), `rivals` (the other runs' checkpoint directories, with the type `rival`: the rival scenes are dealt to them in turn), `refresh` (steps between looks into the directories, 2000). While a directory is empty `latest`, `old` and `rival` play `start`. An opponent plays its mean action; one trained alone (479 numbers) reads the first 479 of the 2v2 observation |

## Train

    cd <repo> && LD_LIBRARY_PATH=/usr/lib/wsl/lib ~/venvs/mjlab_g1/bin/python runner.py --train \
        --file rl_games/configs/mjlab/g1_soccer_controller_amp.yaml

The env prints a line every `report` steps: seconds upright between falls, share of steps upright, get-ups,
speed over the ground and towards the ball, goals, balls out, broken scenes, the strength of the helping pull
and each reward term.

## 2v2 from the controller

The 2v2 policy is the solo controller with inputs for the three other players. `widen` adds them to a
controller checkpoint with weights of zero (in the actor and in both critics, before the critic's private
numbers), so the first 2v2 step plays exactly as the controller; the counters start at 0, the env's step count (what
`reward_schedule` and `assist` go by) too.

    python -m rl_games.envs.mjlab_soccer_tools widen --checkpoint <controller>.pth --out runs/g1_controller_wide.pth
    LD_LIBRARY_PATH=/usr/lib/wsl/lib ~/venvs/mjlab_g1/bin/python runner.py --train \
        --file rl_games/configs/mjlab/g1_soccer_2v2_amp.yaml --checkpoint runs/g1_controller_wide.pth

`g1_soccer_2v2_amp.yaml` is the controller's config with: `team_size: 2` and a league (above); the controller's reward
unchanged (at Viktor's own `ball_to_goal 0.5` and `to_ball 0.25` the team learned within 60M steps to keep out
of the crowd at the ball: fewer falls, a fifth of the goals); no helping pull;
`amp.controller_lr_scale: 0.1` with `controller_inputs: 479` (the controller's weights take a tenth of every
optimiser step, the columns of the new inputs and the critic the full step; see docs/AMP.md); a warm-up of 200
epochs after a restore, in which the critic learns the new reward before the policy moves. The league reads
the checkpoints from `runs/<full_experiment_name>/nn`: give a second run another `full_experiment_name` and
`league.ckpt_dir`, or it starts against the first run's checkpoints.

Several learners can train against each other, one process each: give every run `types: [rival, rival, rival,
start]` and the other runs' `nn` directories as `rivals`. On one card this is slow: four runs of 2,048 actors
make 26k frames a second together where one run of 8,192 actors makes 67k, and a measure beside them takes
ten minutes instead of two.

### A population on one simulator

Four learners that play beside each other as well as against each other share one simulator:

    python -m rl_games.envs.mjlab_soccer_tools population --configs A.yaml B.yaml C.yaml D.yaml --checkpoint START.pth

The configs are ordinary soccer configs with `opponent: self` (every player of every scene is an actor) that
agree on `env_config` and `num_actors`, and differ in name and seed; there is one for every player of a scene.
`num_actors` is a learner's actors: one a scene. Every scene has each learner on one of its four players, at
random, and a scene that restarts is dealt again, so a learner has every other learner as its ally and as its
opponent and no player is a frozen checkpoint. A learner is an ordinary agent in a thread of its own (own
optimizer, critic, discriminator, checkpoints in its own folder); a step waits until all four have acted. The
learners are built one after another and train side by side; the run ends when the first one finishes, and
stops with an error if one fails. Every `report` steps a line gives each learner's share of the goals over all
its matches. A learner never plays beside a copy of itself, so measure a team of two learners as well as a team
of two copies: `versus --mate CKPT2` gives the second home player to another checkpoint.

    python -m rl_games.envs.mjlab_soccer_tools versus --config CONFIG --checkpoint CKPT --opponent OTHER.pth

`versus` plays the checkpoint's team at home against `OTHER` in every scene; `goal_share` is its share of the
goals. `OTHER` may be the solo controller.

## The same path on skills trained with ASE

Three runs instead of two. `g1_skills_ase.yaml` trains skills with no game: one G1, `game_obs: False`, a
latent in its observation, style and skill rewards (docs/AMP.md), the walls 100 m out (`wall_margin`) since
a robot that is shown no pitch walks blind. `g1_soccer_controller_ase.yaml` is the drills on those skills,
and `g1_soccer_2v2_ase.yaml` the 2v2 run from the widened drills checkpoint. Both use the network
`skills_actor`: a new head reads the whole observation and names the skill, the skills run's actor makes the
action, and the whole of it is trained.

    LD_LIBRARY_PATH=/usr/lib/wsl/lib ~/venvs/mjlab_g1/bin/python runner.py --train \
        --file rl_games/configs/mjlab/g1_soccer_controller_ase.yaml
    python -m rl_games.envs.mjlab_soccer_tools widen --checkpoint <drills>.pth --out runs/g1_controller_ase_wide.pth
    LD_LIBRARY_PATH=/usr/lib/wsl/lib ~/venvs/mjlab_g1/bin/python runner.py --train \
        --file rl_games/configs/mjlab/g1_soccer_2v2_ase.yaml --checkpoint runs/g1_controller_ase_wide.pth

The drills need no `--checkpoint`: the network reads the skills from `network.skills.checkpoint`. Their config
is the AMP drills' with that network, `normalize_input: False`, no helping pull (the skills get up from the
first step), and `amp.controller_hold_epochs: 100` with `controller_lr_scale: 0.1` (the skills take no step
while the new critic and discriminator settle, and a tenth of every step after that). The 2v2 config starts
on the drills' reward with a conceded goal at the price of a goal, and goes by `reward_schedule` to what the
AMP team ended on (a goal 150 and a conceded goal -150, nothing for standing, `floor` 1.5 after 3 s,
`to_ball` 0.25); `widen` starts the env's step count anew, so the schedule counts from the 2v2 run's start.
`widen`, the league, `versus` and `video` take this network's checkpoints as any other.

**2v2 from the drills checkpoint needs a ten times smaller step** (14-15 Dec 2026). The widened drills
controller takes 60% of the goals from the AMP team and reads 51.3% against itself (`versus`, 1,024 home
players, seeds 1-3: parity). Every 2v2 run from it at the drills' step (lr 5e-5 for the head) fell to 34-47%
within 100 epochs of the policy's release, whatever the reward: the final weights, a ball term with both
signs, no goal reward, per-player credit, a frozen opponent. Independent runs moved the head's weights in
unrelated directions (cosine 0.01): the steps are noise. `amp.grad_agreement` reads it directly, while a
restored policy is held: the mean cosine between the gradients of an epoch's minibatches is 0.06 for the
head in the solo drills and 0.002 ± 0.0015 in 2v2 under the team reward, with noise on the joints or in the
skills' space alike.

What improves on the drills controller is `learning_rate: 5e-6` with `controller_lr_scale: 1.0` (head and
skills at the same small step), the team reward unchanged. Goal share against the drills controller:

| a conceded goal | epochs after release | goal share (seeds) |
|---|---|---|
| -150 (what a goal pays) | 80 | 52.1% |
| -150 | 460 | 59.6 / 57.2 / 55.7%, mean 57.5% |
| -450 | 370 | 56.3 / 55.7 / 54.9%, mean 55.6% |
| -450 | 770, 1170 | 55.2%, 56.0% |
| -1500 | 370 | 55.2% |

The size of the penalty for a conceded goal makes no difference that these measures can see; the small step
and a few hundred epochs do. The gradient agreement reads as noise for these runs too, so it tells a step
that is too large from one that is not, and no more. With the ball terms paid per player and a goal at 15
(`per_player: 1.0`) the agreement is higher (0.009 for the skills) and the run stays at parity (50-52% over
1,200 epochs). Two things to know for such runs: a restored checkpoint's `last_lr` wins over the config's
`learning_rate` (edit it in a copy of the checkpoint), and `skills_actor` needs `use_experimental_cv: False`
with a central value.

A check without training says where goals are to be had: with the drills controller on both sides, showing
the home player farther from the ball a place halfway to its own goal instead of the ball (the real one
within 1.5 m) gives 54.5% (seeds 55.3 / 53.6 / 54.6) and a fall every 15 s instead of every 10.5.

**A team network and a covering player** (15 Dec 2026). The small-step team (57.5%) has no roles: both
players chase, a little more sharply than the drills controller. The same rule played on top of it reads
62.0%, so the two gains add, and 460 epochs of the team reward had not found it. A reward for the place
(`cover: 0.5`) made no difference. What holds a role is the team network (`team_units: [512, 256]`,
docs/AMP.md): a second network beside the head whose two outputs start at zero, one added to the skill
vector the head names and one to the skills' last hidden layer. It takes the full `learning_rate` while
`head_lr_scale` and `controller_lr_scale` keep the two older networks at the small step.

| team (against the drills controller, three measures unless noted) | goal share | a fall every |
|---|---|---|
| drills controller against itself | 51.3% | 10.5 s |
| head and skills at lr 5e-6 | 57.5% | 9.5 s |
| the same, only the head trained / only the skills (one measure each) | 54.3% / 55.4% | 9.8 s / 9.6 s |
| + team network from zero, 380 epochs at lr 5e-5 | 59.1% (one measure) | 9.3 s |
| + team network's skill output fitted to the covering rule, no RL | 63.4% | 12.7 s |
| + PPO from there, 380 epochs | 63.7% | 12.2 s |
| + `team_norm: rms`, fit, then PPO at lr 1e-5, 80 epochs | 64.6% (four measures) | 12.6 s |
| the same, 380 epochs | 64.5% | 11.9 s |
| the same with `gamma: 0.998`, 320 and 1,120 epochs | 64.1%, 63.9% | 11.4 s, 11.0 s |

The fit is a regression with the head and the skills frozen: the teacher is the same network shown the
rule's place instead of the ball, and the team network's output for a player the rule leaves alone is pulled
to zero. Regressing the head itself onto the rule broke it (40%). PPO keeps the fitted role and adds two
points at most; the covering team is level at 64-65% whatever the horizon or the length of the run.
Averaging the skill vector over time costs goals (the head turns it 16° a step in a match: it steers with
it). A measure is not repeatable by its seed (the same checkpoint and seed have read 66.6% and 62.7%): judge
on three or more.

**Contacts** (15 Dec 2026, nothing retrained, both teams on the setting): with `foot_friction: [0.8, 1.2]`
the covering team falls every 16.1 s instead of every 12.6 s and reads 65.7%; `[1.0, 1.5]` reads the same
(one measure); `impratio: 20` makes it slower (1.43 against 1.51 m/s) and no steadier, with or without the
higher grip.

Going from the skills straight to 2v2 did not work: in 300M frames the head learned nothing about the ball
(0.12 m/s towards it), where on the drills it was at 0.40 m/s after 130M.

## Measure and film

    python -m rl_games.envs.mjlab_soccer_tools evaluate --config CONFIG --checkpoint CKPT   # falls, upright, goals
    python -m rl_games.envs.mjlab_soccer_tools getup    --config CONFIG --checkpoint CKPT   # every player starts lying
    python -m rl_games.envs.mjlab_soccer_tools reach    --config CONFIG --checkpoint CKPT   # ball put 5 m away
    python -m rl_games.envs.mjlab_soccer_tools video    --config CONFIG --checkpoint CKPT --out OUT.mp4 [--camera ball|pitch] [--lying]
    python -m rl_games.envs.mjlab_soccer_tools speed    --team-size 2 --scenes 2048          # robot steps a second

Every measure is of the policy alone: no helping pull, nobody put back, no match ending inside the measure;
the randomisation, noise and shoves of training stay on. Videos are H.264 at real-time speed.
`upright_seconds_per_fall` is the time on their feet over the number of falls (time on the floor does not
count); `seconds_between_falls` is all the time over the falls. `getup` starts every player from the bank of
lying states. With one player a scene, a ball into the goal the player does not attack is not counted.

## Speed

Physics and game, every robot driven by random actions, RTX 5090, 200 control steps (12 Dec 2026):

| scenes | robots a scene | robot steps a second | scene steps a second | GPU memory |
|---|---|---|---|---|
| 4,096 | 1 | 228,000 | 228,000 | 3.8 GB |
| 8,192 | 1 | 351,000 | 351,000 | 4.7 GB |
| 16,384 | 1 | 482,000 | 482,000 | 6.4 GB |
| 1,024 | 4 | 109,000 | 27,000 | 4.2 GB |
| 2,048 | 4 | 163,000 | 41,000 | 5.3 GB |
| 4,096 | 4 | 236,000 | 59,000 | 7.7 GB |

Four robots in one scene cost about half the robot steps of the same robots alone (163,000 against 351,000 at
8,192 robots): the scene's constraint solve grows with what is in it.

## Rules for the real robot

- The actor never sees anything the robot cannot measure; privileged values go to the critic only.
- Torques stay inside the G1's motor limits (mjlab's actuator model clips them).
- No player is ever moved by the simulator after its match began, in training, in measures and in videos.
- The helping pull (`assist`) exists only early in training and fades to nothing; no measure or video has it.

## Tests

    ~/venvs/mjlab_g1/bin/python -m pytest tests/test_mjlab_soccer_scene.py tests/test_mjlab_soccer_motion.py \
        tests/test_mjlab_soccer_game.py tests/test_mjlab_soccer_vecenv.py tests/test_mjlab_soccer_tools.py \
        tests/test_mjlab_soccer_league.py -q

They skip themselves where mjlab is older than 1.6, there is no GPU, or the clips are missing.
