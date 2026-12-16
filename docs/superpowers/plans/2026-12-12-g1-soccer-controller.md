# G1 soccer on mjlab, stages 0 and 1 (the controller): implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (Denys's standing choice: native
> execution, TDD, one fresh review at the end). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A G1 controller (runs, gets up, goes to the ball and pushes it at a goal), trained with
`amp_continuous` on an mjlab scene that already holds the 2v2 game's pitch, ball and player slots.

**Architecture:** mjlab's `ManagerBasedRlEnv` owns what it has proven on hardware: the scene, the G1's motors,
the robot's own sensor observations with noise and history, the randomisation, the time-out. Everything about
the game (game observations, per-player rewards, goals, ball re-placement, spawning, AMP frames, statistics) is
our torch code on the entities' data, in `SoccerGame`, called by the rl_games wrapper around every step. mjlab's
reward manager pays one number a scene and cannot pay players.

**Tech Stack:** mjlab 1.6.1, mujoco / mujoco-warp 3.11, torch 2.15, rl_games (`amp_continuous`), LAFAN1 G1 clips.

**Spec:** `docs/superpowers/specs/2026-12-12-g1-soccer-mjlab-design.md`

## Global Constraints

- Python: `/home/trrrr/venvs/mjlab_g1/bin/python`; always `cd` to the worktree,
  `LD_LIBRARY_PATH=/usr/lib/wsl/lib`, `PYTHONPATH=<worktree>`. The main venv (mjlab 1.2.0) must still import
  `rl_games`: every mjlab import of the new code is inside functions or inside `rl_games/envs/mjlab_soccer/`.
- Tests: `tests/test_mjlab_soccer_*.py`, skipped as a module when mjlab is older than 1.6
  (`pytest.importorskip` plus a version check). GPU tests use at most 64 scenes.
- Nothing is committed or pushed (Denys's rule). Where a plan would commit, a ledger line is written instead.
- Nobody is put back after a fall, in training, measures and videos. A scene starts anew only on its time-out
  or when its physics is not finite.
- The policy sees only: gyro, gravity direction, joint angles and speeds, last action (5 steps of these), and
  the game observations. Never its linear velocity or height.
- G1 as mjlab has it: 29 joints, `G1_ACTION_SCALE`, control 50 Hz (0.005 s x 4), full collisions.
- Pitch 14 m x 10 m, goals 2.6 m wide and 1.2 m high, ball radius 0.11 m and 0.43 kg, match 30 s.
- Reward weights (Viktor's): goal 150, conceded 0, ball speed to the opponents' goal 0.5, closest team
  player's speed to the ball 0.25, time 0.05 a step, all x 0.1; gamma 0.995.
- Videos are H.264 (yuv420p, faststart).

## Review Focus

1. A player lying on its side or back: the heading frame of the game observations and of the AMP frame must
   stay finite and continuous enough (yaw from the pelvis x axis projected on the floor; when that projection
   is shorter than 0.1 the last good heading is kept).
2. A scene whose physics is not finite: it alone starts anew, pays nothing that step, and is counted.
3. Spawns: no player inside another, inside a wall or on the ball (2 m between players, 1 m to the ball, 1 m
   to the walls), also for players that start lying.
4. Time-out versus the end of an episode: `infos['time_outs']` is 1 for every reset (no fall ever ends an
   episode), so the value bootstraps.
5. The main venv: `import rl_games.common.env_configurations` works with mjlab 1.2.0 installed.

## File structure

- `rl_games/envs/mjlab_soccer/__init__.py`: empty but for a docstring.
- `rl_games/envs/mjlab_soccer/scene.py`: pitch, goals, ball, player entities; constants.
- `rl_games/envs/mjlab_soccer/motion.py`: LAFAN1 G1 clips, 50 Hz, forward kinematics, AMP frames, states.
- `rl_games/envs/mjlab_soccer/env_cfg.py`: the `ManagerBasedRlEnvCfg` (actions, robot observations, events).
- `rl_games/envs/mjlab_soccer/game.py`: `SoccerGame` (spawn, game observations, reward, goals, statistics).
- `rl_games/envs/mjlab_soccer_vecenv.py`: `MjlabSoccerVecEnv` for rl_games; registered as `mjlab_soccer`.
- `rl_games/envs/mjlab_soccer_tools.py`: `evaluate`, `getup`, `video`, `speed`.
- `rl_games/configs/mjlab/g1_soccer_controller_amp.yaml`
- `docs/MJLAB_G1_SOCCER.md`
- Tests: `tests/test_mjlab_soccer_scene.py`, `_motion.py`, `_game.py`, `_vecenv.py`, `_tools.py`.

---

### Task 1: The scene

**Files:** Create `rl_games/envs/mjlab_soccer/__init__.py`, `scene.py`; Test `tests/test_mjlab_soccer_scene.py`.

**Interfaces:**
- Produces: constants `PITCH = (14.0, 10.0)`, `GOAL = (2.6, 1.2)`, `WALL_MARGIN = 1.0`, `BALL_RADIUS = 0.11`,
  `BALL_MASS = 0.43`; `player_names(team_size) -> tuple[str, ...]` (`('home_0',)` for `team_size=0`, the
  solo stage; else home players first: `home_0, home_1, away_0, away_1`);
  `soccer_scene_cfg(num_envs: int, team_size: int) -> SceneCfg` with entities `terrain` (plane), the players,
  `ball`, and the pitch (walls, goal frames) added through `SceneCfg.spec_fn`; `env_spacing` 24 m;
  `sim_sizes(team_size) -> dict` (`nconmax`, `njmax` per scene).

- [ ] **Step 1: failing tests** (CPU only: compile the scene's spec with one env and inspect the `MjModel`)
  - `test_solo_scene_has_one_g1_a_ball_and_a_pitch`: nu 29; a sphere geom of size 0.11 and mass 0.43; four
    wall geoms whose inner faces are at x = ±8.0 and y = ±6.0 (lines plus the margin); two goal frames.
  - `test_2v2_scene_has_four_g1s_apart`: nu 116; at the rest state the four pelvises are at least 2 m apart
    and no contact joins two different players (`mj_forward`, then every contact's two bodies share a root
    or one of them is the world).
  - `test_goal_mouth_is_open`: a ray along +x from the centre at height 0.5 m passes x = 7.0 (the line)
    without hitting a wall before x = 7.0 + 0.5, and hits one behind the goal; at y = 2.0 (outside the 2.6 m
    mouth) the wall is hit at 8.0.
  - `test_player_names`.
- [ ] **Step 2:** run, expect import errors.
- [ ] **Step 3:** implement. Each extra player is mjlab's `get_g1_robot_cfg()` with its `spec_fn` wrapped so
  the pelvis is moved in the spec too (the model is put on the GPU from its rest state; players at the origin
  make 1,145 contacts). Walls 1.0 m high; behind each goal mouth a box 0.6 m deep (posts, back, no bar needed
  physically: the mouth's height is used by goal detection).
- [ ] **Step 4:** run, expect PASS.
- [ ] **Step 5:** ledger line.

### Task 2: The reference motion

**Files:** Create `rl_games/envs/mjlab_soccer/motion.py`; Test `tests/test_mjlab_soccer_motion.py`.

**Interfaces:**
- Consumes: mjlab's G1 spec (CPU `MjModel`, for joint order and forward kinematics).
- Produces: `KEY_BODIES` (both ankle roll links, both wrist yaw links, the torso link);
  `AMP_FRAME_DIM = 1 + 6 + 3 + 3 + 29 + 29 + 15 = 86` (root height; root orientation with the heading taken
  out, as two columns; linear and angular velocity in the heading frame; joint angles; joint speeds; key body
  positions relative to the root in the heading frame);
  `amp_frame(root_pos, root_quat, lin_vel_w, ang_vel_w, joint_pos, joint_vel, key_pos_w) -> (..., 86)`,
  the one function used for the clips and for the simulation;
  `heading_quat(quat_wxyz) -> (..., 4)`;
  `class G1Motion(directory, sets: dict[str, tuple[str, ...]], device, fps=50.0, trim: dict | None = None)`
  with `.frames (F, 86)`, `.root_pos (F, 3)`, `.root_quat (F, 4)` wxyz, `.joint_pos (F, 29)` in mjlab's joint
  order, `.lin_vel`, `.ang_vel`, `.joint_vel`, `.clip_of (F,)`, `.set_of (F,)`;
  `sample_windows(n, steps, generator, set_name=None) -> (n, steps * 86)` oldest frame first;
  `sample_states(n, generator, set_name) -> indices (n,)`.
  Default sets: `locomotion` = walk, run, sprint clips; `get_up` = fallAndGetUp clips.

- [ ] **Step 1: failing tests**
  - `test_clips_are_resampled_to_50_hz`: `run1_subject2` has 7,135 rows at 30 fps → `round(7134 / 30 * 50) + 1`
    frames; joint angles at a resampled instant that falls on a source row equal that row within 1e-5.
  - `test_velocities_match_finite_differences`: root positions integrated from `lin_vel` over 1 s stay within
    2 cm of `root_pos`.
  - `test_amp_frame_is_heading_invariant`: rotating a state about z by 1.3 rad leaves `amp_frame` unchanged
    within 1e-5; raising it by 0.1 m changes only the first number.
  - `test_csv_quaternion_order`: the first frame of a walk clip gives an upright pelvis (z axis of the root
    within 15° of vertical) — the CSV is x, y, z, w.
  - `test_key_bodies_from_forward_kinematics`: both ankles of a standing frame are below the root by 0.5 to
    0.9 m.
  - `test_windows_stay_inside_one_clip` and `test_sets`: a `get_up` window never contains a locomotion frame.
- [ ] **Step 2:** run, expect failures. **Step 3:** implement (linear interpolation and slerp; velocities by
  central differences at 50 Hz; forward kinematics with `mujoco.mj_kinematics` on the CPU model, batched over
  frames in a loop at load time; cache the result as an `.npz` beside nothing in the repo:
  `~/.cache/rl_games_g1_motion/`). **Step 4:** PASS. **Step 5:** ledger line.

### Task 3: The environment config and the game

**Files:** Create `env_cfg.py`, `game.py`; Test `tests/test_mjlab_soccer_game.py`.

**Interfaces:**
- Consumes: Task 1's scene, Task 2's `G1Motion` and `amp_frame`.
- Produces:
  - `soccer_env_cfg(num_envs, team_size, episode_seconds=30.0, randomize=True, noise=True, history=5)
    -> ManagerBasedRlEnvCfg`: one `JointPositionActionCfg` per player (scale `G1_ACTION_SCALE`, default
    offset), in `player_names` order; one observation group per player, named as the player, terms
    `base_ang_vel`, `projected_gravity`, `joint_pos`, `joint_vel`, `actions` with mjlab's walking-task noise,
    `history_length=history`, flattened: `PROPRIO_DIM = 93 * 5 = 465`; a group `critic_<player>` without noise
    plus `base_lin_vel` and the root height (privileged, `CRITIC_EXTRA = 4`); startup events per player:
    foot friction 0.3 to 1.2, encoder bias ±0.015, torso centre of mass as mjlab's G1 walking task; interval
    pushes as there; termination: time-out only; no rewards, no commands.
  - `class SoccerGame(env, motion: G1Motion, team_size, reward: dict, spawn: dict, seed)`:
    - `spawn(env_ids)`: places every player and the ball of those scenes. Per player a kind is drawn:
      `clip` (a `locomotion` state), `lying` (the fallen bank), `get_up` (a `get_up` state), with
      `spawn = {'lying': 0.2, 'get_up': 0.2}`; clearances of the Review Focus; the solo player's side
      (which goal it attacks) is drawn per scene.
    - `fallen_bank(size=1024)`: built once by dropping players from clip states with a random tilt and zero
      actions for 3 s; keeps those whose pelvis is below `DOWN_HEIGHT = 0.45`.
    - `observe() -> (N, P, GAME_DIM)`: in the player's heading frame, sides mirrored so that every player
      attacks +x: ball position 3 and velocity 3 (world velocity, rotated), own goal centre 2, opponents'
      goal centre 2, pitch pose 4 (x, y over the half sizes; cos and sin of the heading), and per other
      player (team mates first, then opponents) position 2, velocity 2, heading cos and sin 2, down 1.
      `GAME_DIM = 14 + 7 * (P - 1)`.
    - `after_step() -> dict` with `reward (N, P)`, `terms` (each term, for the report), `goals (N, 2)`,
      `down (N, P)`, `broken (N,)`; re-places the ball of scenes that scored (nothing else); restarts broken
      scenes.
    - `amp_frames() -> (N, P, 86)`; `privileged() -> (N, P, ...)` for the critic.
    - reward terms: `goal`, `ball_to_goal`, `to_ball` (team's closest player, shared), `time`, `upright`
      (`clip((head_height - 0.3) / 0.9, 0, 1)`, weight `reward['upright']`, default 1.0, also x 0.1),
      `action_rate` (`-reward['action_rate'] * mean(Δa²)`, default 0.1), all dense terms zero for a broken
      scene.
    - `assist(strength)`: an upward force on the torso of every player that is down, `strength` x its weight.

- [ ] **Step 1: failing tests** (GPU, 16 scenes unless said)
  - `test_proprio_has_no_linear_velocity_or_height`: the group's term names are exactly the five; its width 465.
  - `test_game_observation_frames`: player at the origin facing +y (world), attacking +x, ball at (0, 2, 0.11)
    → ball position ≈ (2, 0, ·) in its frame; the same scene with the player attacking −x and facing −y, ball
    at (0, −2): the same observation.
  - `test_game_observation_is_finite_when_lying`: every player from the fallen bank: all finite, heading unit.
  - `test_reward_terms` (parametrised): ball moving at 2 m/s towards the attacked goal → `ball_to_goal`
    0.1 x 0.5 x 2; a player moving at 2 m/s at the ball → `to_ball` 0.1 x 0.25 x 2; standing → `upright` near
    0.1; lying → 0; every step `time` −0.005.
  - `test_goal_is_detected_and_only_the_ball_moves`: ball put 0.2 m behind the attacked goal line inside the
    mouth → `goals[:, 0] == 1`, reward +15, the ball is back on the pitch, the players' positions unchanged.
  - `test_ball_over_the_bar_or_wide_is_no_goal`.
  - `test_spawn_keeps_clearances` (64 scenes, team_size 2, ten spawns).
  - `test_spawn_kinds`: with `{'lying': 1.0}` every pelvis is below 0.45 after spawn; with `{}` above 0.55.
  - `test_nobody_is_moved_after_a_fall`: zero actions for 4 s: players are down, no pelvis jumped more than
    0.3 m in a step, no scene restarted.
  - `test_broken_scene_restarts_alone`: one scene's `qpos` set to NaN → that scene's `broken`, its reward 0,
    its neighbours untouched.
  - `test_assist_pulls_only_the_fallen`.
- [ ] **Step 2:** run, expect failures. **Step 3:** implement. **Step 4:** PASS. **Step 5:** ledger line.

### Task 4: The rl_games environment and the training config

**Files:** Create `rl_games/envs/mjlab_soccer_vecenv.py`, `rl_games/configs/mjlab/g1_soccer_controller_amp.yaml`;
Modify `rl_games/common/env_configurations.py` (register `mjlab_soccer`, lazy import);
Test `tests/test_mjlab_soccer_vecenv.py`.

**Interfaces:**
- Consumes: `soccer_env_cfg`, `SoccerGame`, `G1Motion`.
- Produces: `MjlabSoccerVecEnv(config_name, num_actors, **env_config)`; `num_actors` is the number of players
  (`num_actors // P` scenes); kwargs `team_size` (0 solo), `episode_seconds`, `disc_obs_steps` (10), `reward`,
  `spawn`, `assist: {start: float, steps: int}` (linear to zero over `steps` env steps), `motion`
  (`directory`, `sets`, `trim`), `randomize`, `noise`, `seed`, `device`, `report` (steps between report lines);
  unknown keys raise. `reset() -> {'obs': (A, 465 + GAME_DIM), 'states': (A, obs + privileged)}`;
  `step(actions (A, 29))` → obs, reward `(A,)`, dones `(A,)` (a scene's time-out or restart ends all its
  players), infos `{'time_outs', 'disc_obs' (A, 860)}`; `fetch_disc_obs_demo(n)`: `demo_share` of the windows
  from `get_up`, the rest from `locomotion` (`demo_share: 0.3`); `get_env_info()` with `disc_obs_space`,
  `state_space`, `autoreset_mode: 'same_step'`; `pop_stats()`; scenes start with their clocks spread over the
  match length. Actors are scene-major, player-minor.
- The config: `amp_continuous`, 4,096 solo scenes, horizon 32, the CMU get-up config's network and AMP
  settings, `task_reward_w: 1.0`, `disc_reward_w: 0.1` (the spec's balance; tuned on the first runs),
  `gamma: 0.995`, central value on `states` if `amp_continuous` supports it (else the actor's observation; a
  ruling), `assist: {start: 0.5, steps: 40000}`, `max_frames: 3000000000`.

- [ ] **Step 1: failing tests**
  - `test_shapes_and_spaces` (solo and 2v2, 8 scenes).
  - `test_disc_obs_is_the_last_ten_frames`: after 12 steps the last 86 numbers of `disc_obs` equal
    `game.amp_frames()`; after a scene's reset its history holds the frames of its new state only (repeated),
    never the previous match's.
  - `test_time_outs_mark_every_reset`.
  - `test_demo_windows_come_from_both_sets`.
  - `test_assist_fades`: strength at step 0, half way, and after `steps`.
  - `test_unknown_setting_raises`.
  - `test_config_builds_and_trains_two_epochs`: the yaml with 64 actors and `max_epochs: 2` runs through
    `runner.py`'s `Runner` without error and writes a checkpoint.
  - `test_main_venv_import` (no mjlab needed): `rl_games.common.env_configurations` imports with
    `sys.modules['mjlab'] = None`.
- [ ] **Step 2:** run, expect failures. **Step 3:** implement. **Step 4:** PASS. **Step 5:** ledger line.

### Task 5: Tools and the document

**Files:** Create `rl_games/envs/mjlab_soccer_tools.py`, `docs/MJLAB_G1_SOCCER.md`; Test `tests/test_mjlab_soccer_tools.py`.

**Interfaces:**
- Produces: `measure(env, policy, seconds) -> dict` (`falls`, `seconds_between_falls`, `upright_fraction`,
  `get_ups`, `goals_per_minute`, `ball_reach_speed`, `scenes_restarted`); `evaluate(config, checkpoint,
  players, seconds, seed, **overrides)` (standing starts, no assist); `getup(...)` (every player lying;
  `standing`: share standing from 8 s to 10 s; `median_seconds_to_stand`); `video(config, checkpoint, out,
  seconds, seed)` (one scene, mjlab's offscreen renderer, written as H.264 through imageio-ffmpeg);
  `speed(team_size, scenes, steps)` (robot steps a second); a CLI with these commands.

- [ ] **Step 1: failing tests**: `test_measure_counts_a_fall_and_a_get_up` (a scripted height trace through
  a stub env); `test_evaluate_has_no_assist_and_standing_starts` (the overrides reach `make_env`);
  `test_getup_starts_everyone_lying`; `test_video_is_h264` (2 s, `ffprobe`-free: the file's `avc1` box).
- [ ] **Step 2–4:** as above. **Step 5:** the document (what the env is, the settings table, how to train,
  measure and film; the real-robot rules), ledger line.

---

## Operations (after the tasks and the review)

1. **Goal 2:** `speed` on the idle card: solo 4,096 and 8,192 scenes; 2v2 at 1,024, 2,048, 4,096 scenes, all
   players driven. Into the document and the spec.
2. **Controller run** `g1c1` in `~/humanoid_soccer_runs/` (config copy with `train_dir`), log watched for
   warnings; first look at 300M steps: `evaluate`, `getup`, a video.
3. **Gates 3–7** on the latest checkpoint at 1B, 2B, 3B steps; three seeds for the numbers that are reported;
   video to Denys (H.264). Budget: 3B steps an attempt, two attempts; a split into run-then-get-up is allowed.
4. Results into the document, the spec and the ledger; final message with "Rulings I made" and "Deferred
   minors".
