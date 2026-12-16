# Humanoid soccer, run stage: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** CMU humanoids in the GPU soccer sim, trained from scratch with `amp_continuous` to run to the ball with a gait that reads as the reference running (Goal 3 of the spec).

**Architecture:** A motion library holds the CMU clips and the discriminator's per-frame observation. A humanoid sim class reuses the BoxHead sim's two physics backends (`WarpPhysics`, `MujocoPhysics`) and adds per-player episodes: a player that falls or times out is put back on a reference frame while the match goes on. A vecenv on top exposes the `amp_continuous` protocol (`disc_obs`, `fetch_disc_obs_demo`, same-step reset).

**Tech stack:** torch, MuJoCo 3.12, MuJoCo Warp 3.12, dm_control 1.0.41 (model building only), h5py, rl_games `amp_continuous`.

**Spec:** `docs/superpowers/specs/2026-12-09-humanoid-soccer-amp-design.md`. This plan covers Goals 1 and 3; Goal 2 is done (`docs/AMP.md`); Goal 4 (the soccer stage) gets its own plan after the run-stage gate.

## Global constraints

- Worktree `soccer-warp`, main venv, `LD_LIBRARY_PATH=/usr/lib/wsl/lib`. Nothing committed or pushed unless Denys asks.
- BoxHead (`dmc_soccer_warp_sim.py`, `dmc_soccer_warp.py`) keeps working: its tests pass unchanged.
- Tests run on the CPU physics backend and need no GPU. They need the CMU file (`cmu_mocap_data.get_path_for_cmu('2019')`); the test modules skip without it.
- Names follow the port, not the spec's older wording: `infos['disc_obs']`, `fetch_disc_obs_demo(n)`, `env_info['disc_obs_space']`, `autoreset_mode: same_step`, `infos['time_outs']`.

## Facts measured before planning (2026-12-10)

- 1v1 model as dm_control builds it for humanoids (regulation ball r 0.117 m, 0.45 kg; mini football goal; pitch 200 to 700 m2): nq 133 (ball 7, then 63 a player), nv 130, nu 112. A player's 56 hinge joints are in the motion file's joint order; its 56 actuators are in alphabetical order, position servos whose target is `mid + half * ctrl` of the joint range, kp 20 to 150.
- Root body frame: x sideways, **y up, z forward**. The file's `velocity` is world linear velocity, `angular_velocity` is in the root's own frame (free-joint convention), `appendages` is `(xpos - root) @ R` for rradius, lradius, rfoot, lfoot, head. Integrating a frame's velocities over 0.03 s gives the next frame to 1e-7.
- Reference frames penetrate the ground by up to 7 cm. A reference pose held open loop falls in about 0.4 s.
- Running clip (009_01): head height 1.35 to 1.46 m, root 0.85 to 0.95 m.
- GPU, 6 substeps, random controls, fallen players re-placed: 116k agent steps/s at 4,096 matches, 129k at 8,192; at most 82 constraint rows and 16 contacts per match seen; 5 to 6 GB.

## Review focus

1. A match whose physics goes non-finite: its players and ball are re-placed, the agents get a time-out, the count is reported; training goes on.
2. Contact or constraint buffer overflow on the GPU: reported by the health check with the buffer to raise, not silent.
3. A clip shorter than the discriminator window, or a clip list that selects nothing: an error at load that names the clip or the rule.
4. A player that walks off the pitch: re-placed as a time-out, not left to walk on the infinite plane.
5. A checkpoint trained on the GPU evaluated on the CPU backend (video): same observation and action layout.

---

### Task 1: Motion library and the discriminator's frame observation

**Files:** Create `rl_games/envs/dmc_soccer_motion.py`, `tests/test_dmc_soccer_motion.py`.

**Interfaces (produces):**
- `AMP_FRAME_DIM = 140`, `JOINTS = 56`, `APPENDAGES = 5`.
- `amp_frame(root_pos, root_quat, lin_vel_world, ang_vel_local, joints, joints_vel, appendages_root) -> (..., 140)`: torch, any leading shape. Layout: root height (1); the first two columns of `Rh^T R` (6), `R` the root rotation and `Rh` the rotation about world z by the heading, the heading being the direction of the root's z axis on the ground; `Rh^T v` (3); `Rh^T R w` (3); joints (56); joint velocities (56); `Rh^T R a` for the five appendages (15).
- `heading_of(root_quat) -> (...)` and `yaw_quat(angle) -> (..., 4)`, `quat_mul`, `quat_to_mat` (wxyz).
- `class MotionLibrary(subjects=('009', '016', '035', '127'), clips=None, min_mean_speed=0.7, min_root_height=0.7, path=None, device='cpu', dtype=torch.float32)`: loads with h5py. `clips` (explicit names) overrides the rule; the rule keeps a subject's clips whose mean horizontal root speed is at least `min_mean_speed` and whose lowest root height is at least `min_root_height`. Attributes: `names`, `clip_start (C,)`, `clip_length (C,)`, per-frame tensors `root_pos (F,3)`, `root_quat (F,4)`, `lin_vel`, `ang_vel`, `joints (F,56)`, `joints_vel`, `appendages (F,15)`, `frames (F,140)`, `dt = 0.03`, and `min_head_height`, `min_root_height_seen`.
- `sample_frames(n, generator, min_history=0) -> (n,) long`: clip uniform, then a frame uniform among those with at least `min_history` earlier frames in the clip.
- `windows(frame_index, steps) -> (n, steps * 140)`: the `steps` frames ending at each index, oldest first.
- `sample_windows(n, steps, generator) -> (n, steps * 140)`.
- Errors: `ValueError` naming the rule when nothing is selected, naming the clip when one is shorter than a requested window.

- [ ] Tests first (`tests/test_dmc_soccer_motion.py`), then the module:
  - `test_rule_keeps_runs_and_drops_standing`: `'CMU_009_01' in names`, `'CMU_016_01' not in names`, every kept clip has at least 20 frames.
  - `test_frame_layout`: for a frame of `CMU_009_01`: `frames[i, 0] == root_pos[i, 2]`; forward speed `frames[i, 7] > 2.5`; joints at `[13:69]` equal `joints[i]`; 140 wide.
  - `test_frame_does_not_depend_on_heading_or_place`: turn a state by a random yaw (`yaw_quat`, rotate `lin_vel`) and shift it: `amp_frame` unchanged to 1e-5.
  - `test_windows_end_at_the_frame_and_stay_in_the_clip`: `windows(idx, 10)` equals `frames[idx-9 .. idx]` concatenated; `sample_frames(n, g, min_history=9)` never returns a frame within 9 of its clip's start.
  - `test_short_clip_and_empty_rule_raise`.
- [ ] Run: `pytest tests/test_dmc_soccer_motion.py -q` → all pass.

### Task 2: The humanoid sim

**Files:** Create `rl_games/envs/dmc_soccer_humanoid_sim.py`, `tests/test_dmc_soccer_humanoid.py`. Read-only reuse of `WarpPhysics`, `MujocoPhysics`, `PITCH_FIELDS`, `ARENA_SITES`, `ARENA_KEYS`, `_id`, `_sensor`, `player_names`, `others_of`, `_Ratios` from `dmc_soccer_warp_sim.py`.

**Interfaces (produces):**
- `CONTROL_TIMESTEP = 0.03`, `ACTION_DIM = 56`.
- `build_humanoid_models(team_size, pitch_scale, pitch_grid, disable_walker_contacts, noslip_iterations) -> (models, half_sizes)`: dm_control's humanoid setup (regulation ball, `MINI_FOOTBALL_GOAL_SIZE`, pitch from `MINI_FOOTBALL_{MIN,MAX}_AREA_PER_HUMANOID` times the number of players, `field_box=True`), `Humanoid(..., initializer=None)`.
- `class HumanoidSoccerSim(num_matches, motion, team_size=1, device='cuda:0', seed=0, pitch_scale=1.0, pitch_grid=4, disable_walker_contacts=True, episode_seconds=10.0, fall_head_height=0.9, fall_root_height=0.55, out_margin=3.0, physics='warp', noslip_iterations=None, threads=1, nconmax=None, njmax=None, cuda_graph=True)`; buffer defaults 32 contacts and 100 constraint rows a player.
  - `reset() -> obs`; `step(actions (M,P,56))` writes the controls (actuator order), steps, handles goals; afterwards `fallen`, `timed_out`, `out`, `scored (M,2)` are set; it does not re-place players.
  - `amp_frame() -> (M,P,140)` from the current state, through `dmc_soccer_motion.amp_frame`.
  - `respawn(mask (M,P)) -> frame index (n,)`: reference frames (`motion.sample_frames(n, rng, min_history)` with `min_history` an attribute the vecenv sets) at a uniform spot within 80% of the field and a uniform heading; positions, velocities, zeroed warm start for those dofs, then `physics.refresh()`.
  - `observe() -> dict of (M,P,d)`; `OBS_KEYS(team_size)` gives the policy order: `joints_pos 56, joints_vel 56, body_height 1, world_zaxis 3, appendages_pos 15, sensors_gyro 3, sensors_velocimeter 3, prev_action 56, ball_ego_position 3, ball_ego_linear_velocity 3, ball_ego_angular_velocity 3`, the eight arena landmarks (3 each, root frame, away players mirrored as BoxHead), then per other player `ego_position 3, ego_linear_velocity 3, ego_orientation 9, ego_end_effectors_pos 12, end_effectors_pos 12`. 1v1: 265 numbers.
  - `root_velocity() -> (M,P,3)` world, `root_position()`, `ball_position() (M,3)`, `ball_velocity()`.
  - `health(clear=True)` as BoxHead's; `diverged` counts matches re-placed after a non-finite state.
- A goal: `scored` set for that step, the ball re-placed at a uniform spot of the field at rest. The match never ends.
- Fallen: head below `fall_head_height` or root below `fall_root_height`. Timed out: the player's own step count reached `episode_seconds / 0.03`. Out: the root more than `out_margin` beyond the pitch half sizes.

- [ ] Tests first (CPU backend, `pitch_grid=1`, 2 matches), then the sim:
  - `test_model_and_sizes`: `nu == 112`, every `OBS_KEYS` entry present with its width, sum 265.
  - `test_reference_frame_in_the_sim_reproduces_the_library_frame`: after `reset()`, `amp_frame()` equals `motion.frames[index]` of the frames placed, to 1e-4.
  - `test_fall_is_seen_and_only_that_player_is_replaced`: lower one player's root to 0.3 m, step: `fallen` true for it alone; `respawn(fallen)` leaves the other player's and the ball's `qpos` untouched and puts the fallen one back above the thresholds.
  - `test_time_limit_is_per_player`: `episode_seconds=0.09`: after 3 steps `timed_out` is true and `fallen` false for a player just placed.
  - `test_goal_replaces_the_ball_and_names_the_side`: ball placed inside the away goal box: `scored[:, 1]` set, ball back inside the field, players untouched.
  - `test_actions_drive_the_named_joint`: action +1 on one actuator for a pinned-in-the-air check is not needed; assert `ctrl` equals the action and `prev_action` in `observe()` equals it.
  - `test_ball_observation_is_in_the_root_frame`: `ball_ego_position` equals `(ball - root) @ R`.
  - `test_leaving_the_pitch_is_out`, `test_non_finite_match_is_replaced_and_counted`.
- [ ] Run the new tests and `tests/test_dmc_soccer_warp.py tests/test_dmc_soccer_scripted.py` → all pass.

### Task 3: The vecenv, config, GPU check

**Files:** Create `rl_games/envs/dmc_soccer_humanoid.py`, `rl_games/configs/dm_control/humanoid_soccer_run_amp.yaml`; modify `rl_games/common/vecenv.py` (`_create_dmc_soccer_warp` dispatches on `walker_type`); tests appended to `tests/test_dmc_soccer_humanoid.py`.

**Interfaces (produces):**
- `class HumanoidSoccer(IVecEnv)`: `__init__(config_name, num_actors, **kwargs)`; kwargs: `walker_type` (ignored), `team_size`, `device`, `seed`, `disc_obs_steps=10`, `reward={'speed_to_ball': 1.0, 'speed_cap': 4.0}`, `motion={...MotionLibrary kwargs}`, `health_every=2000`, and the sim's own. `num_actors` is the number of players: matches = `num_actors / (2 * team_size)`.
- `step(actions (N,56))`: clamps to [-1, 1]. Reward `speed_to_ball * clip(v . u / speed_cap, 0, 1)`, `v` the root's horizontal velocity, `u` the unit vector to the ball. `dones = fallen | timed_out | out | diverged`, `infos['time_outs'] = dones & ~fallen`. `infos['disc_obs']`: the window that ends at the state this step produced, before any re-placement. A re-placed player's history becomes the 10 reference frames ending at its spawn frame. Returns the observation after re-placement.
- `fetch_disc_obs_demo(n)`, `get_env_info()` with `disc_obs_space` (1400), `autoreset_mode: 'same_step'`, `agents: 1`, `value_size: 1`.
- Attributes for tools: `sim`, `motion`, `stats` (running sums since the last `pop_stats()`: agent steps, falls, far steps and speed-to-ball summed over them, "far" meaning the ball more than 3 m away).

- [ ] Tests first, then the vecenv:
  - `test_env_info_and_shapes`.
  - `test_disc_obs_ends_before_the_reset_and_obs_after`: force a fall: the last frame of that row's `disc_obs` has root height below 0.55, the returned observation's `body_height` is above it, `dones` 1, `time_outs` 0.
  - `test_history_after_a_reset_is_the_reference_window`: next step, the first 9 frames of that row's `disc_obs` equal the library frames before its spawn frame.
  - `test_time_out_flag`, `test_reward_is_capped_speed_to_the_ball` (set the root velocity towards the ball at 2 and 6 m/s: 0.5 and 1.0; away from it: 0).
  - `test_fetch_disc_obs_demo`.
  - `test_amp_agent_trains_two_epochs` (CPU backend, 4 players, horizon 8): losses finite, `amp/disc_reward_mean` finite.
- [ ] Config: `amp_continuous`, network and `amp` block of `rl_games/configs/mimickit/amp_steering_humanoid.yaml` (incl. `freeze_sigma: True`, sigma 0.05), `num_actors 8192`, `horizon_length 32`, `minibatch_size 32768`, `mini_epochs 5`, `learning_rate 5e-5`, `disc_minibatch_size 16384`, `games_to_track 4096`, `max_frames 2000000000`, `save_frequency 200`.
- [ ] GPU check: 400 training epochs (about 100M frames). Expected: no health warnings, `fps total` at least 60k, discriminator accuracies in (0.6, 1.0), finite losses. Record frames per second and GPU memory.

### Task 4: Measurement and video tools

**Files:** Create `rl_games/envs/dmc_soccer_humanoid_tools.py`; tests appended.

**Interfaces (produces):**
- `load_player(config_path, checkpoint, env) -> callable(obs, deterministic) -> actions`.
- `evaluate(config_path, checkpoint, players=2048, seconds=60.0, seed=5, deterministic=True, **env_overrides) -> dict`: `speed_to_ball_far` (m/s, mean over agent steps with the ball more than 3 m away), `seconds_between_falls` (agent seconds / falls; the run's `episode_seconds` raised to `seconds` so only falls end an episode), `falls`, `far_fraction`, `style_reward` (mean, by the checkpoint's own discriminator), `task_reward`.
- `video(config_path, checkpoint, out, seconds=20.0, seed=1)`: one match on the CPU backend, camera following player 0, mp4 at 1/0.03 fps.
- CLI: `python -m rl_games.envs.dmc_soccer_humanoid_tools evaluate|video --config ... --checkpoint ...`.

- [ ] `test_evaluate_counts_falls_and_speed` with a scripted "policy" (zero actions: everyone falls; `falls > 0`, `seconds_between_falls < 2`).
- [ ] Evaluate and render the Task 3 checkpoint: both run end to end.

### Task 5: The run stage

- [ ] Run 1 with the config as written, to 500M frames; `evaluate` at the end and every checkpoint worth a look. Read: episode length, task reward, style reward, discriminator accuracies, falls.
- [ ] Tune within the spec's budget (5 runs, each up to 2B frames) in this order, one change at a time, each recorded in the ledger with its reason: `task_reward_weight` / `disc_reward_weight`; `speed_cap` and clip list (more running clips, fewer walks); `num_actors` and `minibatch_size`; policy learning rate; an action offset around a standing pose; fall thresholds.
- [ ] Pass mark (spec Goal 3), on `evaluate` with 2,048 players for 60 s: `speed_to_ball_far >= 2.5` m/s, `seconds_between_falls >= 20`, and a video in which the gait reads as running. If not met within the budget: stop, report the best run with numbers and video; a walk or jog is a partial result.
- [ ] `docs/DMC_SOCCER_HUMANOID.md`: what the env is, settings, the measured facts above, results with the config and checkpoint path, what was tried. Update the spec's status line.
