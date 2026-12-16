# Humanoid soccer, stage L: the command-following body — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task (native execution, as for the run and get-up stages). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Continue the run-and-get-up policy into one that follows a command (a direction and a speed), trained
among a ball that stays and another solid player, and measure it against gates 1 to 6 of the design.

**Architecture:** A `command` mode of the `HumanoidSoccer` vecenv: the policy input becomes the player's own
body plus the command, the task reward becomes MimicKit's steering reward, and a sampler draws the commands. A
tool rewrites the get-up checkpoint for the new input so that the policy starts as "run at a point 5 m away in
the commanded direction". Stage H (the team policy) is a separate plan, written after stage L passes.

**Tech Stack:** rl_games `amp_continuous`, MuJoCo Warp (GPU) with the MuJoCo CPU backend for tests, pytest.

**Spec:** `docs/superpowers/specs/2026-12-11-humanoid-soccer-hierarchy-design.md` (stage L, goals 1 to 6)

## Global Constraints

- Nothing is committed or pushed (standing rule); the plan has no commit steps.
- Tests run on the CPU backend (`physics: mujoco`) in `tests/test_dmc_soccer_humanoid_command.py`; run with
  `LD_LIBRARY_PATH=/usr/lib/wsl/lib /mnt/d/ubuntu/git/rl_games/venv/bin/python -m pytest`.
- With `command` unset every existing behaviour, observation and test is unchanged.
- Measures: 2,048 players, mean actions, no training help; the 5090 only (Viktor's cards are booked).
- Budget: 2B frames an attempt, two attempts; a miss goes back to Denys.
- Videos for Denys are re-encoded to H.264.

## Review Focus

- A player standing on its target (the ball under it, the other player on top of it): the direction must stay
  finite and of length 1.
- A match restarted after non-finite physics: its players get fresh commands and a finite observation.
- `to_command` given a checkpoint that is not a 265-input humanoid policy: a clear error, nothing written.
- A down player must not be paid for "following" a slow or zero command by lying still.
- `command` with `team_size: 2`: the at-a-player source never picks the player itself.

---

### Task 1: The command and its observation

**Files:** Modify `rl_games/envs/dmc_soccer_humanoid.py`; Test `tests/test_dmc_soccer_humanoid_command.py` (new)

**Interfaces — produces:**
- env_config `command`: `None` (off), `True` (defaults) or a mapping with any of `mix` (shares of `held`,
  `ball`, `player`, `jitter`; default 0.4 / 0.3 / 0.15 / 0.15), `hold_seconds` ([1.0, 5.0]), `speed`
  ([0.5, 4.0]), `stop_prob` (0.15), `jitter_steps` (5), `target_distance` (5.0), `external` (False: the
  sampler runs; True: commands change only through `set_commands`). Unknown keys raise.
- `env.cmd_dir` (M, P, 2) world unit vectors, `env.cmd_speed` (M, P) m/s.
- `env.set_commands(direction, speed, frame='world'|'heading')`: (M, P, 2) and (M, P); directions are
  normalised, a zero vector keeps the old direction; `heading`: relative to each player's heading.
- Observation in command mode, `command_obs_layout()`: the eight body keys of `obs_layout` (193 numbers), then
  `command_target` (3) and `command_speed` (1): 197. `command_target` is the point `target_distance` away in
  the commanded direction, at the height a resting ball's sensor reads, in the frame of `ball_ego_position`.

- [ ] **Step 1: failing tests**
  - `test_command_observation_has_the_body_and_the_command`: `make_env(command=True)` → obs (4, 197), finite;
    the first 193 columns equal those of a `command=None` env built with the same seed.
  - `test_command_target_reads_as_a_ball_at_that_point`: external commands; move the real ball to
    `root_xy + 5 * cmd_dir` as `_place_ball` puts one, refresh, observe: `command_target` of a player equals
    the sim's `ball_ego_position` for it (atol 1e-6).
  - `test_set_commands_in_the_heading_frame`: direction (1, 0) in the heading frame is the player's heading in
    the world; a zero direction keeps the old one; speeds are stored.
  - `test_unknown_command_setting_is_refused`, `test_without_command_nothing_changes` (obs dim 265).
- [ ] **Step 2:** run, expect failures on the unknown setting `command`.
- [ ] **Step 3:** implement; `_flatten` takes the layout in force.
- [ ] **Step 4:** run the new file and `tests/test_dmc_soccer_humanoid.py tests/test_dmc_soccer_humanoid_getup.py`; all pass.

### Task 2: The steering reward and its statistics

**Files:** Modify `rl_games/envs/dmc_soccer_humanoid.py`; Test the new file

**Interfaces — consumes** Task 1's `cmd_dir`, `cmd_speed`. **Produces:**
- reward setting `steering` (weight, default 0.0; above 0 needs `command`). The term, for the command in force
  during the step: `0.7 * exp(-0.5 * |speed * dir - v_xy|^2)`, set to 0 when `speed > 0` and `v_xy . dir < 0`,
  plus `0.3 * max(0, heading . dir)`; all of it 0 for a player that is down.
- `pop_stats()` keys `steering_reward` (mean of the term) and `speed_error` (mean `|speed - v_xy . dir|` over
  the steps of upright players with `speed > 0`; nan if none); the report line shows both in command mode.

- [ ] **Step 1: failing tests** (set root velocity and orientation in `qpos`/`qvel`, refresh, call
  `env.steering_reward()`):
  - on target: velocity equal to the command and facing it → 1.0; facing away, same velocity → 0.7;
  - moving against the direction → 0.3 * facing only; speed error 1 m/s → `0.7 * exp(-0.5)` + facing;
  - speed 0, standing still, facing the direction → 1.0; speed 0 with velocity backwards is not zeroed;
  - a player lying on the ground (fall-bank start) with a zero command → 0.0;
  - `steering` without `command` raises; `step` returns `steering * term + head_height term`;
  - `pop_stats` has the two keys after steps with external commands.
- [ ] **Step 2:** run, expect failures. **Step 3:** implement. **Step 4:** the three files pass.

### Task 3: The command sampler

**Files:** Modify `rl_games/envs/dmc_soccer_humanoid.py`; Test the new file

**Interfaces — produces:** `env.cmd_kind` (M, P) long: 0 held, 1 ball, 2 player, 3 jitter; `env.cmd_left`
steps to the next draw; `env.cmd_other` (M, P) the player aimed at. Drawn at reset, for a player put back or
restarted, and when `cmd_left` runs out; re-aimed after every step. A held direction points at a uniformly
random spot of the pitch (uniform in the player's own frame, and it keeps most runs off the walls).

- [ ] **Step 1: failing tests**
  - shares: 4,000 draws (`env._draw_commands(all)` on a small env, repeated) → each kind within 0.04 of its
    share; speeds: 0 for 15% (±0.03), the rest within [0.5, 4.0]; `cmd_left` within [33, 167] steps.
  - `mix={'ball': 1.0}`: after every step `cmd_dir` points from the root to the ball (atol 1e-5), norm 1.
  - `mix={'player': 1.0}`, `team_size=2`: `cmd_other` is never the player itself; direction points at it.
  - `mix={'jitter': 1.0}`: the direction changes exactly every 5 steps; `mix={'held': 1.0}`: constant between
    draws, new after `cmd_left` steps.
  - a ball placed exactly under the root: direction finite, norm 1 (the old one is kept).
  - a player put back after a fall has `cmd_left` reset; `external=True`: nothing changes over 200 steps.
  - a broken match (qpos set to nan before a step): finite observation, fresh commands.
- [ ] **Step 2–4:** as above.

### Task 4: Carrying the get-up policy over

**Files:** Modify `rl_games/envs/dmc_soccer_humanoid_tools.py`; Test the new file

**Interfaces — produces:** `to_command(checkpoint, out, count=20_000_000) -> dict` and CLI `to_command`. The
new first layers and observation normaliser have 197 inputs: the 193 body columns and the three
`ball_ego_position` columns copied (the latter become `command_target`), the speed column new (weights 0,
mean 2.0, variance 1.5). Adam's moments are re-indexed the same way. `frame` and `epoch` are set to 0,
`env_state` to None, every normaliser count to `count`. Refuses a checkpoint whose
`running_mean_std.running_mean` is not 265 long or that has no `a2c_network.actor_mlp.0.weight`.

- [ ] **Step 1: failing tests** on a synthetic checkpoint (random tensors with the real key names and shapes,
  written to `tmp_path`):
  - for a random old observation whose dropped columns sit at the normaliser's mean, the old first-layer
    output (normalise, clamp ±5, linear) equals the new one on the 197 columns picked from it plus any speed;
    for actor and critic;
  - optimizer moments have the new shape and the copied values; counts are `count`; frame 0;
  - a 100-input checkpoint raises ValueError and writes nothing; `out == checkpoint` raises.
- [ ] **Step 2–4:** as above.

### Task 5: Solid players, and the measures

**Files:** Modify `rl_games/envs/dmc_soccer_humanoid_sim.py` (`PLAYER_CLEARANCE` 2.0),
`rl_games/envs/dmc_soccer_humanoid_tools.py`; Test the new file

**Interfaces — produces:**
- `measure_follow(env, policy, speeds=(1.0, 2.0, 3.0, 4.0), deterministic=True) -> dict`: per speed a fresh
  reset, 1.5 s at 2 m/s towards a random spot of the pitch, then a new direction (towards another random spot)
  at the speed for 4 s. Keys `speed_<s>` (mean speed along the direction from 2 s to 4 s after the change),
  `within_20deg_<s>` (share moving within 20 degrees of it at 2 s), `counted_<s>` (share of players inside
  the field lines for the whole window; the others are left out), and for a final pass at speed 0:
  `stop_speed` (mean ground speed from 2 s on) and `stop_standing` (share with the head above 1 m from 2 s on).
  The env has external commands and nobody is put back.
- `follow(config_path, checkpoint, players, seed, deterministic)` and CLI `follow`; CLI flag `--at-ball` for
  `evaluate` and `video` (every command at the ball at 3 m/s: `mix {'ball': 1.0}`, `speed [3, 3]`,
  `stop_prob 0`); `getup`, `left_alone`, `evaluate`, `video` work on a command config unchanged otherwise.

- [ ] **Step 1: failing tests**
  - `test_measure_follow_scores_a_scripted_slider`: with a fake policy and the root velocity overwritten each
    step to the command (a hook), `speed_2` is 2.0 ± 0.05 and `within_20deg_2` 1.0; with zero actions the
    numbers are far off and `stop_standing` below 1.
  - `test_two_a_side_with_solid_players_steps`: `team_size=2`, `disable_walker_contacts=False`,
    `command=True`: obs (8, 197) finite over 5 steps.
  - `test_at_ball_overrides`, `test_getup_measure_runs_in_command_mode` (tiny env, random policy: returns the
    keys).
- [ ] **Step 2–4:** as above, then the neighbouring suites (humanoid, get-up, motion, AMP agent, BoxHead warp).

### Task 6: Config, docs, GPU smoke

**Files:** Create `rl_games/configs/dm_control/humanoid_soccer_command_amp.yaml`; Modify
`docs/DMC_SOCCER_HUMANOID.md`

- [ ] The get-up config with: `command: True`, `reward {speed_to_ball: 0.0, steering: 1.0, head_height: 1.0}`,
  `disable_walker_contacts: False`, `ball_reach_radius: 0.0`, no `motion` rule (the default 0.7 m/s: 115
  clips), no assist, `njmax: 500`, `nconmax: 96`, `max_frames: 2000000000`, name
  `humanoid_soccer_command_amp`. Header: the `to_command` step and the run command.
- [ ] Test: the config builds on the CPU backend with 4 players (as the other configs' test does).
- [ ] Docs: env_config rows (`command`, `reward.steering`), a section "Following a command".
- [ ] GPU smoke: 8,192 players, 300 steps from the converted checkpoint: frames a second, no overflow warning.

### After the tasks: train and gate (operations)

1. `to_command` on `getup4/nn/last_getup4_frame_3270246400_rew__542.024_.pth`; measure the converted policy
   before training with `evaluate --at-ball` (it should run at the ball as before: the check of the carry-over).
2. Train to at most 2B frames in `~/humanoid_soccer_runs/command1`; watch the report line.
3. Gates: `follow` (1 to 3), `evaluate` and `evaluate --at-ball` (4), `getup` (5), three seeds for the
   headline numbers; gate 4 once more with `team_size: 2`; videos (6), H.264.
4. Final fresh-context review of the code; results into the docs and the spec; report to Denys.
