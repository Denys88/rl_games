# Humanoid Get-up Stage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The run-stage humanoid policy, continued, gets up from the ground and runs on, and still runs as it does now.

**Architecture:** ASE's recovery episodes inside the existing humanoid soccer env: a bank of fallen states made by dropping the humanoid, a share of episodes that start from it, a share of falls that are not reset, and a per-player counter that masks the fall rule meanwhile. The discriminator's reference data gains the CMU get-up clips through a second `MotionLibrary` that is never used for placing players. All new settings default to off, so the run stage is unchanged.

**Tech Stack:** rl_games `amp_continuous`, MuJoCo Warp (GPU) and MuJoCo (CPU reference), torch, dm_control's CMU file. Python `/mnt/d/ubuntu/git/rl_games/venv/bin/python`, `LD_LIBRARY_PATH=/usr/lib/wsl/lib`.

**Spec:** `docs/superpowers/specs/2026-12-11-humanoid-getup-design.md`

## Global Constraints

- Work in the `soccer-warp` worktree. Nothing is committed or pushed unless Denys asks: the commit steps of the skill are skipped, the ledger records "no commits".
- Every new setting defaults to off (`fall_init_prob 0`, `recovery_episode_prob 0`, `recovery_steps 0`, no `demo_clips`), and with the defaults the env behaves exactly as before: the existing tests pass unchanged.
- The policy's observation stays 265 numbers and the discriminator window 10 x 140, so the run checkpoint loads.
- ASE's values are the start: `fall_init_prob 0.1`, `recovery_episode_prob 0.2`; `recovery_steps 250` (7.5 s: the CMU get-up clips take 3 to 4.6 s to bring the head above 0.9 m and 5.4 to 7.7 s in all).
- Budget: up to 1B player steps a run, up to 4 runs. Stop rule and goals as in the spec.
- Tests on the CPU backend (`physics='mujoco'`) unless the test is about the GPU.

## Review Focus

1. A player that starts fallen has no reference frames behind it: its discriminator window must be its own state, finite, and not another player's or a stale one.
2. A match restarted after non-finite physics while some of its players were recovering: counters and windows must start clean.
3. The recovery counter expiring on a player that is still down: it must become a terminal fall (not a time-out), exactly once.
4. A fallen start placed next to the ball or, with walker contacts on, on top of another player.
5. `fetch_disc_obs_demo` with a `demo_share` that rounds to zero or to all of `n`, and get-up clips shorter than the window.

---

### Task 1: Get-up clips in the discriminator's reference data

**Files:**
- Modify: `rl_games/envs/dmc_soccer_humanoid.py`
- Test: `tests/test_dmc_soccer_humanoid.py`

**Interfaces:**
- Produces: env_config keys `demo_clips` (a list of clip names, or the string `get_up` for `cmu_subsets.GET_UP.ids`) and `demo_share` (float in (0, 1), default 0.3, used only with `demo_clips`). `HumanoidSoccer.demo_motion`: a `MotionLibrary(clips=...)` on the env's device, or None. `fetch_disc_obs_demo(n)` returns `round(n * demo_share)` windows from `demo_motion` (at least 1, at most n - 1) followed by the rest from `motion`.

- [ ] **Step 1: failing tests**

```python
def test_demo_clips_add_get_up_windows_to_the_reference_data():
    env = make_env(demo_clips='get_up', demo_share=0.25)
    assert len(env.demo_motion.names) == 7 and env.demo_motion.min_head_height < 0.2
    demo = env.fetch_disc_obs_demo(64)
    assert demo.shape == (64, 1400) and torch.isfinite(demo).all()
    height = demo.reshape(64, 10, 140)[:, -1, 0]            # the root height of the newest frame
    assert (height[:16] < 0.95).all() and (height[:16] < 0.5).any()     # get-up clips never reach running height
    assert (height[16:] > 0.7).all()                        # the placing clips stay upright

def test_without_demo_clips_the_reference_data_is_the_placing_clips():
    env = make_env()
    assert env.demo_motion is None
    assert (env.fetch_disc_obs_demo(32).reshape(32, 10, 140)[:, -1, 0] > 0.7).all()

def test_demo_share_must_leave_room_for_both_kinds():
    for share in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match='demo_share'):
            make_env(demo_clips='get_up', demo_share=share)
    with pytest.raises(ValueError, match='demo_share'):
        make_env(demo_share=0.3)                            # without demo_clips it means nothing
```

- [ ] **Step 2:** run them, expect failures on the unknown settings.
- [ ] **Step 3:** implement in `HumanoidSoccer.__init__` and `fetch_disc_obs_demo`. The players are still placed from `motion` only; the sim's check of the fall thresholds stays on `motion`.
- [ ] **Step 4:** run the humanoid and motion test files, expect all green.

### Task 2: Fallen states and recovery episodes in the sim

**Files:**
- Modify: `rl_games/envs/dmc_soccer_humanoid_sim.py`
- Test: `tests/test_dmc_soccer_humanoid.py`

**Interfaces:**
- Produces, on `HumanoidSoccerSim`:
  - ctor kwargs `fall_init_prob=0.0`, `recovery_episode_prob=0.0`, `recovery_steps=0`, `fall_bank_size=1024`. Probabilities outside [0, 1] raise ValueError; either probability above 0 with `recovery_steps == 0` raises ValueError naming `recovery_steps`.
  - `down()` -> (M, P) bool: head below `fall_head_height` or root below `fall_root_height`.
  - `recovery` (M, P) long: steps left during which the fall rule does not end the player's episode.
  - `fell` (M, P) bool: the player went down on the last step while its counter was 0 (a fall event, reset or not).
  - `fallen` keeps its meaning (the episode ended by a fall): `fell` players not granted a recovery, and players whose counter reached 0 on this step while `down()`.
  - `spawn_frame` is -1 for a player placed on a fallen state.
  - `fall_bank`: dict of `qpos` (N, 63) and `qvel` (N, 62) per-player states with x = y = 0, built once in the constructor when `fall_init_prob > 0`, else None.
  - `make_fall_bank(size, steps=150)`: place every player on a reference pose at root height 1.0 m with a uniformly random orientation and zero velocity, hold one random action per player drawn from [-0.5, 0.5], step `steps` control steps with no resets, keep the players that are `down()` with root speed below 0.5 m/s; repeat passes until `size` states or 8 passes. Raises RuntimeError if no state was kept. Restores a fresh `reset()` afterwards.

- [ ] **Step 1: failing tests**

```python
def test_the_fall_bank_holds_settled_states_on_the_ground():
    sim = make_sim(matches=8, fall_init_prob=1.0, recovery_steps=50, fall_bank_size=12)
    bank = sim.fall_bank
    assert bank['qpos'].shape[1:] == (63,) and bank['qvel'].shape[1:] == (62,) and 1 <= len(bank['qpos']) <= 12
    assert (bank['qpos'][:, :2] == 0).all() and (bank['qpos'][:, 2] < 0.55).all() and (bank['qpos'][:, 2] > 0.0).all()
    assert bank['qvel'][:, :3].norm(dim=1).max() < 0.5 and torch.isfinite(bank['qpos']).all()

def test_a_fallen_start_is_down_and_keeps_its_episode_while_it_recovers():
    sim = make_sim(matches=4, fall_init_prob=1.0, recovery_steps=5)
    assert (sim.spawn_frame == -1).all() and sim.down().all() and (sim.recovery == 5).all()
    zero = torch.zeros(4, 2, 56, dtype=sim.dtype)
    for step in range(4):
        sim.step(zero)
        assert not sim.fallen.any() and not sim.fell.any() and (sim.recovery == 4 - step).all()
    sim.step(zero)                                          # the counter runs out on players still on the ground
    assert sim.fallen.all() and not sim.timed_out.any()

def test_a_fall_is_left_alone_with_the_recovery_probability():
    sim = make_sim(matches=64, recovery_episode_prob=0.5, recovery_steps=40)
    lay = sim.layout
    sim.qpos[:, lay.q_slice[:, 2]] = 0.3                     # every root at 0.3 m: all down
    sim.physics.refresh()
    sim.step(torch.zeros(64, 2, 56, dtype=sim.dtype))
    assert sim.fell.all()
    kept = sim.recovery > 0
    assert 0.3 < kept.float().mean() < 0.7 and (sim.fallen == ~kept).all()

def test_recovery_settings_are_checked():
    with pytest.raises(ValueError, match='recovery_steps'):
        make_sim(fall_init_prob=0.1)
    with pytest.raises(ValueError, match='fall_init_prob'):
        make_sim(fall_init_prob=1.5, recovery_steps=10)

def test_defaults_build_no_bank_and_grant_no_recovery():
    sim = make_sim()
    assert sim.fall_bank is None and (sim.recovery == 0).all() and (sim.spawn_frame >= 0).all()
```

Plus, for Review Focus 2 and 4:

```python
def test_a_restarted_match_starts_with_clean_recovery_counters(): ...   # recovery > 0, then NaN in that match's qpos: after the step its counters are those of fresh placements (0 or recovery_steps with spawn_frame -1)
def test_fallen_starts_keep_clear_of_the_ball_when_reaching_it_moves_it(): ...   # ball_reach_radius 1.0, fall_init_prob 1.0: every root at least 1.5 m from the ball after reset
```

- [ ] **Step 2:** run them, expect failures on the unknown keyword arguments.
- [ ] **Step 3:** implement. In `_place_players` a player drawn for a fallen start takes a bank state turned by a random yaw at `_spot`'s place; `recovery` is set to `recovery_steps` for it and 0 for a reference-frame placement. In `step`: decrement `recovery`, compute `down()`, then `fell`, the recovery draw, and `fallen` as defined above; `timed_out` excludes `fallen` as now.
- [ ] **Step 4:** run the humanoid tests, expect all green, and the BoxHead suites untouched.

### Task 3: The vecenv with recovery episodes

**Files:**
- Modify: `rl_games/envs/dmc_soccer_humanoid.py`
- Test: `tests/test_dmc_soccer_humanoid.py`

**Interfaces:**
- Consumes: Task 2's `fell`, `fallen`, `recovery`, `down()`, `spawn_frame == -1`.
- Produces: `SIM_KEYS` gains the four sim kwargs. A player placed on a fallen state has a history of `window` copies of its own placed frame. `STATS` gains `down_steps` and `get_ups`; `falls` counts `fell` (every fall event), and the new `resets_by_fall` counts `fallen`. `pop_stats()` gains `upright_fraction` (1 - down steps / agent steps), `get_ups` (a player that was `down()` and has its head above `STANDING_HEAD = 1.0` m for the first time since) and `resets_by_fall`. The report line prints the upright share and the get-ups a player-minute when recovery is on.

- [ ] **Step 1: failing tests**

```python
def test_a_fallen_start_has_its_own_frame_as_history():
    env = make_env(num_actors=8, fall_init_prob=1.0, recovery_steps=50)
    frame = env.sim.amp_frame().float()
    assert torch.allclose(env.history, frame[:, :, None].expand_as(env.history)) and torch.isfinite(env.history).all()
    _, _, dones, infos = env.step(torch.zeros(8, 56))
    window = infos['disc_obs'].reshape(4, 2, 10, 140)
    assert not dones.any() and torch.allclose(window[:, :, :-2], frame[:, :, None].expand(4, 2, 8, 140))
    assert torch.allclose(window[:, :, -1], env.sim.amp_frame().float())

def test_stats_count_fall_events_resets_and_time_on_the_ground():
    env = make_env(num_actors=8, fall_init_prob=1.0, recovery_steps=3)
    for _ in range(3):
        env.step(torch.zeros(8, 56))
    stats = env.pop_stats()
    assert stats['falls'] == 0 and stats['resets_by_fall'] == 8 and stats['upright_fraction'] == 0.0 and stats['get_ups'] == 0

def test_a_player_back_on_its_feet_counts_as_a_get_up(monkeypatch): ...   # down() True then head_height patched to 1.3: get_ups == number of players, counted once
```

- [ ] **Step 2:** run, expect failures.
- [ ] **Step 3:** implement; `_reference_history` fills the windows of `spawn_frame == -1` players from `sim.amp_frame()` and of the others from the library, for both the re-placement and the broken-match path.
- [ ] **Step 4:** run the humanoid, motion, AMP agent test files: all green.

### Task 4: Measures, config, doc

**Files:**
- Modify: `rl_games/envs/dmc_soccer_humanoid_tools.py`, `docs/DMC_SOCCER_HUMANOID.md`
- Create: `rl_games/configs/dm_control/humanoid_soccer_getup_amp.yaml`
- Test: `tests/test_dmc_soccer_humanoid.py`

**Interfaces:**
- Produces:
  - `measure_getup(env, policy, deterministic=True)` -> `{'standing': share of players with the head above 1.0 m at every step from 8 s to 10 s, 'median_seconds_to_stand': median over the players that stood, nan if none}`; the env must have been made with every player starting fallen and nobody reset for 10 s.
  - `getup(config_path, checkpoint, players=2048, seed=5, deterministic=True, **overrides)`: makes that env (`fall_init_prob=1.0`, `recovery_steps=400`, `episode_seconds=12.0`) and returns `measure_getup`'s result.
  - `left_alone(config_path, checkpoint, players=2048, seconds=60.0, seed=5, deterministic=True, **overrides)`: the run task with every fall left alone (`fall_init_prob=0.0`, `recovery_episode_prob=1.0`, `recovery_steps` and `episode_seconds` beyond the measured time); returns `measure`'s stats plus `down_at_end` (players `down()` after the last step).
  - CLI subcommands `getup` and `left_alone`.
  - The config: the run config with `fall_init_prob: 0.1`, `recovery_episode_prob: 0.2`, `recovery_steps: 250`, `demo_clips: get_up`, `demo_share: 0.3`, `max_frames: 1000000000`, name `humanoid_soccer_getup_amp`.

- [ ] **Step 1: failing test**

```python
def test_measure_getup_reports_who_stands_from_8_to_10_seconds(monkeypatch):
    env = make_env(num_actors=8, fall_init_prob=1.0, recovery_steps=400, episode_seconds=12.0)
    heights = torch.full((4, 2), 0.2, dtype=env.sim.dtype)
    steps = [0]
    def head():                                      # players 0..2 stand from step 100 on, player 3 only until step 300
        up = torch.zeros(8, dtype=torch.bool); up[:3] = steps[0] >= 100; up[3] = 100 <= steps[0] < 300
        return torch.where(up.reshape(4, 2), torch.full_like(heights, 1.3), heights)
    monkeypatch.setattr(env.sim, 'head_height', head)
    policy = lambda obs, deterministic: (steps.__setitem__(0, steps[0] + 1), torch.zeros(8, 56))[1]
    result = tools.measure_getup(env, policy)
    assert result['standing'] == 3 / 8 and abs(result['median_seconds_to_stand'] - 3.0) < 0.1
```

- [ ] **Step 2:** run, expect failure (no `measure_getup`).
- [ ] **Step 3:** implement the three functions and the CLI; write the config; add the settings to the doc's table and a "Getting up" paragraph to "How it is built".
- [ ] **Step 4:** run all soccer and AMP test files: all green. Run `getup` and `left_alone` on the run checkpoint `~/humanoid_soccer_runs/run3c/nn/last_run3c_frame_2000158720_rew__217.01964_.pth` with the get-up config: the baseline (expected: standing near 0, `down_at_end` about 24 of 2,048).

### Task 5: Train and measure

- [ ] Run `getup1`: the get-up config continued from the run checkpoint (`--checkpoint`), `train_dir ~/humanoid_soccer_runs`. Watch the report line: upright share, get-ups a player-minute, ground speed.
- [ ] At 250M steps and at the end, measure the four goals of the spec: `getup` (Goal 1), `left_alone` (Goal 2), `evaluate` with the run config (Goal 3), and a video that starts from a fallen state (Goal 4; `video` with `fall_init_prob=1.0`, `recovery_steps=400`).
- [ ] Tuning, in this order, one change a run, compared at 250M steps: `demo_share`; a larger action std (`sigma_init` and `freeze_sigma`); `recovery_steps`; approach B (from scratch). Each change is a ledger ruling with what it costs if wrong.
- [ ] Write the results into `docs/DMC_SOCCER_HUMANOID.md` (a "Getting up" section under Results: the four measures for the run checkpoint and the best get-up checkpoint, what was tried, checkpoint paths) and update the spec's status line.
- [ ] Pass mark: Goals 1 to 4 of the spec. If not met within the budget: stop, report the best run with numbers and video.
