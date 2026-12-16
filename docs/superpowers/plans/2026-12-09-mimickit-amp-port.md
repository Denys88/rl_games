# MimicKit AMP Port Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** rl_games gets an `amp_continuous` agent that is MimicKit's AMP, shown to train MimicKit's own steering humanoid as well as MimicKit's own agent does on this machine.

**Architecture:** The policy side stays rl_games' PPO (`A2CAgent`), so networks, schedules, checkpoints and the soccer league keep working. The discriminator side is MimicKit's `amp_agent.py`, moved over piece by piece: a discriminator module owned by the agent (not part of the policy network), its own optimizer and update loop after the PPO update, gradient penalty on demo and agent samples, a replay buffer of past agent samples, its own observation normalizer, the style reward blended into the task reward before GAE. The environment supplies discriminator observations; MimicKit's environments are wrapped as an rl_games vec env so both agents can be run on the same task.

**Tech Stack:** PyTorch, rl_games (this worktree), MimicKit at `/mnt/d/ubuntu/git/mimickit_ref/MimicKit` (commit a2c4152, data extracted into `data/`), Newton 1.6.1 + MuJoCo Warp 3.12 in `~/venvs/mimickit`.

**Spec:** `docs/superpowers/specs/2026-12-09-humanoid-soccer-amp-design.md` (section "The agent"; Denys's decision of 2026-12-09: "okay port mimicKit first"). Reference code: `mimickit/learning/amp_agent.py`, `amp_model.py`, `ppo_agent.py`, `mimickit/envs/amp_env.py`.

## Global Constraints

- Work in the `soccer-warp` worktree (`/mnt/d/ubuntu/git/rl_games/.claude/worktrees/soccer-warp`). Nothing is committed or pushed unless Denys asks; every "checkpoint" step below is "tests green", not a commit.
- New code is self-contained (new files plus registration lines), so it can later be lifted onto a branch of its own.
- Unit tests run in the main venv on CPU: `cd <worktree> && /mnt/d/ubuntu/git/rl_games/venv/bin/python -m pytest <file> -q`.
- Anything that imports MimicKit's simulator runs in `~/venvs/mimickit` with `LD_LIBRARY_PATH=/usr/lib/wsl/lib`. The main venv's Newton (1.0.0) and Warp (1.16) are not upgraded.
- MimicKit is an optional outside dependency, found through `MIMICKIT_ROOT` or the env config; no MimicKit code is copied into rl_games files verbatim beyond the formulas being ported.
- Single GPU, fp32 discriminator. `multi_gpu: True` with this agent raises `NotImplementedError`.
- Names follow MimicKit: `disc_obs`, `fetch_disc_obs_demo`, `disc_*` settings.

## Review Focus

1. A run resumed from a checkpoint: the discriminator, its optimizer and its normalizer come back, so the style reward of a given observation is the same before and after (test in Task 2).
2. An environment that does not send `disc_obs`, or sends the wrong width: an error at the first step that names the key and the expected shape (Task 2).
3. A rollout larger than the replay buffer (8,192 envs x 32 steps > 200,000): MimicKit asserts; here a random subset of buffer size is kept (Task 1).
4. Non-finite discriminator observations from a blown-up simulation: an error that says so, before they reach the normalizer (Task 2).
5. A recurrent policy: the rollout path `play_steps_rnn` stores discriminator observations and blends rewards the same way (Task 2).

---

### Task 1: Discriminator pieces

**Files:**
- Create: `rl_games/algos_torch/amp.py`
- Test: `tests/test_amp.py`

**Interfaces:**
- Produces:
  - `class Discriminator(nn.Module)`: `__init__(self, obs_dim: int, units: Sequence[int] = (1024, 512))`; `forward(norm_disc_obs: Tensor[B, D]) -> Tensor[B, 1]` (logits); `logit_weights() -> Tensor` (flattened weight of the last layer). Hidden layers `Linear + ReLU` with zero biases; last layer weight uniform in [-1, 1], zero bias (MimicKit `amp_model.py`).
  - `disc_reward(logits: Tensor, scale: float) -> Tensor`: `-log(max(1 - sigmoid(logits), 1e-4)) * scale`, shape kept.
  - `disc_loss(disc, norm_agent_obs: Tensor[Na, D], norm_demo_obs: Tensor[Nd, D], grad_penalty: float, logit_reg: float) -> tuple[Tensor, dict[str, Tensor]]`: MimicKit `_compute_disc_loss` after normalisation: `0.5 * (BCE(agent, 0) + BCE(demo, 1)) + grad_penalty * 0.5 * (mean |dD/d demo|^2 + mean |dD/d agent|^2) + logit_reg * sum(logit_weights^2)`. Info keys (detached): `disc_grad_penalty`, `disc_agent_acc`, `disc_demo_acc`, `disc_agent_logit`, `disc_demo_logit`, `disc_logit_loss`.
  - `class DiscReplayBuffer`: `__init__(self, capacity: int, obs_dim: int, device)`; `push(disc_obs: Tensor[n, D])` (ring; when `n > capacity` a random subset of `capacity` rows is kept); `sample(n: int) -> Tensor[n, D]` (uniform, with replacement, from the filled part); `__len__`; `is_full() -> bool`.

- [ ] **Step 1: Write the failing tests** in `tests/test_amp.py`:
  - `test_disc_reward_values`: `disc_reward(tensor([0.0]), 2.0) == 2 * ln 2`; `disc_reward(tensor([50.0]), 2.0) == 2 * -ln(1e-4)` (the clip); `disc_reward(tensor([-50.0]), 2.0)` is `0` to 1e-6.
  - `test_discriminator_init`: every bias is zero; last-layer weights lie in [-1, 1]; output shape `[B, 1]`; hidden sizes equal `units`.
  - `test_disc_loss_linear_case`: `Discriminator(3, units=())` (a single linear layer `w`); with hand-set `w`, `grad_penalty=5`, `logit_reg=0.01` the loss equals `0.5*(BCE terms) + 5*|w|^2 + 0.01*|w|^2` computed by hand, and `info['disc_grad_penalty'] == |w|^2`.
  - `test_disc_loss_accuracy_and_logits`: agent logits all negative and demo logits all positive give both accuracies 1.0.
  - `test_disc_loss_matches_mimickit`: skipped unless `MIMICKIT_ROOT` is set. Puts `$MIMICKIT_ROOT/mimickit` on `sys.path`, imports `learning.amp_agent`, and calls `AMPAgent._compute_disc_loss` unbound on a `types.SimpleNamespace` stub (identity `_disc_obs_norm.normalize`, a `_disc_buffer.sample` that returns fixed replay rows, `_model.eval_disc` and `_model.get_disc_logit_weights` backed by the same `Discriminator`, MimicKit's own `_disc_loss_neg/_disc_loss_pos/_compute_disc_acc` bound to the stub, `_disc_logit_reg=0.01`, `_disc_grad_penalty=5`). The rl_games `disc_loss` on `cat(agent, replay)` and the same demo batch matches `disc_loss`, `disc_grad_penalty`, both accuracies and both mean logits to 1e-5.
  - `test_replay_buffer_ring`: capacity 10; push 6 rows then 6 more: length 10, `is_full()`, the stored set is rows 2..11; `sample(1000)` returns only stored rows.
  - `test_replay_buffer_push_larger_than_capacity`: capacity 10, push 25 distinct rows: length 10, all stored rows come from the 25, no duplicates.
- [ ] **Step 2: Run** `pytest tests/test_amp.py -q`. Expected: import error for `rl_games.algos_torch.amp`.
- [ ] **Step 3: Implement `rl_games/algos_torch/amp.py`** with the interfaces above. The gradient penalty differentiates the logits with respect to the normalised inputs (`requires_grad_(True)` on both inputs, `create_graph=True`), as in `amp_agent.py:188-200`.
- [ ] **Step 4: Run** `pytest tests/test_amp.py -q` and again with `MIMICKIT_ROOT=/mnt/d/ubuntu/git/mimickit_ref/MimicKit`. Expected: all pass, the parity test not skipped in the second run.

### Task 2: The AMP agent

**Files:**
- Create: `rl_games/algos_torch/amp_continuous.py`
- Modify: `rl_games/torch_runner.py` (two registration lines next to `a2c_continuous`, lines 122 and 128)
- Test: `tests/test_amp_agent.py`

**Interfaces:**
- Consumes: Task 1's `Discriminator`, `disc_reward`, `disc_loss`, `DiscReplayBuffer`; `rl_games.algos_torch.running_mean_std.RunningMeanStd`; `a2c_continuous.A2CAgent`.
- Produces:
  - `class AMPAgent(a2c_continuous.A2CAgent)`, registered as algo `amp_continuous`; the player for `amp_continuous` is `players.PpoPlayerContinuous` (the policy network is unchanged).
  - **Environment protocol** (what Task 3 and the soccer humanoid implement):
    - `env_info['disc_obs_space']`: `gym.spaces.Box` of shape `(D,)`.
    - every `step` returns `infos['disc_obs']`: float tensor `[num_actors * num_agents, D]`, rows in the order of the observation rows: the window that ends at the state this step produced, taken before any reset.
    - `vec_env.fetch_disc_obs_demo(n: int) -> Tensor[n, D]`: reference windows.
  - **Settings**, a dict `config['amp']` (defaults are MimicKit's `amp_task_humanoid_agent.yaml`): `disc_units: [1024, 512]`, `disc_optimizer: sgd` (`sgd` = SGD momentum 0.9, `adam` = AdamW), `disc_learning_rate: 2.5e-4`, `disc_weight_decay: 1.0e-4`, `disc_epochs: 2`, `disc_minibatch_size` (default: `minibatch_size`), `disc_buffer_size: 200000`, `disc_replay_samples: 1000`, `disc_logit_reg: 0.01`, `disc_grad_penalty: 5.0`, `disc_reward_scale: 2.0`, `task_reward_weight: 0.5`, `disc_reward_weight: 0.5`. An unknown key in `config['amp']` raises `ValueError` naming it.
  - Checkpoint key `'amp'`: `{'disc': state_dict, 'disc_optimizer': state_dict, 'disc_obs_norm': state_dict}` added by `get_full_state_weights`, read by `set_full_state_weights`. `get_weights()` is unchanged (policy only), so league snapshots and players do not carry the discriminator. A checkpoint without `'amp'` restores the policy and prints one warning that the discriminator starts fresh.
  - TensorBoard scalars written at the frame count: `losses/disc_loss`, `amp/disc_reward_mean`, `amp/disc_reward_std`, `amp/disc_agent_acc`, `amp/disc_demo_acc`, `amp/disc_agent_logit`, `amp/disc_demo_logit`, `amp/disc_grad_penalty`, `amp/disc_logit_loss`. The last epoch's values are also kept in `agent.amp_stats: dict[str, float]`.

**Behaviour, in the order of one epoch** (MimicKit `_build_train_data` and `_update_model`, mapped onto `train_epoch`):
1. Rollout. `env_step` is overridden to copy `infos['disc_obs']` into `mb_disc_obs[T, N, D]` and `infos['time_outs']` into `mb_time_outs[T, N]` at the current step; a missing key, a wrong shape or non-finite values raise `ValueError` (Review Focus 2 and 4). Both rollout paths (`play_steps`, `play_steps_rnn`) are used unmodified; the step counter is reset by thin overrides of the two.
2. Reward blend, in an override of `discount_values` (called by both rollout paths just before GAE): `style = disc_reward(disc(norm(mb_disc_obs)), disc_reward_scale)` with the normalizer in eval mode and no grad; `boot = gamma * mb_values * mb_time_outs` when `value_bootstrap` is on (the term `play_steps` already added to the stored rewards), else 0; `mb_rewards <- task_reward_weight * (mb_rewards - boot) + disc_reward_weight * style + boot`; then the parent's GAE. Episode reward statistics (`game_rewards`) stay the task reward.
3. PPO update: the parent's, untouched.
4. `demo = vec_env.fetch_disc_obs_demo(T * N)`.
5. Replay: push all `T*N` agent rows while the buffer is not full, a random `disc_replay_samples` of them once it is.
6. Discriminator update: `ceil(T*N / disc_minibatch_size) * disc_epochs` steps. Each step draws `disc_minibatch_size` random row indices, takes the agent rows and the demo rows at those indices, adds `disc_minibatch_size` replay rows to the agent side, normalises (eval mode), computes `disc_loss`, steps the discriminator optimizer.
7. Normalizer update: one pass of `cat(agent rows, demo rows)` through `RunningMeanStd` in train mode, then back to eval (MimicKit updates once per iteration, after the model update; the first rollout is therefore scored with the identity normalizer, as there).

Differences from MimicKit that are kept on purpose and written into `docs/AMP.md` in Task 4: the policy update is rl_games' (one Adam optimizer, joint actor-critic loss, GAE) instead of separate SGD actor and critic updates with recomputed TD(lambda); the normalizer clips at 5 sigma (MimicKit 10) and does not freeze after 100M samples; replay sampling is with replacement.

- [ ] **Step 1: Write the failing tests** in `tests/test_amp_agent.py`. Fixtures: `FakeAMPVecEnv(SameStepFakeVecEnv)` from `tests/test_sac_correctness.py` adding `disc_obs_space` (D = 4) to `get_env_info`, `infos['disc_obs'][e] = [e, t_after_step, episode_before_reset, 1.0]`, and `fetch_disc_obs_demo(n)` returning rows drawn from `N(+2, 0.1)`; a `make_amp_agent(**overrides)` helper modelled on `tests/test_ppo_masking.make_ppo_agent` with `algo.name = 'amp_continuous'` and a small `amp` dict (`disc_units: [16]`, `disc_minibatch_size` = rollout size, `disc_buffer_size: 64`).
  - `test_rollout_stores_disc_obs_per_step`: after one `play_steps`, `agent.mb_disc_obs[t, e]` equals what the fake sent at step `t` for env `e`, including the step where the episode ended (the pre-reset `t == EP_LEN` row).
  - `test_rnn_rollout_stores_disc_obs` (`rnn=True`): the same through `play_steps_rnn`.
  - `test_reward_blend_matches_manual_gae`: `value_bootstrap=True`, `task_reward_weight=0.5`, `disc_reward_weight=0.5`, discriminator replaced by a stub with known logits. `batch['returns']` equals `compute_gae` run by hand on `0.5*task + 0.5*style + gamma*V*time_out`.
  - `test_episode_stats_are_task_reward_only`: `agent.game_rewards` mean equals the fake's episode return (EP_LEN x 1.0) whatever the weights.
  - `test_train_epoch_updates_disc_only_through_its_optimizer`: after one `train_epoch`, discriminator parameters changed; no discriminator parameter is in `agent.optimizer`'s param groups; the number of discriminator optimizer steps is `ceil(T*N / mb) * disc_epochs` (counted by wrapping `step`).
  - `test_replay_fill_then_subsample`: `disc_buffer_size` = 1.5 rollouts, `disc_replay_samples: 5`: lengths after epochs 1, 2, 3 are `T*N`, `1.5*T*N` (full), still full, and the third push added exactly 5 rows (spy on `push`).
  - `test_checkpoint_roundtrip_keeps_style_reward`: train 2 epochs, `save`, build a fresh agent, `restore`: `disc_reward` of a fixed observation batch is identical, and the discriminator optimizer's momentum buffers are equal.
  - `test_restore_checkpoint_without_amp_key`: a checkpoint saved by a plain `a2c_continuous` agent with the same network restores into the AMP agent; a warning is printed.
  - `test_missing_or_misshapen_disc_obs_raises`: env without `disc_obs_space` -> `ValueError` at construction mentioning `disc_obs_space`; env whose infos lack `disc_obs` -> `ValueError` mentioning `disc_obs`; width 5 instead of 4 -> `ValueError` mentioning both shapes; env without `fetch_disc_obs_demo` -> `ValueError` at construction.
  - `test_non_finite_disc_obs_raises`: a NaN in one row -> `ValueError` mentioning "non-finite".
  - `test_unknown_amp_setting_raises`, `test_multi_gpu_not_supported`.
  - `test_discriminator_separates_and_policy_follows_style` (the end-to-end check, CPU, under a minute): an env whose `disc_obs` is the action just taken (1-D), demos are `N(0.5, 0.05)`, `task_reward_weight=0`, `disc_reward_weight=1`. After training, `amp_stats['disc_reward_mean']` has risen above its first-epoch value and the policy's mean action over the batch is within 0.15 of 0.5 (it starts near 0).
- [ ] **Step 2: Run** `pytest tests/test_amp_agent.py -q`. Expected: fails on the unknown algo `amp_continuous`.
- [ ] **Step 3: Implement `AMPAgent`** in `rl_games/algos_torch/amp_continuous.py` and register it in `torch_runner.py`. Overrides: `__init__`, `init_tensors`, `env_step`, `play_steps`, `play_steps_rnn`, `discount_values`, `train_epoch`, `write_stats`, `get_full_state_weights`, `set_full_state_weights`. No change to `a2c_common.py`.
- [ ] **Step 4: Run** `pytest tests/test_amp.py tests/test_amp_agent.py -q`, then the neighbouring suites that share the fixtures: `pytest tests/test_ppo_masking.py tests/test_kl_reference.py tests/test_dmc_soccer_warp.py -q`. Expected: all pass.

### Task 3: MimicKit environments as an rl_games vec env

**Files:**
- Create: `rl_games/envs/mimickit_env.py`
- Modify: `rl_games/common/vecenv.py` (register `MIMICKIT`, next to `DMC_SOCCER_WARP`), `rl_games/common/env_configurations.py` (`'mimickit': {'vecenv_type': 'MIMICKIT'}`)
- Create: `rl_games/configs/mimickit/amp_steering_humanoid.yaml`
- Test: `tests/test_mimickit_env.py`

**Interfaces:**
- Consumes: Task 2's environment protocol; MimicKit's `envs.env_builder.build_env(env_file, engine_file, num_envs, device, visualize, record_video)`, `env.reset(env_ids)`, `env.step(action) -> (obs, reward, done_flags, info)`, `envs.base_env.DoneFlags` (`NULL, FAIL, SUCC, TIME`), `env.get_obs_space()`, `env.get_action_space()`, `env.get_disc_obs_space()`, `env.fetch_disc_obs_demo(n)`.
- Produces: `class MimicKitVecEnv(IVecEnv)`, `__init__(self, config_name, num_actors, **kwargs)` with kwargs `mimickit_root` (default `$MIMICKIT_ROOT`), `env_config` and `engine_config` (paths relative to the root), `device` (default `cuda:0`), `visualize` (default False), `record_video` (default False).
  - MimicKit imports its packages by bare name and opens `data/...` relative to the working directory: the wrapper puts `<root>/mimickit` on `sys.path` and builds the env inside a temporary `chdir` to the root, restoring the working directory afterwards.
  - Action space reported to rl_games: `Box(-1, 1, (A,))`. The wrapper applies MimicKit's action normalizer itself (`a = norm_a * 0.5*(high-low) + 0.5*(high+low)`), without clamping; the config sets `clip_actions: False`.
  - `step`: steps MimicKit, clones `info['disc_obs']` (MimicKit reuses that buffer in place), turns flags into `dones = flags != NULL` and `infos['time_outs'] = flags == TIME`, resets the done rows with `env.reset(done_ids)`, returns the post-reset observations (a clone), rewards, dones and `{'time_outs', 'disc_obs'}`.
  - `get_env_info`: `observation_space`, `action_space`, `disc_obs_space`, `agents: 1`, `value_size: 1`. `fetch_disc_obs_demo(n)` passes through. Without a discriminator-observation env (for example a DeepMimic env) the `disc_*` parts are simply absent.
- `amp_steering_humanoid.yaml`: `algo.name: amp_continuous`; `network`: `actor_critic`, `separate: True`, `mlp.units: [1024, 512]`, `activation: relu`, `fixed_sigma: True`, `sigma_init` constant `-2.996` (std 0.05); `config`: `env_name: mimickit`, `env_config: {env_config: data/envs/amp_steering_humanoid_env.yaml, engine_config: data/engines/newton_engine.yaml}`, `num_actors: 4096`, `horizon_length: 32`, `minibatch_size: 16384`, `mini_epochs: 5`, `learning_rate: 5e-5`, `lr_schedule: constant`, `gamma: 0.99`, `tau: 0.95`, `e_clip: 0.2`, `normalize_input/value/advantage: True`, `value_bootstrap: True`, `clip_actions: False`, `bounds_loss_coef: 10`, `entropy_coef: 0`, `critic_coef: 5`, `clip_value: False`, `truncate_grads: False`, `max_frames: 210000000`, and the `amp` block at MimicKit's values with `disc_minibatch_size: 8192`.

- [ ] **Step 1: Install rl_games into the MimicKit environment**: `uv pip install --python ~/venvs/mimickit/bin/python -e <worktree>`; check that `newton.__version__` is still `1.6.1` and `warp` still `1.20.0` afterwards (if rl_games' requirements move them, install with `--no-deps` and add only the missing packages).
- [ ] **Step 2: Write the failing tests** in `tests/test_mimickit_env.py`, the whole module skipped unless `MIMICKIT_ROOT` is set and `newton` imports. With 16 envs on `cuda:0` and the steering config:
  - `test_spaces_and_shapes`: `disc_obs_space.shape == (D,)` equals `fetch_disc_obs_demo(7).shape[1:]`; action space is `Box(-1, 1)`; `reset()` returns `[16, obs_dim]`.
  - `test_step_contract`: 40 steps of zero-mean random actions: `infos['disc_obs']` is `[16, D]`, finite, and a different tensor object from the previous step's with unchanged contents after the next step (it is a clone); `dones` is 0/1; `time_outs` is a subset of `dones`.
  - `test_done_rows_are_reset`: run until some env is done (random actions fall within a few steps): the working directory is unchanged, and the returned observation of a done row differs from the terminal one MimicKit computed (the row was reset).
  - `test_demo_windows_are_on_the_agent_manifold`: right after `reset()`, stepping once and comparing: the mean and std of `disc_obs` over 16 envs are within the range of 4,096 demo windows per feature (reference-state initialisation fills the history with reference frames), checked as "no feature of the agent rows lies outside the demo min/max by more than 20% of the demo range".
- [ ] **Step 3: Run** them in `~/venvs/mimickit`. Expected: import error for `rl_games.envs.mimickit_env`.
- [ ] **Step 4: Implement the wrapper, the two registrations and the config.**
- [ ] **Step 5: Run** `MIMICKIT_ROOT=... LD_LIBRARY_PATH=/usr/lib/wsl/lib ~/venvs/mimickit/bin/python -m pytest tests/test_mimickit_env.py tests/test_amp.py tests/test_amp_agent.py -q`. Expected: all pass, none skipped.
- [ ] **Step 6: Smoke run**, 3M frames: `~/venvs/mimickit/bin/python runner.py --train --file rl_games/configs/mimickit/amp_steering_humanoid.yaml` with `max_frames` overridden. Expected: finite losses, `amp/disc_agent_acc` and `amp/disc_demo_acc` both reported, frames per second within 30% of MimicKit's own (about 120,000 on this machine); note the number.

### Task 4: The comparison, and the write-up

**Files:**
- Create: `docs/AMP.md`
- Outputs (not in the repo): `~/amp_port_runs/mimickit_ref/` and `~/amp_port_runs/rlg_*/` (logs, checkpoints, videos)

**Pass mark, measured at 210M samples on MimicKit's `amp_steering_humanoid` task, Newton, 4,096 envs, this machine:**
- mean training-episode length at least 285 of 300 steps (MimicKit's published log: 298);
- mean training return at least 90% of the `Train_Return` of MimicKit's own agent run here to the same sample count (published, on Isaac Gym: test return 168);
- `amp/disc_reward_mean` within 15% of MimicKit's `Disc_Reward_Mean` at that point;
- a video in which the humanoid runs and turns like the reference clips, next to one of MimicKit's own agent.

**Budget:** one MimicKit reference run and up to five rl_games runs (about 30 to 40 minutes each). If the mark is not met within that, stop and report the numbers, the curves and the videos of the best run, with what was tried.

**Tuning order if the first run falls short** (one change per run, each a config value unless noted): policy learning rate (5e-5 -> 1e-4 -> 2e-5); `mini_epochs` and `minibatch_size`; `disc_optimizer: adam`; `normalize_value: False`; the last resort is code: MimicKit's policy update (separate SGD actor and critic steps) as an option of the agent, which goes back to Denys first as a change of scope.

- [ ] **Step 1: Reference run.** `cd /mnt/d/ubuntu/git/mimickit_ref/MimicKit && ~/venvs/mimickit/bin/python mimickit/run.py --arg_file args/amp_steering_humanoid_args.txt --engine_config data/engines/newton_engine.yaml --visualize false --num_envs 4096 --max_samples 210000000 --logger txt --out_dir ~/amp_port_runs/mimickit_ref`. Record `Train_Return`, `Train_Episode_Length`, `Test_Return`, `Disc_Reward_Mean`, samples per second at the last row.
- [ ] **Step 2: rl_games run** with the Task 3 config, `train_dir: ~/amp_port_runs`, to 210M frames. Read the same four numbers from TensorBoard (`rewards/step`, `episode_lengths/step`, `amp/disc_reward_mean`, fps).
- [ ] **Step 3: Compare against the pass mark.** If short, follow the tuning order within the budget.
- [ ] **Step 4: Videos** of both policies on the same task, 20 s each, written next to the runs. First choice is MimicKit's own Newton recorder (`record_video`); if it does not work headless under WSL, replay the recorded joint states through MuJoCo's offscreen renderer (`MUJOCO_GL=egl`) with MimicKit's `data/assets/humanoid/humanoid.xml`.
- [ ] **Step 5: Write `docs/AMP.md`**: what the agent is, the environment protocol, the settings with defaults, the kept differences from MimicKit, how to run the MimicKit comparison, and the measured table (both agents, the four numbers, samples per second) with the paths of the videos.
- [ ] **Step 6: Run the full touched test set** in both environments and report to Denys with the table and the videos.
