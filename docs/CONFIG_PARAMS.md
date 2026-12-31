# YAML Config Parameters

## Top-level Parameters (under `params:`)

### `torch_threads`

Controls the number of CPU threads used for **intra-op parallelism** in PyTorch (OpenMP/MKL threads for CPU-side tensor operations).

```yaml
params:
  torch_threads: 4  # Explicit thread count
  # torch_threads: 0  # Disable — use PyTorch default (os.cpu_count())
  # omit torch_threads for auto-detection (recommended)
```

**Default behavior (auto):** If not specified, computes `min(4, cpu_cores // world_size)`. This avoids CPU oversubscription in multi-GPU (DDP) setups while keeping enough threads for CPU-side work.

| Scenario | `torch_threads` | Effective Threads per Process |
|----------|----------------|-------------------------------|
| 1 GPU, 16 cores | auto | 4 |
| 2 GPUs (DDP), 16 cores | auto | 4 (min(4, 16/2=8)) |
| 8 GPUs (DDP), 16 cores | auto | 2 (min(4, 16/8=2)) |
| 1 GPU, 2 cores | auto | 2 (min(4, 2/1=2)) |
| Any setup | `0` | PyTorch default (all cores) |
| Any setup | `8` | 8 |

**When to adjust:**
- **GPU environments (Isaac Gym, Isaac Lab):** Default auto is fine. Most work happens on GPU; CPU threads handle data prep and tensor ops.
- **Ray-based environments:** Default auto is fine for the trainer process. Ray workers are separate processes with their own thread pools.
- **CPU-heavy training:** Set higher (e.g., `torch_threads: 8`) if your training loop has significant CPU tensor operations.
- **Disable:** Set `torch_threads: 0` to let PyTorch use all available cores (not recommended for multi-GPU).

**DDP note:** Each DDP process (launched via `torchrun`) runs `load_config` independently and gets its own thread pool. With auto-detection, each process accounts for `world_size` to avoid oversubscription.

**Ray note:** `torch.set_num_threads()` only affects the trainer process. Ray workers (`RayWorker`) are separate processes that use their own default thread count. This setting does NOT propagate to Ray workers.

## Precision (under `config:`)

### `mixed_precision`

Selects autocast for the policy and critic forward passes, in rollouts and in updates. Default: `False`. Applies to: PPO, the central value network, SAC.

| Value | Matmuls | Loss scaling |
|---|---|---|
| `False` | TF32: fp32 weights, 10-bit mantissa inputs | none |
| `fp16` | float16 autocast | `GradScaler` |
| `bf16` | bfloat16 autocast | none |

`True` selects `fp16`. fp16 overflows above 65,504: with large returns, keep `normalize_value: true`. The central value network follows this key unless `central_value_config` sets its own. Half precision needs a CUDA device.

Keep the default for continuous control. bf16 keeps 8 significant bits, so it rounds the policy mean by up to 0.4 %. Once sigma drops below about 0.1, that rounding adds noise to the PPO ratio; at a sigma of 0.05 it adds a KL of 0.01 to 0.03 per update at any learning rate. With `lr_schedule: adaptive`, the rate then falls to `min_lr`. fp16 rounds 8 times finer and does neither.

| Rounding noise before any update, rollouts in TF32 | sigma 0.19 | sigma 0.067 | sigma 0.024 |
|---|---|---|---|
| Samples outside the PPO clip range, bf16 | 0.1 % | 7.8 % | 57 % |
| Samples outside the PPO clip range, fp16 | 0.0 % | 0.0 % | 0.0 % |

| MicroDuck task, 4096 envs | bf16 updates, TF32 rollouts | TF32 |
|---|---|---|
| Velocity, final return (2 seeds) | 136.1, 138.3 | 149.7, 148.1 |
| Ball walk, final return (seed 42) | 13.8 | 25.0 |
| Training throughput, frames/s | 130.1k | 133.4k |

Both tables were measured before 2.0.0, when only the updates ran in bf16. In 2.0.0 `bf16` covers the rollouts too,
which removes the difference in the first table. The rounding still adds the KL described above. No whole training
has been repeated with this setting.

Use `fp16` when the network update dominates the iteration time, for example with image encoders. With small MLPs the simulator dominates and TF32 is as fast.

### `torch_compile`

Wraps the model forwards in `torch.compile`. Default: `False`. Accepts `True`, a mode name
(`default`, `reduce-overhead`, `max-autotune`) or a dict with `mode` and `critic_mode`.

In August 2026, before the normalizers were compiled with the model, PPO on MJLab's Go1 gained nothing from it
at the default network size (−0.9 to +0.1 % of total throughput) and 2–3 % at `[4096, 2048, 1024]`. SAC gained
more: 17 and 28 % in two comparisons. It adds startup time.
`docs/TORCH_COMPILE.md` has the measurements and the modes.

## Adaptive LR (under `config:`)

### `schedule_type`

Stepping granularity for the KL-adaptive learning-rate scheduler
(`lr_schedule: adaptive`):

```yaml
config:
  lr_schedule: adaptive
  schedule_type: per_minibatch   # default; 'legacy' is a permanent alias
  kl_threshold: 0.008
  # set both bounds per task; keep the dot: YAML 1.1 reads a bare 1e-5 as a string
  min_lr: 1.0e-5
  max_lr: 1.0e-3
```

Default `max_lr` changed 1e-2 → 1e-3 in 2.0.0: adaptive configs without an
explicit `max_lr` now cap the KL-driven raise at 1e-3; set `max_lr: 1.0e-2`
to restore the old ceiling.

| Value | LR updates | KL input | When |
|-------|------------|----------|------|
| `per_minibatch` (alias `legacy`, **default**) | after every minibatch | that minibatch's KL | Responds within an optimization pass; noisy estimates can cause frequent rate changes. |
| `standard` | once per mini-epoch | epoch-mean KL | Smoother; consider when minibatches are small (noisy KL estimates make per-minibatch stepping oscillate between the band edges). |

The cadence trades responsiveness against noise. Neither setting is
universally better; compare them with the same minibatch geometry and KL
measurement. `lr_multiplier` (default `1.5`) controls each rate adjustment:
divide by it above `2 * kl_threshold`, multiply by it below
`0.5 * kl_threshold`, and otherwise leave the rate unchanged, subject to
`min_lr` / `max_lr`. A smaller multiplier such as `1.1` changes the rate more
gradually; it is a tuning choice, not a validated improvement for every task.

**Scope:** `schedule_type` applies to continuous PPO only. Discrete PPO always
steps its adaptive scheduler once per mini-epoch on the mean KL (i.e.
`standard`-like) and ignores this key; `per_minibatch` stepping for discrete is
a possible future addition.

Multi-GPU note: `per_minibatch` performs a KL all-reduce and an LR broadcast
per split per mini-epoch; `standard` does one per mini-epoch. On a single
node the difference is small; at multi-node latencies the extra collectives
compound — prefer `standard` there unless per-task evidence says otherwise.

### `kl_reference`

Continuous PPO can choose which Gaussian the reference KL compares against.
The KL direction remains `KL(current || reference)`. This is the scheduler
signal when `kl_schedule_source: reference` (the default).

| Value | Reference distribution |
|-------|------------------------|
| `previous_mini_epoch` (default) | The distribution last evaluated on each row; initially the rollout policy, then refreshed on each optimization pass. Preserves historical behavior. |
| `rollout` | The fixed policy that collected the batch, throughout all mini-epochs. Measures cumulative drift using the same reference as PPO's likelihood ratio. |

`rollout` can reduce the adaptive learning rate sooner; treat it as an
explicit training ablation rather than assuming the same learning curve.
This is a measurement/controller option, not a hard KL limit or early stop.
The scheduler cannot lower the rate below the configured `min_lr`.

### `kl_schedule_source`

Selects the continuous PPO KL measurement passed to the learning-rate
scheduler. `schedule_type` still determines when the scheduler changes the
rate; this option does not change PPO's fixed rollout log-probability
reference or its loss.

| Value | Scheduler measurement |
|-------|-----------------------|
| `reference` (default) | Mean `KL(current \|\| reference)` from the pre-optimizer forward pass, using `kl_reference`. Preserves existing behavior. |
| `optimizer_step` | Mean `KL(post_step \|\| pre_step)` on the same valid minibatch rows, with the same observation-normalization statistics for both distributions. Measures the change caused by that optimizer step. |

`optimizer_step` requires an extra forward pass without gradients on every
rank. It supports feedforward continuous PPO; recurrent policies and
discrete PPO do not support it. It measures the combined effect of all
losses updating the actor, including a shared auxiliary value loss. It does
not include observation-statistics changes made before the pre-step forward,
and does not constrain cumulative drift over a mini-epoch or rollout. The
measurement arrives after the step and adjusts subsequent updates; there is
no rollback or hard KL limit.

Using it: the step KL is a different scale from the reference KL, so
`kl_threshold` must be re-calibrated, not carried over. Read
`info/scheduler_kl` from a fixed-rate run of the same task and set the target
so that the dead band (`0.5 .. 2` times the target) contains the healthy
run's values in every phase; on the WujiHand recipe that is 0.002 (0.002
before takeoff, 0.003 after). Pair it with `schedule_type: standard`: the
per-minibatch step KL has a heavy upper tail, and per-minibatch stepping
brakes on every tail event while nothing ever triggers an increase, so the
rate ratchets down to `min_lr` (WujiHand, one run each on seed 42: 19.3 reaches
against 20.1 with `standard`, whose two other seeds gave 19.1 and 19.5).

The actor's distribution parameters must be deterministic for a matched
input to isolate optimizer movement. Custom stochastic forwards (for example,
dropout) need matched randomness; this path does not replay RNG state. An
extra forward can also consume RNG in models that sample entropy estimates.
The Wuji Gaussian actor has neither behavior.

Calibrate `kl_threshold` for this measurement from a known working fixed-rate
run or saved-batch replay. A threshold tuned for rollout-relative or
previous-pass KL is not interchangeable with a single-step threshold.
The extra measurement also runs with a fixed learning rate when
`kl_schedule_source: optimizer_step`, so calibration does not require
turning on adaptation or `use_diagnostics`.
`schedule_type: standard` with `lr_multiplier: 1.1` is a candidate for slower
adaptation, to compare against the fixed-rate baseline after calibration.
Keep frames, minibatches, mini-epochs, seeds and instrumentation matched;
include the extra forward's cost in wall-clock comparisons. The shipped
WujiHand recipe uses this signal: `kl_schedule_source: optimizer_step`,
`schedule_type: standard`, `kl_threshold: 0.002`.

`info/kl` retains the reference-KL meaning selected by `kl_reference`.
`info/scheduler_kl` reports the epoch mean of the selected scheduler signal.
`info/lr_mean`, `info/lr_min` and `info/lr_max` summarize the rates actually
used for minibatch updates; `info/lr_at_min_fraction` and
`info/lr_at_max_fraction` show the fractions of updates at the adaptive
bounds. These distinguish applied rates from the final rate scheduled for
the next update.

### Hyperparameters when a checkpoint is restored

On a PPO restore (`--checkpoint`, a PBT restart) the config's
`learning_rate`, `entropy_coef` and `weight_decay` are used. A value that a
schedule has moved (`lr_schedule: adaptive` or `linear`, `schedule_entropy`)
continues from the checkpoint, and is scaled by config/stored when the
config value differs from the one the checkpoint was trained with.
`weight_decay` is written to every param group of the optimizer.

Changed in 2.0.0: in 1.6.5 a resume started the adaptive learning rate over
from the config's `learning_rate` and kept the checkpoint's `weight_decay`.
A checkpoint written by 1.6.5 holds no scheduled value, so its learning rate
still starts there.

When a restore leaves the learner a value other than the checkpoint's, rank
0 prints one line, for example `restore: the config changes the
checkpoint's learning_rate 0.0002 -> 0.0003`. The line names the learner's
values only: with `central_value_config`, an edited `learning_rate` or
`weight_decay` of the central value network is applied without a line.

One case keeps the checkpoint's value: a checkpoint that stores a scheduled
value but not the config it was trained with (written by a development
version between 1.6.5 and 2.0.0) keeps that value under `adaptive` and
`linear`, also when the config's `learning_rate` was edited. The full rule
is in [PBT.md](PBT.md#hyperparameters-on-restore).

### Central critic and `use_experimental_cv`

With `central_value_config`, continuous PPO obtains rollout values from the
privileged central critic. By default, `use_experimental_cv: true` also
trains a value head in the actor model. With a shared actor trunk, this
auxiliary loss changes the policy outside PPO's surrogate clipping.
`use_experimental_cv: false` disables that auxiliary loss while retaining
the central critic. It does not disable value training when no central
critic is configured.

A checkpoint trained without `central_value_config` can be restored into
a run that has one: the actor, its optimizer and the counters come from
the checkpoint, the central critic keeps its initialization, and a
warning says so. The untrained critic supplies the advantages from the
first update, so a trained policy can lose performance until the critic
has caught up.

### Policy diagnostics

`use_diagnostics: true` adds per-mini-epoch metrics under
`diagnostics/policy/<name>/<mini_epoch>`, in two groups.

In-batch, from the learner's forward pass before the optimizer step:
`sigma_min`, `sigma_mean`, `sigma_max`, `mu_abs_max`, `advantage_abs_max`,
`logratio_abs_max` (uses the fixed rollout log probability regardless of
`kl_reference`), `sigma_score_pos`, `sigma_score_neg`, `sigma_score_mean`
(the signed log-std score `A * (z^2 - 1)` averaged over samples with positive,
negative and any advantage; positive means the surrogate pushes the std up on
those samples) and `tail_frac` (fraction of samples with `max_i |z_i| > 3`,
`z = (a - mu) / sigma`).

Post-step, from one extra no-grad forward on the same minibatch after
`optimizer.step()`, on rank 0 only, through the raw module with the
observation normaliser's statistics frozen: `kl_step` (KL(pre-step ||
post-step)), `kl_post_ref` (mean KL(post-step || reference), the reference
being the Gaussian `kl_reference` selects) and `kl_post_ref_max` (its
per-sample max). Not available for recurrent policies.

All metrics cover valid learner minibatch rows and are local to the writer's
rank under DDP. Diagnostics add reductions, device synchronizations and, for
the post-step group, one forward per minibatch, so account for this when
measuring throughput. They are disabled by default.

## Symmetry (under `config:`)

### `symmetry_loss`

Adds a mirror-consistency loss on the policy mean: the mean on mirrored observations is pulled
toward the mirrored mean on the original observations, as in rsl-rl's mirror loss. Default: off.
Applies to: continuous PPO with a feed-forward policy and flat observations.

```yaml
config:
  symmetry_loss:
    coef: 0.5
    maps: mjlab_microduck.tasks.symmetry:mirror_maps
```

`maps` names a dict, or a function that returns one, with `obs_perm`, `obs_sign`, `act_perm` and
`act_sign`. The mirror of an observation is `obs[:, obs_perm] * obs_sign` on the raw layout, and
likewise for actions. Mirrored observations do not update the observation normalizer. The loss is
logged as `losses/symmetry_loss`. On several GPUs, set `multi_gpu_grad_sync: 'flat_allreduce'`.

## Sigma Parametrization (under `network: space: continuous:`)

### `max_sigma`

Optional smooth ceiling on the policy std, applied after any parametrization
(`x = (sigma - min_sigma) / (max_sigma - min_sigma)`, `sigma = min_sigma + (max_sigma - min_sigma) * x / (1 + x)`).
Default `0` (off). The squash compresses the whole range, not only the top: with `min_sigma 0.2` and
`max_sigma 1.0` a raw std of 0.3 becomes 0.29, 0.5 becomes 0.42 and 0.8 becomes 0.54. It is exact only at
the floor, saturates at `max_sigma`, and keeps a (polynomially decaying) gradient above it. Read, like
`min_sigma`, by the `actor_critic` and `resnet_actor_critic` builders; `max_sigma <= min_sigma` is
rejected when the network is built. It bounds the exploration noise only; the policy mean is not
bounded. Use it when a state-dependent sigma head can extrapolate on rare states: for actions in
`[-1, 1]` a cap of `1.0` is a natural choice (see the MJLab WujiHand notes). With
`sigma_parametrization: softplus`, `min_sigma 0.2`, `max_sigma 1.0` and `sigma_init -1.05` the initial std is
0.42 instead of 0.5.

### `sigma_parametrization`

How the sigma head's raw output `r` becomes the Gaussian policy's std.
Default `exp` (historical rl_games behavior, fully backward compatible).

| value | std | notes |
|---|---|---|
| `exp` | `exp(r)` | `r` is a log-std. Entropy bonus applies a **constant** upward force on `r` regardless of current sigma — on weak-reward tasks this can run away (sigma grows exponentially). |
| `softplus` | `softplus(r) + min_sigma` | smooth positive map with an additive floor. |
| `linear` (alias: `scalar`) | `floor + softplus(r - floor)`, `floor = max(min_sigma, 1e-3)` | std-space: the head output *is* the std away from the floor — asymptotically: the identity holds for `r >> floor`; the deviation is `ln 2 ≈ 0.693` at `r = floor` and grows below it (e.g. `r = 1.0`, floor `0.05` gives sigma ≈ 1.33, not 1.0). `scalar` is the reference-compat alias (rsl-rl-lineage `std_type="scalar"` = std-space naming). Entropy pressure decays as `1/sigma`, so the same coefficient self-attenuates as sigma grows. |

The floor is a softplus, not a hard clamp, on purpose: a clamp has zero
gradient below the floor, stranding dimensions that drift under it (no
restoring gradient; observed to produce NaNs). The smooth floor keeps
`d(sigma)/dr > 0` everywhere.

**`sigma_init.val` units depend on the parametrization.** Under `exp` it is
a log-std (`val: 0.0` → σ₀ = 1). Under `scalar` it is in std units but the
floor shifts it: σ₀ = `floor + softplus(val - floor)` — e.g. `val: 1.0`,
`min_sigma: 0.05` gives σ₀ ≈ 1.33, not 1.0. To hit a target σ₀ exactly:
`val = floor + softplus_inverse(σ₀ - floor)` (`val: 0.511` → σ₀ ≈ 1.0 at
floor 0.05).

**Entropy coefficients do not transplant across parametrizations** — the
same number is a constant log-space force under `exp` and a `1/sigma`-
decaying std-space force under `linear`. Retune when switching.
### `multi_gpu_sync_stats` (config section)

**Type:** bool | **Default:** `True` | **Applies:** multi-GPU (torchrun) PPO runs

Synchronize obs/value running-normalization statistics across ranks each
epoch. Without it every rank's normalizers drift on their local shard, so
ranks train subtly different models whose averaged gradients conflict.
On MJLab's Go1 with the same number of frames per epoch, two runs on 2 GPUs
without it had a mean reward of 86.9 and 89.9 at epoch 2000, one run on one GPU
94.8; at epoch 10,000 the first of them and the one-GPU run were level.
Enabled by default — this changes multi-GPU behavior relative to rl_games
< 2.0; set `multi_gpu_sync_stats: False` to restore the old (unsynced)
behavior.

### `multi_gpu_sync_stats_mode`

**Type:** str | **Default:** `'pooled'` | **Options:** `'pooled'`, `'broadcast'`

- `'pooled'`: moment-based merge of per-epoch deltas — every rank gets the
  statistics of the pooled global stream. Exact at any world size up to the
  starting samples (mean 0, variance 1), which are counted once per rank. A
  normalizer that starts from 1 sample carries `world_size` of them after a
  fresh merge instead of one (relative effect ~1e-5 against real per-epoch
  batches, decaying as 1/epoch). With `normalize_input_init_count: null` they
  add up to one *global* epoch, as on a single GPU. The default.
- `'broadcast'`: every rank adopts rank 0's statistics (standard DDP
  `broadcast_buffers` semantics). Stateless and idempotent, but estimator
  variance and within-update drift grow ~linearly with world size (at fixed
  per-rank batch geometry) — fine at 2 ranks, prefer `'pooled'` at 8+.

A/B at 2 ranks (envpool Pong, 3 back-to-back seed pairs, 400 epochs):
parity — pooled 19.46 ± 0.38 vs broadcast 18.96 ± 0.28, paired p = 0.398.

### `multi_gpu_grad_sync`

**Type:** str | **Default:** `'ddp'` | **Options:** `'ddp'`, `'flat_allreduce'` | **Applies:** multi-GPU (torchrun) PPO runs

- `'ddp'`: gradients are averaged by `DistributedDataParallel` during
  backward (bucketed, overlapped with compute). The training forward runs
  through the DDP wrapper built once by `setup_multi_gpu()` at the start of
  `train()` and exposed via `train_model()`; rollout inference,
  checkpoints and attribute access keep using the raw model, so state_dict
  keys are unchanged. The default.
- `'flat_allreduce'`: the pre-2.x manual path — one flat all-reduce of all
  gradients after backward. Kept for one release as a compatibility escape
  hatch for downstream agents that override `calc_gradients()` and forward
  through `self.model` directly; scheduled for removal.

Both modes give bit-identical gradients (two-process test on the CPU).
Throughput on 2 GPUs with working peer-to-peer, 16k envs per rank: `'ddp'` is
+1-3% step and total fps at the default `[512, 256, 128]` net on MJLab's Go1,
within noise on Isaac Lab's Humanoid and on Go1 with a ~44 MB-gradient net, and
never meaningfully worse; not measured beyond 2 GPUs. Only on host-staged links
without P2P can `'flat_allreduce'` come out ~4% ahead on small nets. A
multi-GPU run that never routes its training forward through
`train_model()` under `'ddp'` raises at the optimizer step instead of
silently training rank-divergent.

### `ddp_find_unused_parameters`

**Type:** bool | **Default:** `False` | **Applies:** multi-GPU PPO runs under `multi_gpu_grad_sync: 'ddp'` (agent and central value net)

Passed through to `DistributedDataParallel(find_unused_parameters=...)` for
both DDP wrappers under `multi_gpu_grad_sync: 'ddp'`: the top-level key
(default `False`) applies to the PPO agent's model and is the fallback for the
central value net; `central_value_config.ddp_find_unused_parameters` overrides
it for the central value net alone. Set it to `True` when a network contains
heads whose outputs its forward discards — with the default, DDP's reducer
errors at the start of the second iteration because those parameters never
receive gradients. Leave it off otherwise: unused-parameter discovery costs a
graph walk every iteration.

```yaml
config:
  ddp_find_unused_parameters: True      # agent model; the central value net inherits it
  central_value_config:
    ddp_find_unused_parameters: False   # central value net only; overrides the top-level key
```

**Scope:** PPO agent and central value net under `multi_gpu_grad_sync: 'ddp'`;
the `central_value_config` key overrides the top-level one. No effect under
`'flat_allreduce'`.

### `multi_gpu_scheduler_kl`

**Type:** str | **Default:** `'global'` | **Options:** `'global'`, `'local'` | **Applies:** multi-GPU PPO runs (continuous: `schedule_type: per_minibatch`; discrete: its per-mini-epoch stepping)

- `'global'`: the adaptive-LR scheduler sees the cross-rank mean KL (one
  all-reduce per scheduler step). The default and historical behavior.
- `'local'`: the scheduler uses rank 0's local KL estimate, dropping one
  collective per scheduler step. The KL sample size the scheduler sees drops
  by `world_size`; lr is broadcast from rank 0 either way, so ranks never
  diverge. Worth trying when per-rank minibatches are large and profiling
  shows the update phase rendezvous-bound. For discrete PPO under `'local'`
  the logged per-mini-epoch KL is rank 0's local mean as well.

### `capability_manifest`

**Type:** any | **Default:** unset | **Applies:** PPO and SAC full-state checkpoints

Free-form metadata that travels with the policy: whatever this key holds is
saved into the checkpoint and restored on load. rl_games never interprets
it. Use it for anything a checkpoint consumer needs to know about the
policy, for example:

```yaml
config:
  capability_manifest:
    command_ranges: [{quantity: linear_velocity_x, min: -1.5, max: 1.5}]
    terrain_classes: [rigid]
```

On restore, a manifest already declared in the config takes precedence over
the checkpoint's (a warning is printed if they differ).

## Observation Normalization (under `config:`)

### `normalize_input`

Enables online observation normalization: a `RunningMeanStd` tracks per-dimension
mean/variance of the observations and the model normalizes every input with the
current stats. Stats update on each training minibatch forward (train mode) and
are frozen during rollouts and evaluation; they are part of the checkpoint.

```yaml
config:
  normalize_input: True
```

**Default:** none for the PPO agents (`a2c_continuous`, `a2c_discrete`) and for
`central_value_config`, which need the key; `False` for SAC. SAC has its own
`normalize_input` handling and does not use `normalize_input_init_count`.

### `normalize_input_init_count`

How many samples with mean 0 and variance 1 the observation normalizer has already counted when a
training starts.

```yaml
config:
  normalize_input: True
  # normalize_input_init_count: null   # the default: one PPO epoch of samples
  # normalize_input_init_count: 1      # as in rl_games 1.6
  # normalize_input_init_count: 81920  # a number of your own (int or 8.2e4)
```

- **`1`:** the first minibatch decides the mean and the std. In the first epoch the policy is
  therefore trained with other statistics than it collected the data with, and the KL of that epoch can be
  large. With `lr_schedule: adaptive` a large KL lowers the learning rate, at worst to `min_lr`.
- **`null` (default):** one epoch of samples, which makes that jump smaller. For the agents this is
  `mini_epochs * horizon_length * num_actors * num_agents`, because the normalizer counts every minibatch
  of every mini-epoch. The central value network uses its own numbers:
  `central_value_config.mini_epochs * horizon_length * num_actors`. The disadvantage: after `n`
  epochs these samples still count as one epoch in `n + 1`, so an observation that varies little stays too
  small for a long time. An observation with a standard deviation of 0.1, for example, should reach the
  network with 1; after 100 epochs it reaches it with 0.71.

Values below 1 stop with an error.

**Which one to choose:** keep the default; in most tasks the start made no clear difference. For Isaac Lab's Ant
use `1`, and try it when a policy learns more slowly than with rl_games 1.6. These tasks were trained with both:

- On Isaac Lab's Ant `1` was better: a reward of 66.9 against 62.0 (8 trainings each, p = 0.003).
- On MyoSuite's hand pose with an LSTM `null` was slightly ahead: -219.3 against -223.8 after 300 of the
  config's 4,000 epochs (8 trainings each, p = 0.045).
- With a transformer policy on the same task (not part of 2.0.0), `null` lowered the KL of the first epoch from 61
  to 2.5. After 600 epochs both starts were level: -274.7 with `null`, -275.7 with `1` (8 trainings each, p = 0.83).
- On Isaac Lab's Humanoid (5 trainings each), five MuJoCo tasks (8 each) and MyoSuite's elbow pose, finger pose
  (8 each) and hand reach (4 each) no difference was significant. Four of these ran for a part of the config's
  epochs only: MuJoCo's Ant 1,000 of 2,000, Humanoid 600 of 2,000 and Walker2d 600 of 1,000, hand reach 300 of 2,000.

**Multi-GPU:** with pooled stats sync, the first merge sums every rank's samples, so
`null` is one *global* epoch, as on a single GPU.

**Scope:** the key applies to the input normalizer of the PPO agents and of the central value
network; `normalize_input_init_count` inside `central_value_config` overrides it for the central value
network alone. The value normalizer (`normalize_value`) always starts from 1, and SAC does not use the key.

## SAC options (under `config:` and `network:`)

All off by default, except `min_alpha` (0.01, the fixed value of 1.6.5), `resume_refill_frames` (acts only
after a restore) and `multi_gpu_overlap` (acts only with `multi_gpu`). `rl_games/configs/sac_flash_point_mass.yaml`
combines them (FlashSAC recipe) on a GPU-vectorized test task with two action groups.

| Key | Default | Meaning |
|---|---|---|
| `n_step` | `1` | n-step returns, folded at insertion per env. A window stops at the first episode end: a termination does not bootstrap, a time-out bootstraps from the true final obs with `gamma^k` (`k` = rewards summed). A step that both terminates and times out counts as terminated. |
| `action_groups` | unset | Partition of the action dims, e.g. `{right: ["0:3", 6, 7], left: [...]}` (ints or `"start:stop"`). Falls back to `env_info['action_groups']`. Each group gets an actor tower, a Q twin pair, a reward column and a temperature; the env passes per-group rewards in `infos['reward_heads']` (B, H). Needs the `flash_sac` network. |
| `target_entropy_sigma` | unset | Target entropy per group `0.5 n ln(2 pi e sigma^2)` instead of `-target_entropy_coef * n`. |
| `min_alpha` | `0.01`; `0` with `flash_sac` | Floor on the temperature. Default network: in the actor loss. `flash_sac`: in the actor loss and the critic target, and log alpha is clamped at it after every temperature step, so the temperature cannot go below it; off by default there. `0` = no floor. |
| `normalize_reward` | `False` | Divide rewards (per group) by `max(std(G), max\|G\| / normalized_return_max)`, `G` the running discounted return per env (reset after the step that ends an episode). |
| `normalized_return_max` | `5.0` | Largest scaled return; match the critic support. |
| `held_noise` | `False` | Exploration `tanh(mu + sigma * eps)` with `eps` reused for `n ~ zeta(held_noise_zeta_mu)` on `1..held_noise_max_steps` steps (defaults 2.0, 16), drawn per env; an env starting an episode draws fresh noise. |
| `lr_schedule` | constant | `cosine`: linear warm-up over `lr_warmup_steps` updates, cosine to `lr_end_factor` (0.5) x LR at `lr_decay_steps` (default: the run's update count from `max_frames` or `max_epochs`). |
| `lr_per_optimizer_step` | `False` | Index each schedule by its own optimizer's steps: the actor and temperature, stepped every `policy_frequency` updates, then end mid-cosine. |
| `replay_memory_efficient` | `False` | Store every obs once and read the next obs `n_step` env steps later in the ring; true final obs of time-outs go to a side pool. Same-step autoreset only. |
| `replay_obs_dtype` | `float32` | Obs storage dtype (`float16`, `bfloat16`); sampled back as float32. The first stored batch prints its round-trip error, with the columns that lose more than 1e-3. |
| `replay_storage` | `device` | `host`: page-locked host memory read and written by the GPU through a mapped view. |
| `replay_obs_compactor` | unset | Object or `'module:factory'` (called with `env_info`) with `compact_dim`, `aux_dim`, `compact(obs)` and `expand(compact, aux)`: drops reconstructible obs columns before storage and rebuilds them at sample time. Falls back to `env_info['replay_obs_compactor']`. The aux ints come from the obs dict key `obs_aux` and `infos['final_obs_aux']`. Memory-efficient replay only. |
| `resume_refill_frames` | the warm-up length | Frames (per rank) the restored policy collects before the first update after a restore of a checkpoint without a replay buffer (the default, see `save_replay_buffer`). No update runs meanwhile and the policy acts, not random actions. `0`: update from the first stored step, as before 2.0.0. A checkpoint that holds its buffer is not refilled. May be written with an exponent (`1e5`), like `num_warmup_frames`, `replay_buffer_size`, `max_frames` and `max_epochs`. |
| `update_cuda_graph` | `False` | Capture each update (critic step, actor and temperature step, target EMA) once per branch in a CUDA graph and replay it; sampling and the LR schedule stay on the host. `flash_sac` network on CUDA; use with `torch_compile: default` (compile modes with their own CUDA graphs are refused). The first `update_cuda_graph_warmup` (3) updates of each branch run eagerly. With `multi_gpu` the captured update contains the gradient all-reduce, which is only checked between GPUs of one machine: ranks on different machines are refused (`RL_GAMES_ALLOW_MULTI_NODE_CUDA_GRAPH=1` overrides). |
| `multi_gpu` | `False` | Data-parallel SAC under torchrun: each rank steps its own envs into its own replay and samples its own batch; gradients, batch-norm statistics and reward-scale moments are averaged over the ranks every update, so all ranks hold the same networks. `batch_size`, the UTD ratio, `replay_buffer_size` and `num_warmup_frames` are per rank; frames and `max_frames` count all ranks. To keep a one-GPU recipe's batch and updates per frame on N GPUs, divide `batch_size` and multiply `num_updates_per_step` by N; batch norm then normalizes over each rank's `2 * batch_size / N` rows, not the whole batch. What it buys, measured at tracking size (77.8M-parameter critic, batch 4096): splitting the batch this way gives 1.34x updates/s on 2 GPUs and 1.63x on 4 with `bfloat16` gradient traffic (1.14x / 1.27x with float32); the full one-GPU batch on every rank of 4 GPUs gave no wall-clock gain (6.0 vs 9.0 updates/s, and a 4x batch was worth about 1.5 one-GPU updates at the same learning rate). |
| `multi_gpu_overlap` | `True`, `False` with `torch_compile` | All-reduce each gradient from a backward hook, overlapping the traffic with the rest of backward; `False`: one flat all-reduce after backward. Under `torch_compile` all gradients arrive at once and the hooks hide nothing. |
| `multi_gpu_grad_dtype` | `float32` | Precision of the gradient traffic; `bfloat16` halves it. |

Network `flash_sac` (model `soft_actor_critic`): batch norm, unit-norm linear residual blocks and RMS
norm, re-projected after every optimizer step; an ensemble critic with `2 x groups` members, a
categorical value head (`critic: num_bins`, `v_min`, `v_max`; `num_bins: 0` = scalar Q with MSE, which bounds `|Q - bias|` by about `sqrt(units)`, so use it with `normalize_reward`), and
online and target critics run on `[obs; next_obs]` in one batch-norm pass. Keys: `actor: {units,
blocks}`, `critic: {units, blocks, num_bins, v_min, v_max}`, `expansion`, `bn_momentum`,
`log_std_bounds`, and optional `obs_window: {size, steps, hidden, latent}`, a Conv1d encoder over the
last `size` obs columns laid out `(steps, size / steps)`.

Size the categorical support for the entropy term as well as the scaled return: at entropy `H` per group the
soft return shifts by `gamma^n * H * alpha / (1 - gamma^n)` (`n` = `n_step`). For 28 dims at sigma 0.15 (`H` = -13.4),
gamma 0.98 and n 5 that is -126 alpha, -1.3 at alpha 0.01. `info/target_edge_low<h>` and `info/target_edge_high<h>`
log the target mass on the two edge bins.

## Other keys

Keys that the sections above do not cover. "Where" is the block of the YAML file: `config` is `params.config`, `network` is `params.network`, and `central_value_config` and `player` stand inside `config`. "Required" means that the run stops with a `KeyError` or an error without the key.

| Key | Where | Default | Meaning |
|---|---|---|---|
| `multi_gpu` | `config`, PPO and SAC | `False` | Data-parallel training under `torchrun`, one process per GPU. With `False`, every process that `torchrun` starts trains alone. |
| `central_value_config` | `config`, PPO | unset | A separate value network on the env's privileged observation: the key `states` in a vec env's observation dict. A single env sets `use_central_value = True` and returns it as `state`. Required inside: `network` (with `central_value: True`), `minibatch_size` or `minibatch_size_per_env`, `mini_epochs`, `learning_rate`, `clip_value`, `normalize_input`. |
| `truncate_grads`, `grad_norm`, `e_clip`, `weight_decay` | `central_value_config` | `False`, `1`, `0.2`, `0.0` | This network's own values. The agent's values of the same names are not used for it. |
| `lr_schedule` | `central_value_config` | constant | `linear`: the rate falls to 1e-6 over the run's `max_epochs` or `max_frames`. `adaptive` has no effect here. |
| `use_action_masks` | `config`, discrete PPO | `False` | Ask the env for the valid actions at every step and sample only from them. The env has to be registered with `'vecenv_type': 'RAY'` and to have `has_action_mask()` and `get_action_mask()` (bool, one row per agent); `GYMNASIUM` does not support this key. A vec env class of your own needs `has_action_masks()` and `get_action_masks()`. |
| `seq_length` | `config`, PPO with an RNN | `4` | Steps in one training sequence. Choose `horizon_length` and `minibatch_size` as multiples of it. |
| `actor_lr`, `critic_lr`, `alpha_lr` | `config`, SAC | required | Learning rates of the actor, the critics and the temperature. |
| `batch_size`, `replay_buffer_size` | `config`, SAC | required | Transitions in one update, and transitions the replay buffer holds. |
| `init_alpha`, `learnable_temperature` | `config`, SAC | required | Start value of the temperature, and whether it is trained towards the target entropy. |
| `utd_ratio` | `config`, SAC | unset | Gradient updates per env frame: `round(utd_ratio * num_actors)` updates, at least 1, after each env step. Unset: `num_updates_per_step` (`1`) updates after each env step. |
| `num_warmup_frames` | `config`, SAC | unset | Env frames of random actions before the first update. Unset: `num_warmup_steps` (`1000`) epochs of them. |
| `num_steps_per_episode` | `config`, SAC | `1` | Steps of each env in one epoch. |
| `critic_tau`, `policy_frequency`, `critic_grad_clip` | `config`, SAC | `0.005`, `2`, `5.0` | Share of the critic mixed into the target critic after each update; critic updates per actor and temperature update; largest gradient norm of the critics (`0`: no clipping). |
| `target_entropy_coef` | `config`, SAC | `1.0` | The target entropy is `-target_entropy_coef` times the number of action dimensions. |
| `save_replay_buffer` | `config`, SAC | `False` | Store the replay buffer in the checkpoints. |
| `device` | `config` | `cuda:0` | Device of the training: `cuda`, `cpu` or `mps`. With `multi_gpu` each rank takes its own GPU. `--play` does not read this key. |
| `device_name` | `config`, `--play` | `cuda` if there is a GPU, else `cpu` | Device of the player. |
| `max_epochs`, `max_frames` | `config` | `-1` | Length of the run; `-1`: no limit. Without both, only `score_to_win` or `stop_fn` ends the training. For PPO `max_steps` is another name of `max_frames`. |
| `save_best_after` | `config` | `100` for PPO, `500` for SAC | First epoch that may save a new best score as `nn/<name>.pth`. `score_to_win` is checked at those saves. |
| `save_frequency` | `config` | `0` | Also save `nn/last_<name>_ep_<epoch>_rew_<reward>.pth` every N epochs. PPO starts after the first finished game. `0`: off. |
| `min_lr` | `config`, PPO | `1e-6` | Lowest learning rate of the `adaptive` and `linear` schedules. |
| `schedule_entropy` | `config`, PPO | `False` | With `lr_schedule: linear`, `entropy_coef` falls to 1e-4 along with the learning rate. |
| `clip_actions` | `config`, continuous PPO | `True` | Clamp actions to `[-1, 1]` and scale them to the env's range. `False`: the env gets the raw action, as MJLab's tasks expect. On Go1 and G1 the clamp and an entropy bonus together let the exploration noise grow without limit, see [MJLAB.md](MJLAB.md#go1-and-g1-flat-velocity). |
| `normalization` | `network` | none | `layer_norm` or `batch_norm` after each layer of the MLP and the CNN. The key stands beside `mlp`, not inside it. `resnet_actor_critic`: the MLP only. With `type: conv1d` use `batch_norm`; `layer_norm` stops with a shape error. |
| `norm_only_first_layer` | `network: mlp` | `False` | Use `normalization` after the first MLP layer only. `resnet_actor_critic` and `d2rl: True` do not read it. |
| `layer_norm`, `concat_input`, `concat_output` | `network: rnn` | `False` | LayerNorm on the RNN's output; add the observation (or CNN output) to the RNN's input, when the RNN follows the MLP; add it to the RNN's output. `resnet_actor_critic` reads `layer_norm` only. |
| `permute_input` | `network: cnn` | `True` | `True`: images come as (height, width, channels). `False`: as (channels, height, width), for example Atari from EnvPool. |
| `conv_depths` | `network: cnn`, `resnet_actor_critic` | required | Channels of the Impala blocks, for example `[16, 32, 32]`. |
| `require_rewards`, `require_last_actions` | `network`, `resnet_actor_critic` with an RNN | unset | Give the last reward or the last action to the RNN. The env's observation is then a dict with `observation`, `reward` and `last_action`. |
| `min_sigma`, `logstd_bounds` | `network: space: continuous` | `0`, unset | `min_sigma` is added to the policy's std, so the std stays above it. `logstd_bounds: [min, max]` clamps the raw log-std (`sigma_parametrization: exp` only). Only the model `continuous_a2c_logstd` uses them. |
| `log_std_bounds` | `network`, `soft_actor_critic` | required | `[min, max]` of the actor's log-std, for example `[-5, 2]`. |
| `shift_value`, `max_val`, `log_val` | `config: reward_shaper` | `0`, no limit, `False` | The reward becomes `(reward + shift_value) * scale_value`, clipped to `[min_val, max_val]`. `log_val: True` takes the logarithm of the result. |
| `vecenv_type`, `import_modules` | `config` | unset, `[]` | `vecenv_type` registers `env_name` with a vec env type such as `MJLAB`. `import_modules` lists Python modules to import first, for example those that register your envs and networks. |
| `algo_observer` | `config` | `default` | `isaac` logs the `episode` statistics and the single numbers that Isaac-style envs put into the infos. It does not log the `scores/*` curves of `default`. |
| `train_dir`, `full_experiment_name` | `config` | `runs`, unset | The run writes to `<train_dir>/<full_experiment_name>`, or to `<train_dir>/<name>_<day-hour-minute-second>` without that name. |
| `games_to_track` | `config` | `100` | The reported score is the mean of this many finished games. |
| `normalize_rms_advantage`, `adv_rms_momentum` | `config`, PPO | `False`, `0.5` | With `normalize_advantage`, use moving statistics instead of those of the current batch; the second key is their decay. |
| `env_config` | `config: player` | the training's `env_config` | Replaces the training's `env_config` as a whole, so repeat every key you need. The seed is kept. |
| `n_game_life`, `balance_env_rewards`, `max_steps` | `config: player` | `1`, `False`, `27000` | Play `games_num * n_game_life` episodes and count `n_game_life` of them as one game; average each env first, so that envs with short games do not count more; steps after which the player resets the envs. |
| `use_async`, `flatten_obs` | `config: env_config`, Gymnasium envs | `True`, `False` | Run every env in a process of its own (`False` by default with `render_mode: human`); flatten dict or image observations to a vector. Only for envs that `gymnasium.make` builds: with an `env_creator` of your own, training ignores both keys, and `--play` passes them to your creator. |
