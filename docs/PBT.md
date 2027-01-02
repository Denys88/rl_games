# Population Based Training (PBT)

rl_games ships the PBT observer of [DexPBT](https://arxiv.org/abs/2305.12127) (originally from
[IsaacGymEnvs](https://github.com/NVIDIA-Omniverse/IsaacGymEnvs); Isaac Lab's `isaaclab_rl`
maintains its own port) in `rl_games.common.pbt`. Each member of a population is its own training
process, or torchrun job, with a `PbtAlgoObserver`. Members share a workspace directory and rank
themselves against each other at fixed intervals. A member that falls behind restarts from a better
member's checkpoint, or its own, with mutated hyperparameters: it re-executes itself, or takes the
change in its running process ([Restart modes](#restart-modes)).

Supported agents: `a2c_continuous` and `a2c_discrete` (PPO). SAC is not supported: the observer
raises `NotImplementedError` when SAC's `train()` starts.

## Quick start

[`examples/pbt/`](../examples/pbt/) is a runnable CartPole population and the template for a train
script ([its README](../examples/pbt/README.md) has the details):

```bash
bash examples/pbt/run_population.sh --members 4 [--device cuda] [--train-dir DIR] [--supervise] \
    [-- member args]
```

It runs on CPU in under a minute. Member i logs to `<train-dir>/logs/member<i>.log`, and
`tensorboard --logdir <train-dir>` shows each member's `pbt/*` scalars next to `rewards/step`.
Each population needs its own `--train-dir`, by default a new timestamped one
([Reusing a workspace](#reusing-a-workspace)). The script passes `--seed` to every member:
members train with `member_seed(seed, idx)`, and each restart gets a seed derived from it. The
example ranks members by their episode return (`episode.r`, from gymnasium's
`RecordEpisodeStatistics`) and turns `torch_compile` off unless
`agent.params.config.torch_compile=true` is given. The member options `--self-mutation in_process`,
`--transfer in_process` and `--restart-mode exit` select the [restart modes](#restart-modes);
`--supervise` runs each member under its supervisor with `--restart-mode exit`. A member of several
GPUs is one torchrun job:

```bash
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
    examples/pbt/train_member.py --policy-idx 0 --num-policies 4 --seed 42 --distributed
```

## Writing a train script

A restart re-executes the member's launch command with `--checkpoint=<member dir>/restart.pth` and
every mutable parameter as a `<key>=<value>` override, e.g. `agent.params.config.gamma=0.99`. A
train script must:

1. accept those overrides and the checkpoint argument (`checkpoint_arg`); `rl_games/runner.py`
   doesn't. Isaac Lab's Hydra train script takes them as they are;
   `examples/pbt/train_member.py` uses argparse's `parse_intermixed_args`. Values are written with
   Python's `str()`, and PyYAML reads `1e-05` as a string: parse a value as int, then float, then
   YAML;
2. pass its launch command as `launch_argv=list(sys.argv)`, captured before anything rewrites
   `sys.argv` (`python -m` launches: [The restart command](#the-restart-command));
3. call `validate()` before building the environment, so a config error costs no scene build;
4. seed each member with `member_seed(seed, policy_idx)` and pass the seed on the command line
   ([Seeds](#seeds));
5. give each member a fixed `full_experiment_name` (e.g. `pbt_p00`) on every launch. Without one
   (rank 0 warns), each restart writes into a new timestamped run directory, and members started
   in the same second share one;
6. launch all members with the same `train_dir` and the same `pbt` section apart from
   `policy_idx` (`num_policies`, `interval_steps`, `workspace`, ...): the workspace is
   `<train_dir>/<workspace>`, a member numbers its iterations by its own `interval_steps` and
   reads its peers' files by those numbers, and `num_policies` sizes the ranking, the reporting
   gate and the worst and top groups. A restart re-runs the train script, which reads its config
   again: a config edited under a running population reaches only the members that restart
   afterwards, and members whose population settings then differ leave each other out
   ([Member identity](#member-identity));
7. for a multi-GPU member, pass an `args_cli` with `distributed=True`
   ([Multi-GPU members](#multi-gpu-members));
8. register custom mutation functions at import ([Mutation functions](#mutation-functions));
9. combine observers with `rl_games.common.pbt.MultiObserver`, which forwards every `AlgoObserver`
   hook ([Extending the observer](#extending-the-observer)). A chain that misses `after_train`
   writes no exit record when the run ends, and peers then drop the member as stale instead of
   keeping it ranked as finished; one that misses `before_steps` can't load transfers in process.
   Isaac Lab's `isaaclab_rl` `MultiObserver` forwards neither;
10. optionally pass `code_fingerprint=` (an identifier of the integration's code, e.g. a hash of
    its sources): members whose fingerprints differ leave each other out.

```python
import sys

LAUNCH_ARGV = list(sys.argv)          # before anything can rewrite sys.argv

from rl_games.common.pbt import MultiObserver, PbtAlgoObserver, member_seed, validate
from rl_games.torch_runner import Runner

agent_cfg = ...                       # {"params": rl_games params, "pbt": {...}}, overrides applied
validate(agent_cfg)                   # before the env is built
params, idx = agent_cfg["params"], agent_cfg["pbt"]["policy_idx"]
seed = args_cli.seed if args_cli.seed is not None else params["seed"]   # the seed the run uses
params["seed"] = member_seed(seed, idx)
params["config"]["full_experiment_name"] = f"pbt_p{idx:02d}"
pbt = PbtAlgoObserver(agent_cfg, args_cli, launch_argv=LAUNCH_ARGV)
runner = Runner(algo_observer=MultiObserver([my_other_observer, pbt]))
runner.load({"params": params})
runner.run({"train": True, "play": False, "checkpoint": args_cli.checkpoint, "sigma": None})
```

The mutable parameters are keys of the flattened `{"agent": agent_cfg}`, e.g.
`agent.params.config.gamma`. Values outside the agent config (e.g. env reward weights) are passed
as `extra_params={"env.rewards.success.weight": 10.0}`, keyed by the override name the train script
accepts. A `pbt` section ([Config reference](#config-reference) has every key):

```yaml
pbt:
  enabled: true                # read by the train script: attach the observer
  policy_idx: 0                # unique per member, 0..num_policies-1
  num_policies: 8
  workspace: pbt_workspace     # <train_dir>/pbt_workspace, shared by the members
  objective: episode.success   # dotted address into the env infos, required
  interval_steps: 20000000     # frames between PBT iterations
  initial_delay: 200000000
  start_after: 100000000
  replace_rule: dexpbt
  replace_fraction_worst: 0.3
  mutation_rate: 0.15
  change_range: [1.1, 1.5]
  mutation:
    agent.params.config.kl_threshold: mutate_float
    agent.params.config.entropy_coef: mutate_float
    agent.params.config.mini_epochs: mutate_mini_epochs
    agent.params.config.e_clip: mutate_eps_clip
    agent.params.config.gamma: mutate_discount
```

Under `lr_schedule: adaptive`, set `min_lr` and `max_lr` explicitly
([CONFIG_PARAMS.md](CONFIG_PARAMS.md)): `max_lr` also caps `learning_rate` mutations.

## How a population runs

A member's progress is its frame, the learner's `frame`: agent steps summed over the member's ranks,
`horizon_length * num_actors * num_agents` per epoch (times `world_size` under `multi_gpu`). With
`interval_unit: epochs` it is the learner's completed epochs instead (`epoch_num - 1` at the PBT
step), the same on every rank. `interval_steps`, `start_after` and `initial_delay` count this unit;
the workspace's `frame` and the `pbt/*` x axis stay in frames.

The observer runs once per epoch, after the rollout and before the update. A PBT iteration is due
when `progress // interval_steps` passes the last iteration; a process's first one comes at the
first boundary after its start. It runs once the objective is known ([Objective](#objective)),
and is retried at every epoch until then, so a member's iterations may skip boundaries.

At an iteration, rank 0:

1. renews the member's owner record ([Liveness and ownership](#liveness-and-ownership));
2. saves a scored checkpoint (`<iteration>.pth`, `<iteration>.yaml`) into its member directory;
3. loads every member's newest checkpoint at or below this iteration, deletes its own old files
   ([Workspace](#workspace)) and prints the population table;
4. records a new population best in `best/` when it holds it;
5. applies the replacement rule and appends the outcome to the member's `decisions.jsonl`
   ([Records and logs](#records-and-logs)). A replacement writes `restart.pth` (the source's
   checkpoint with the member's counters) and `restart.yaml`, and takes effect in the same step,
   before this epoch's update ([Restart modes](#restart-modes)).

A member is not replaced in its grace windows, near the end of its run, or once its population has
finished ([Stopping a population](#stopping-a-population)). It skips its own decision, and its
workspace yaml says `replaceable: false`, which keeps it out of its peers' worst group:

- for `start_after` after each process start (a fresh launch, a resume or a restart) and after a
  self-mutation or transfer applied in process;
- until its progress reaches `initial_delay` (a restart keeps the member's frame and epoch);
- when less than `max(start_after, interval_steps)` is left after this epoch before the run ends:
  `max_epochs - epoch_num` epochs or `max_frames - frame -` this epoch's frames, whichever is
  nearer, in the unit (frames counted in epochs are rounded up: the epoch that passes `max_frames`
  is played in full); no limit when both are -1. A decision in the last epoch could never run, and
  a restart near the end could not leave its grace window. The log says `N <unit> left after this
  epoch before max_epochs ends the run ... no replacement this close to the end`.

**Initial mutation.** With `initial_mutation: true` a fresh member mutates its
`agent.params.config.*` values once at init, so a population launched from one config starts
diverse. Fresh means no restart payload (also none from `member_resume`) and no numbered yaml in
its member directory; a launch from a checkpoint into an empty member directory counts as fresh. It
uses `mutation_rate`, draws again until a value changes (at most 20 draws) and respects
`mutation_bounds`. The draws come from (the `seed_arg` value of the launch command, `launch_argv`
or else `sys.argv`, and `policy_idx`): the same on every rank, different across members, and
independent of `params['seed']`, to which train scripts add the rank. A relaunch before the first
save draws the same values. The values are written into the params dict the observer is built
with, so the train script passes that same dict to `runner.load` afterwards (Isaac Lab's train.py
and `examples/pbt` do). Env keys and `extra_params` keep their values, with a notice. The first
workspace yaml records the values.

**Starting from a trained checkpoint.** A member often trains on a fraction of the batch the
checkpoint was trained with, because the envs are split among the members. Under
`lr_schedule: adaptive` the schedule holds the KL of an epoch's updates near `kl_threshold`,
whatever the batch. A quarter of the envs at the same `horizon_length` is a quarter of the frames
per epoch, so at the same threshold the policy moves about four times as far per frame, and a
trained policy can lose its level. Start with `kl_threshold` scaled by the per-member batch over
the checkpoint's batch, and check that its `mutation_bounds` contain the scaled value: PBT does not
search outside the bounds.

## Replacement rules

### dexpbt

The default. Members are ranked by objective; members that have not reported rank last. Equal
objectives are ordered by a shuffle seeded with (`pbt.workspace`, iteration): every member uses the
same order at an iteration, and it changes at the next. Each member decides about itself:

1. It is a candidate when it is among the last `ceil(replace_fraction_worst * num_policies)` members
   of the ranking that can be replaced now (status `OK` below). Members arrive one after the other,
   so one iteration can replace more than that
   ([Ranking the previous iteration](#ranking-the-previous-iteration)).
2. Nothing is replaced until more than `max(2, num_policies // 2)` members have reported. With 2
   members dexpbt never replaces (rank 0 warns at init).
3. It is kept when its best pooled objective during this iteration reaches the lowest objective of
   the top group, the best `ceil(replace_fraction_best * num_policies)` reported members.
4. It draws a donor from the top group. If the donor leads by more than
   `replace_threshold_frac_std` population stds (the worst 20% left out of the std) and by more than
   the absolute margin, it restarts from the donor's checkpoint (a transfer); otherwise from its
   own, with mutated values (a self-mutation). The absolute margin is `replace_threshold_absolute`
   when it is > 0, in objective units, else DexPBT's `replace_threshold_frac_absolute * |donor
   objective|`.
5. The new values mutate the donor's with probability `leader_params_prob`, else the member's own.

DexPBT's fractional margin scales with the donor's objective, so an offset changes decisions: with
an objective of 11 + success and success gaps of a few hundredths, the default 0.05 asks for a lead
of about 0.55, and every replacement becomes a self-mutation. `replace_threshold_absolute: 0.02`
decides there as on success alone, and no constant offset changes a decision. When `replace_rule`
is unset, rank 0's notice of the resolved rule shows the margin in use.

Size the margin from the objective's noise. A member's `decisions.jsonl` has its objective at
every iteration: its differences between consecutive iterations without a replacement, beyond the
trend, have about 1.4 times the standard deviation of one reading. Members that are equal still
differ by that noise, and the rule compares the worst of them with one of the best: in 5% of the
decisions the donor's lead is above 3.3 standard deviations of one reading with 4 members, 3.8 with
8, 4.2 with 16 and 4.5 with 32. With a smaller margin, noise alone gets members replaced, including
a member that leads on average. The default relative margin (5% of the donor's objective) covers
this only while one reading's standard deviation is below about 1% of the objective. Otherwise set
`replace_threshold_absolute` to about 4 standard deviations of one reading (3 times the standard
deviation of those differences), or average more episodes (`objective_window` above the env count)
until that is below the differences worth selecting on.

The checkpoint summary's `Status` column shows how the deciding member sees each member:

- `—`: has not reported;
- `foreign`: runs other code or another population setup ([Member identity](#member-identity));
- `stale`: no sign of life for longer than the liveness window ([Liveness](#liveness));
- `finished`: ended its training normally;
- `waiting`: alive, but 2 or more iterations behind for longer than the liveness window;
- `not replaceable`: its newest yaml says `replaceable: false` (it decided a restart and the
  restarted process has not saved yet, or it is in a grace window or near its end);
- `behind`: its newest yaml is 2 or more iterations behind the deciding member's and not below the
  decider's own objective at that iteration (a member behind that is below it stays `OK`);
- `OK`: can be replaced.

`foreign` and `stale` members are left out of the ranking, the donors, the std, the reporting gate's
count and the population best. The others still rank, count for the gate and can be donors. A
decision line adds `(the worst replaceable member; [..] rank lower)` when members that can't be
replaced now rank below the deciding one.

### threshold

Members below `min(mean - threshold_std * std, mean - threshold_abs)` of the reported objectives
restart from a random leader, a member above
`max(mean + threshold_std * std, mean + threshold_abs)`, always mutating the leader's values;
without leaders they self-mutate. There is no reporting gate or worst group. Configs that set
`threshold_std` or `threshold_abs` without `replace_rule` use this rule.

### Both rules

- A self-mutation that changes no value prints `no-op self-mutation: keep training` and changes
  nothing: no `restart.pth`, no new grace window. Its chance is about `(1 - mutation_rate)^k` for k
  keys (13% for 7 keys at 0.25), more when values sit at a clamp. A transfer always restarts, also
  with unchanged values.
- `mutation_bounds` (`{key: [lo, hi]}`) clamps every replacement's new values into the bounds, the
  donor's unmutated values too; an integer param (an int that `mutate_mini_epochs` or a custom
  function mutates) is clamped to the integers inside. The no-op check and `mutated` use the
  clamped values, so a value clamped back counts as unchanged. `validate()` warns at init about a
  configured value outside its bounds. Only the base `_pbt_iteration` clamps; a copy calls
  `rl_games.common.pbt.mutation.clamp_to_bounds(new_params, cfg.mutation_bounds)`.
- The tie order also picks the population-best owner (`best/`) and `pbt/rank`, so tied members get
  distinct ranks.
- PBT's draws (the donor, the `leader_params_prob` coin, the mutation coins and factors) come from a
  generator private to the member ([Seeds](#seeds)).

### Ranking the previous iteration

Members reach an iteration one after the other, often minutes apart. By default each one ranks the
newest saves it finds when it arrives, so members can see different rankings. Under dexpbt one
iteration can then replace more members than the worst group holds:

- Right after `initial_delay` all earlier saves say `replaceable: false`. The first member to arrive
  is the only one that can be replaced, so it counts as the worst, even when it is one of the better
  ones.
- A member that was just replaced can't be replaced again. The next one up then counts as the worst,
  in the same iteration.

With `rank_by_previous_iteration: true` every member ranks the saves of the iteration before. They
are normally complete by then, so all members see the same worst group. In simulated runs (this code
with an invented learner, eight members, a worst group of two) the default replaced up to five
members in one iteration, and 19% of its transfers replaced a member outside the worst two of those
that could be replaced. With the option no iteration replaced more than two members, and every one
of them was among the worst two. What changes with it:

- Only the ranking is one iteration old: a transfer still copies the donor's newest checkpoint.
- A grace window counts one iteration longer, so the first replacement after `initial_delay` comes
  one iteration later. At a population's first iteration nobody is compared, and a member without an
  earlier save keeps training.
- A member that skipped two or more iterations ranks the saves of its own last one.
- Step 3 of [dexpbt](#dexpbt) compares the member's best objective since the iteration before, and
  its objective there, with the top group of the iteration before. So a member that has caught up
  since is kept. While every member improves by more than the gap between the worst and the top
  group within one iteration, nobody is replaced.
- The [decision lines](#decisionsjsonl) name the iteration that was ranked. The summary table, the
  `pbt/*` scalars and `best/` still show the newest objectives.
- All members need the same value ([Member identity](#member-identity)). `force_outcome` ignores the
  option.

One iteration can still replace more than the worst group when members are more than an iteration
apart: after many iterations at different speeds, after a stop of all members, when members skip
iterations, or when an iteration is shorter than the differences in start-up time. Some saves of the
iteration before then come after others have decided. In the simulation with speeds that differ by
up to 15%, 3% of the transfers replaced a member outside the worst two (20% by default).

Keep `start_after` at two intervals or more. A restarted member's first save comes late, because its
objective window has to fill first. With a shorter grace window that save already says that the
member can be replaced, and members that arrive before it see another worst group than those after
it.

### Differences from IsaacGymEnvs' DexPBT

With every member reported and replaceable and no ties, the rule takes the same worst group and
draws donors from the same top group as IsaacGymEnvs' for the same objectives (the draws
themselves come from another generator). Otherwise:

- IsaacGymEnvs takes the worst group from the whole ranking: a member that never reported (ranked
  at -1e9), or one restarting, lagging or in its grace window, holds a worst slot that a member
  able to act would need. With IsaacGymEnvs' default `replace_fraction_worst` of 0.125 that is the
  only slot of a population of up to 8 members, and nobody else is replaced. Its top group can
  include members that never reported, and dead members stay ranked.
- It breaks ties by index, restarts on no-op self-mutations, decides in a run's last epochs, and
  mutates every member's values at launch (`initial_pbt_check`; rl_games: `initial_mutation`).
- Its objective is a different estimator ([Objective](#objective)).

## Objective

`objective` is a dotted address into the env infos: e.g. `episode.Episode_Reward/success`
(Isaac Lab-style nested infos), `scores` (flat dicts) or `episode.r` (gymnasium's
`RecordEpisodeStatistics`). It is looked up at every env step; only the episodes that end on a
step count:

- a per-env tensor or array is read at the finished envs. Done indices arrive per agent
  (`env * num_agents`), as rl_games passes them to observers, and are read at
  `index // num_agents`. A tensor with one value per agent (`num_envs * num_agents` of them) is
  averaged over each finished env's agents. A NaN or inf entry drops only its own episode;
- a scalar is the mean over the envs that finished on that step (Isaac Lab episode logs), weighted
  by their count. A NaN or inf scalar drops all of them.

Dropped episodes count as non-finite; episodes that end on a step where the address can't be read
count as unreadable.

**Objective function.** `pbt.objective_fn: 'pkg.module:function'` (dotted attributes after `:`, as
in entry points), or `PbtAlgoObserver(..., objective_fn=fn)` (setting both raises), computes the
objective in place of the lookup. `objective` may then be empty; a set one is not read (`validate()`
notes it). The function is called as `fn(infos, done_indices, num_agents, algo)` at every env step
on every rank, with the learner as `algo`, and returns what a lookup would: a per-env tensor or
array, or a scalar, read as above. When only some of the finished episodes count, it returns
`(objective, done_indices)` with those; the others count as nothing. None means no objective on this step: the episodes that ended
count as unreadable, so a function that always returns None ends in the `RuntimeError` below, like
a vanished infos key. Its exceptions, and those from reading its value (e.g. a per-env tensor
shorter than the envs), propagate: they are bugs. `rl_games.common.pbt.objectives` has two for
backends whose infos carry no per-episode objective: `episode_return` (the learner's running reward
sum at the finished envs; any backend, e.g. MuJoCo on envpool) and `game_score` (envpool Atari's raw
score when the game ends, at game over or the time limit; under `episodic_life` a lost life is no
episode for PBT, so each env keeps its last game's score). The path is imported at init on every rank
(`validate()` checks it, and takes `objective_fn=` for a function object); a malformed path, one
that doesn't import, or a non-callable target raises `ValueError`. Warnings name the function. It
replaces an observer ahead of PBT's in a `MultiObserver` that writes `infos[key]`; such an
observer keeps working, with the same windows and counts. The path is a
population setting ([Member identity](#member-identity)); a function passed in code is not, and
`code_fingerprint` covers it.

A member's objective is pooled across ranks. With `objective_window: 0` (the default) it is
DexPBT's estimator: the mean of each env's latest finished episode, every env weighted equally. A
scalar objective (the mean over the envs that finished on a step, as Isaac Lab logs it) is copied
to each of them. With `objective_window: N` it is the mean of the latest N finished episodes of each
rank, every episode weighted equally: envs with short (failed) episodes count more, and after the
synchronized reset of a (re)start, when the first episodes to end are the short ones, the mean
swings for many episode lengths (4096 envs, half the episodes running to a 600-step limit and half
failing after 20-100 steps: std 0.12 over the next 6000 steps, against 0.009 per env).

An objective that some envs never report needs a window. That is the case when an objective
function counts only the episodes of certain envs: in self-play, the matches against a frozen
snapshot and not those against scripted opponents, when each env keeps its kind of opponent. At 0
the member waits for the other envs at every boundary (`waits for objective ...: S of E envs have a
finished episode`, with the same S each time) and is never ranked.

An iteration runs only when the objective is known: at 0, every env of every rank has finished an
episode since the process start (or the last in-process change); with a window, every rank's window
is full and every rank has counted a finite episode since the previous iteration. At 0 a NaN,
infinite or unreadable episode leaves its env's previous value in place, so the objective stays
known; a rank on which every env has ended an episode since its last finite one, none of them
finite, still holds the iteration (and raises, below). Until then the iteration is retried at every
epoch without advancing the iteration counter: the member does not save, compare or get replaced,
and an old mean is never published again. Rank 0 warns once per boundary, with the last lookup error
of the interval:

- `waits for objective '<key>': S of E envs have a finished episode, on k of n ranks still missing
  some (X non-finite and Y unreadable dropped)` at 0, or `N finished episodes counted, W per rank
  needed (...)` with a window, until the objective is known;
- `waits for a new objective '<key>' [on k of n ranks]: V finite, X non-finite and Y unreadable
  episodes since iteration I` after that.

A lookup that fails on a step where no episode ended counts nothing, but it still shows as the
last lookup error. With `episode.r` from `RecordEpisodeStatistics`, which adds `episode` to the
infos only on steps where an episode ends, the warnings therefore show `KeyError('episode')` with 0
unreadable episodes: that is harmless.

Every rank raises `RuntimeError` after `max_consecutive_errors` boundaries in a row at which some
rank had failed: since its last finite objective (counted from the last iteration with a window)
each of its envs ended an episode, at least a window (at 0: the env count) of episodes ended, and
none had a finite objective. That is a diverged
policy, a wrong address, or infos that no longer carry the objective. Waiting for episodes to end
never counts: after a (re)start every env resets, so with few early terminations episodes end in
bursts at the time limit. With several ranks the decision uses the values pooled in the one
all-reduce per epoch, so all ranks wait, advance and raise at the same epoch.

A state whose networks hold NaN or inf is never saved into the workspace or copied for a restart.
Such a save fails (it counts toward `max_consecutive_errors`), and the member's last finite
checkpoint stays its newest.

Prefer a true task metric over raw reward when reward shaping is non-stationary. With a
curriculum, rank curriculum progress first (e.g. progress + 0.01 * success, as DexPBT's tolerance
curriculum did): members at different levels face different tasks.

An objective read from training episodes is measured with the exploration noise on. A member with
a larger action std usually scores lower on `episode_return`, and on any metric of training play,
whatever its mean policy is worth. A population that mutates the size of the noise (`min_sigma`,
for one) on such an objective is selected toward less noise. Use an objective that does not depend
on the noise, or keep those settings out of `pbt.mutation`.

## Restarts

### Restart modes

A replacement takes effect in the `after_steps` of its decision epoch E, before E's update.
`restart.pth` holds the completed epoch E-1 and the decision frame.

- **exec** (`restart_mode: exec`, the default): rank 0 writes `restart.pth` and `restart.yaml` and
  re-executes the restart command in place ([The restart command](#the-restart-command)); the other
  ranks flush stdio and exit. The new process starts up again (env, wandb, torchrun), restores
  `restart.pth` and continues at epoch E, playing E's rollout again. Each restart of a multi-GPU
  member nests a launcher level ([Multi-GPU members](#multi-gpu-members)).
- **exit** (`restart_mode: exit`): rank 0 writes `restart.pth` and `restart.yaml` and ends with
  status 75 (`pbt_utils.RESTART_EXIT_CODE`, EX_TEMPFAIL), the other ranks with 0; the member's
  [supervisor](#the-supervisor) runs its own command again from the record. The launcher keeps all
  its arguments, launchers don't nest, `pbt.launcher` is unused, and each restart is a new process.
  Without a supervisor the member just ends at its first restart, with status 75.
- **in-process self-mutation** (`self_mutation: in_process`): every rank sets the new values on the
  running learner before E's update; the member keeps its weights, process and episodes.
- **in-process transfer** (`transfer: in_process`): every rank loads `restart.pth` into the running
  learner at the start of epoch E+1; no process starts.

The in-process modes apply when every changed key is an `agent.params.config` value that `set_param`
supports ([Extending the observer](#extending-the-observer)): `learning_rate`, `entropy_coef`,
`weight_decay`, `kl_threshold`, `mini_epochs`, `grad_norm`, `critic_coef`, `bounds_loss_coef`,
`gamma`, `tau`, `e_clip`. Env and `extra_params` values, `central_value_config` values, other keys,
and for a transfer a donor's value this member doesn't mutate make it a restart, with a log line
naming the keys.

### In-process changes

**Self-mutation.** Rank 0 broadcasts the new values ([Multi-GPU members](#multi-gpu-members)), and
every rank sets them with `set_param` before E's update (the LR by its schedule's rule:
[Extending the observer](#extending-the-observer)): `gamma` and `tau` take effect from the next
rollout's returns, the other keys in this epoch's update. Then every rank starts its objective
window over (the next iteration waits for full windows again), and the grace window restarts: the
decision's yaml says `replaceable: false`, as a transfer's does. The
change is recorded as a `decisions.jsonl` line with outcome `in_process` and `mutated`, a
`pbt_history` entry with `in_process: true` and `pbt/<param>` scalars at the iteration's x; the
learner's next checkpoints and workspace yamls carry the new values. The restart count stays, and
no `restart.pth` or `restart.yaml` is written. The member keeps everything else: weights,
optimizer, normalizers, loss scale, env state and the episodes in flight, random streams, the wandb
run and the process (no start-up, no launcher level). If it crashes before its next save,
`member_resume` relaunches it from its newest numbered checkpoint with the values from before the
mutation.

**Transfer.** The decision writes `restart.pth` and `restart.yaml` as a restart does (so
`member_resume` retries it as a restart if the member dies before its next save), its
`decisions.jsonl` line is `transfer` with `in_process: true`, and the decision's yaml says
`replaceable: false`. The member finishes E's update with its own weights (that update is
discarded), and every rank loads `restart.pth` at the start of the next epoch, before the rollout:
loaded at the decision, the donor's weights would train on the member's rollout (KL 0.5 instead of
0.0024 on CartPole). [What a restart keeps](#what-a-restart-keeps) lists what it takes over. It
costs that one update, and no process start, env build, torchrun or wandb finish. The learner's
observer chain must forward `before_steps` (rl_games' `MultiObserver` does, Isaac Lab's copy
doesn't); otherwise the first epoch raises on every rank. A subclass that replaces `_pbt_iteration`
transfers by restart.

### The supervisor

```bash
python -m rl_games.common.pbt.supervise --workspace <train_dir>/<workspace> --policy-idx N \
    [--max-retries 3] [--backoff 10] -- <member command> agent.pbt.restart_mode=exit
```

The supervisor runs the member's command (e.g. `python -m torch.distributed.run --standalone
--nnodes=1 --nproc_per_node=2 train.py ...`) as its child, in a process group of its own. When the
child ends:

- a requested restart (status 75, or a `restart.yaml` the member ended for) relaunches at once from
  the record, through `member_resume(..., requested=True)`;
- a normal end (a new `exit.yaml`, or status 0) exits 0;
- a crash relaunches after `backoff * 2^(k-1)` seconds at the k-th crash in a row, for at most
  `--max-retries` crashes in a row (a new workspace checkpoint resets the count), then exits with
  the crash's status. Once a launch has saved a workspace checkpoint, the relaunch is what
  `member_resume` picks ([Resuming a member that died](#resuming-a-member-that-died)), and one from
  a numbered checkpoint starts a new wandb run; until then the command runs again as given;
- when `owner.yaml` names another process that may still run the member, it exits with the
  member's status, without a relaunch;
- SIGTERM, SIGINT and SIGHUP go to the member's process group, and the supervisor exits with the
  member's status (128 + N for signal N), never relaunching.

The relaunch command is the supervisor's command, not the observer's `launch_argv`, with the
checkpoint argument, the params and the restart's seed replaced and `restart_drop_args` removed;
`RL_GAMES_PBT_RESTART` and restart.yaml's `environ` (the wandb run) are set, so the wandb run
continues across restarts. Launch-only arguments must be listed in `restart_drop_args`: an
integration's own filtering of `launch_argv` doesn't apply. A seed the integration appended to
`launch_argv` still works, because restart.yaml's seed is derived from it. Under torchrun every
requested restart prints a `ChildFailedError` summary with `exitcode: 75`, and torchrun exits 1;
this is expected. Run one supervisor per member, on rank 0's host, while no other process of the
member runs, and keep torchrun's `--max-restarts` at 0. A member relaunched after its population
finished ([Stopping a population](#stopping-a-population)) stops at the end of its first epoch; the
supervisor doesn't read `finished.yaml`. It holds about 0.5 GB of host memory for the member's life.

### The restart command

The restart runs the launch command (`launch_argv`), or without it a command rebuilt from
`sys.argv` (below), with:

- the script path made absolute when it exists relative to the launch directory;
- every `checkpoint_arg` replaced by `<checkpoint_arg>=<member dir>/restart.pth`;
- every argument of `restart_drop_args` (`{name: nargs}`) removed, as `checkpoint_arg` is: nargs 0
  is a switch, N takes N values, `'?'` one optional value (the next argument unless it starts with
  `-` or contains `=`); `name=value` is always one argument. E.g. `{'--reset-env-state': 0}` for a
  warm-start switch that must not act on `restart.pth`;
- every mutable parameter's `key=value` removed, and all of them appended with their new values,
  changed or not;
- with `reseed_on_restart`, the value of `seed_arg` replaced by a seed derived from it, the member
  and the restart count, when the command has it. The next restart derives from that seed; -1
  stays -1;
- inside a Hydra job that runs in its run dir, `hydra.run.dir` pinned (below).

Without `launch_argv` the command is `sys.argv` plus those flags of `args_cli` whose name `sys.argv`
lacks: task, seed, num_envs, headless, wandb (`--track` with its entity, project and name),
rendering and `--distributed`. The user's arguments are never removed, and the command doesn't grow
across restarts; the first restart may change its length once (`--seed 42` becomes
`--seed=<derived>`, video length and interval are added). The seed is `args_cli.seed` when set,
reseeded as above. Otherwise, with `reseed_on_restart`, it is a seed derived from `params['seed']`,
never that seed itself, since scripts offset it; there is no `--seed` when `params['seed']` is None
or -1, or with `reseed_on_restart` off, and the child seeds as the launch did. A script that
rewrote `sys.argv` (Isaac Lab's train.py keeps only the Hydra overrides) loses every other launch
flag, e.g. `--max_iterations`, `--device`, `--agent`. Rank 0 prints a NOTICE at init when
`sys.argv` is no longer the tail of `sys.orig_argv` (the script rewrote it, or it runs as `python
-m`). Pass `launch_argv` from every script.

**Launch directory.** The restart runs from the launch directory: Hydra's original cwd inside a
Hydra job, else the cwd when the observer was built. With Hydra 1.1 job semantics (`version_base`
omitted or `'1.1'`, or `hydra.job.chdir=True`) the job runs inside its run dir. The restart then
drops any `hydra.run.dir` override and appends `hydra.run.dir=<that run dir>`, single-quoted when
the path needs it: the child reuses the run dir instead of nesting a new one, and a relative
`train_dir` keeps its workspace. With `version_base` 1.2 or later (Isaac Lab uses `'1.3'`) none
of this is needed; prefer it, or `hydra.job.chdir=False`.

**`python -m` entry points.** Pass `launch_argv=['-m', 'pkg.module', *sys.argv[1:]]`: the restart
then runs `python -m pkg.module`, or `torch.distributed.run ... -m pkg.module` for a multi-GPU
member. With `launch_argv=list(sys.argv)` the module's file would run as a plain script, and
relative imports fail. Interpreter options (`-u`, `-O`, `-X`, `-W`) are not kept; use environment
variables such as `PYTHONUNBUFFERED`.

**Launcher.** An empty `pbt.launcher` runs `sys.executable`. Otherwise it is resolved at init the
way `os.execv` will see it, plus PATH: an existing file relative to the launch directory becomes
its absolute path and must be executable (a cwd-relative `python.sh` works); else a command on PATH
(`launcher: python3`); else `ValueError`. Isaac Sim workflows use their wrapper:

```yaml
pbt:
  launcher: /path/to/_isaac_sim/python.sh
```

**Environment.** The child inherits the environment, plus `RL_GAMES_PBT_RESTART` (the payload of
`restart_info()`) and the wandb variables below. PATH, PYTHONPATH, LD_LIBRARY_PATH and
OMNI_USD_RESOLVER_MDL_BUILTIN_PATHS are deduplicated, keeping first occurrences and the first empty
entry (the current directory).

**Logs.** Before the re-exec the member prints `Policy N: Restarting self with args [...] in
<launch dir>` and the environment's size: variable count, bytes, the five largest variables' names
and lengths, and SC_ARG_MAX, never values. stdout and stderr are flushed before `execv` and before
the other ranks exit, so block-buffered logs keep their last lines.

### What a restart keeps

| | After a restart | After an in-process transfer |
|---|---|---|
| weights, optimizer, normalizers, central value net, fp16 loss scale | the source checkpoint's: the donor's, or the member's own for a self-mutation | the donor's: every rank loads `restart.pth` itself, compiled models too |
| env state (`set_env_state`) | the source checkpoint's, saved by its rank 0 before that epoch's update; every rank gets it | `restart.pth`'s, passed to `set_env_state` on every rank mid-run; then the envs reset |
| frame and epoch | the member's frame and last completed epoch at the decision; the first epoch is that epoch + 1, the decision epoch played again | the member's own: no epoch is played again, and the decision epoch counts toward `max_epochs` |
| `learning_rate`, `entropy_coef` | the restart command's values, by the restore rule below (adaptive: the source's adapted LR moved by this restart's mutation) | the same values: `set_param` sets the new ones, then the restore rule applies |
| other config values and `weight_decay` | the restart command's | set by `set_param` |
| sigma of a fixed-sigma policy | the checkpoint's: the command's `--sigma` is not applied (fresh launches and plain resumes apply it) | the checkpoint's |
| best-reward watermark | with a fixed `full_experiment_name` the member's own, so `nn/<name>.pth` is only replaced by a policy better than the member's best; else the source's, in a new run directory | the member's own |
| `pbt_history` | the source's plus one entry `{policy_idx, source_policy, frame, objective, source_objective}` | the same |
| seed | derived per restart when the command has `seed_arg` ([Seeds](#seeds)) | the process's random streams continue |
| run directory | the same with a fixed `full_experiment_name`, else a new timestamped one | the same |
| wandb run | the same after a clean finish, else a new one ([wandb](#wandb)) | the same |
| RNN states, episode statistics | reset, as on any resume | reset, with the episodes in progress |
| `restart_count` | + 1 | + 1 |
| grace window | from the process start | from the load |

Workspace `.pth` files, `best/` copies and `restart.pth` store the last completed epoch
(`epoch_num - 1`): the PBT save point is after the epoch counter's increment and before that
epoch's update. So `max_epochs` counts every trained epoch across restarts. The learner's own
checkpoints keep `pbt_history` across its saves and carry the key only when it is non-empty.

Env state is rank 0's: a checkpoint holds rank 0's `get_env_state()`, and every rank's
`set_env_state` receives it. State that differs per rank is the env's job.

### Hyperparameters on restore

This rule holds for every A2C restore: PBT restarts, restarts by other PBT observers that pass
mutated values only on the command line (Isaac Lab's `isaaclab_rl`, IsaacGymEnvs ports), and plain
resumes. The config, on a restart the restart command, is the source of truth for hyperparameters.
Checkpoints store their run's configured `learning_rate` and `entropy_coef` as `config_hparams`.
The checkpoint contributes only runtime state, as it is while the config value equals the stored
one; under `adaptive` or `linear` a changed value rescales it by config/stored (a stored 0 takes the
config value):

| `lr_schedule` | learning rate | `entropy_coef` |
|---|---|---|
| `adaptive` | the checkpoint's adapted LR; if `learning_rate` changed, times config/stored, clamped to `[min_lr, max_lr]` | the config's |
| `linear` | the checkpoint's scheduled LR; if `learning_rate` changed, times config/stored | with `schedule_entropy` the checkpoint's scheduled value, times config/stored if `entropy_coef` changed; else the config's |
| identity / None | the config's | the config's |

- Under `adaptive`, `max_lr` caps `learning_rate` mutations. The clamp applies only when
  `learning_rate` changed, so an unchanged resume continues exactly.
- `weight_decay` always comes from the config, in the actor's and the central value net's
  optimizers, and is written to every param group: an optimizer with a weight decay of its own in
  some groups loses it on a restore.
- When a restore leaves a `learning_rate`, `entropy_coef` or `weight_decay` other than the
  checkpoint's, rank 0 prints one line with each such value, from the checkpoint's to the new one:
  `restore: the config changes the checkpoint's learning_rate 0.0002 -> 0.0003, entropy_coef 0.004
  -> 0.008`. An unchanged resume prints nothing. The line names the learner's values only: an
  edited `learning_rate` or `weight_decay` in `central_value_config` is applied without a line.
- The central value net's epoch and frame follow the restored learner epoch (it trains once per
  learner epoch; checkpoints don't store them), and its LR is its schedule's value at that epoch
  from its configured `learning_rate` (identity: the config value). A load with `set_epoch=False`,
  as in the in-process transfer, keeps its own counters and LR. So does a checkpoint without a
  central value network that is restored into an agent with one: the net is untrained, its
  counters stay 0 and its schedule starts from the beginning.
- A checkpoint without `config_hparams` keeps its saved LR under `adaptive` and `linear`, and its
  saved entropy under a linear entropy schedule, also when the config value was edited, and the
  restore prints no line for it. Development versions between 1.6.5 and 2.0.0 wrote such
  checkpoints. A 1.6.5 checkpoint saved neither value and takes the config's.
- The rule reads the configured `lr_schedule`, so every rank of a multi-GPU member restores the same
  values (only rank 0 runs the scheduler).

`restart.pth` stores the restart's pre-mutation values of the mutable `learning_rate` and
`entropy_coef` (the base the new values were mutated from: the member's own or the donor's) as
`config_hparams`. Under `adaptive` the restarted member therefore continues from the source's
adapted LR (the donor's, or its own for a self-mutation) times this restart's mutation factor,
clamped to `[min_lr, max_lr]`; unchanged (factor 1) when `learning_rate` was not mutated. It is
not reset to a nominal value, nor scaled by the ratio of two members' configured LRs. Mutating
`learning_rate` under `adaptive` only perturbs the inherited walk; `kl_threshold` changes the
schedule.

### restart_info() and restart.yaml

`rl_games.common.pbt.restart_info()` returns None for a fresh launch or a plain resume (also a
relaunch from `restart.pth` by hand), else a dict:

| Key | |
|---|---|
| `schema` | 1 |
| `kind` | `"transfer"` (restarted from another member's checkpoint), `"self_mutation"` (from its own, with mutated values) or `"resume"` (a member that died, relaunched from its newest checkpoint by `member_resume`) |
| `policy_idx`, `source_policy` | the member, and the member whose checkpoint it restarted from |
| `restart_count` | the member's restarts, this one included: 1 at its first; a resume carries it over |
| `iteration`, `frame` | of the decision; of the checkpoint for a resume |
| `checkpoint` | the member's `restart.pth`, or the resumed checkpoint; absolute |
| `mutated` | the params that differ from the source's (`{}` for a resume) |
| `experiment_name` | the run name the previous process wrote into |
| `time` | the decision's wall clock (`time.time()`); not for a resume |
| `frame_reached` | the member's frame at its re-exec or exit, the decision epoch's rollout included; only on the restart itself |
| `attempt` | only on a relaunch by `member_resume`: 2 for the first |

Integrations branch on `kind`, not on `is not None`: a self-mutation or a resume keeps the member's
weights and env state, and later versions may add kinds. Environments can read it in
`set_env_state`, e.g. to inherit or keep curriculum state. A payload from an older rl_games has no
`schema`, `experiment_name`, `time` or `frame_reached`; `kind` is then set from `source_policy ==
policy_idx`. The payload is parsed once per process, and the variable is then removed from the
environment. After an in-process transfer it is that transfer's payload (kind `transfer`, no
`frame_reached` or `attempt`), on every rank, already when `set_env_state` is called, which a reset
follows, as at a restarted process's start. rl_games marks the restart on every rank
(`config['pbt_restart']`, so the runner keeps the checkpoint's sigma) and continues its restart
count. A restarted process notices on rank 0 when its experiment name differs from the payload's:
a train script that timestamps the name (Isaac Lab's train.py) splits the member's summaries and
`nn/` checkpoints across run directories.

`<workspace>/<idx:03d>/restart.yaml`, next to `restart.pth`, records the last restart decision.
Rank 0 writes it at the decision, after `restart.pth` (temp file and rename). It holds the
payload's keys but `frame_reached`, plus `epoch` (the last completed one, as in `restart.pth`),
`params` (every new value), `seed` (what the command passes as `seed_arg`: -1 when random per
launch, null when the command keeps its own seed), `seed_arg`, `checkpoint_arg`,
`restart_drop_args`, `forced` under `force_outcome`, and `attempt` after a relaunch by
`member_resume`. Under `restart_mode: exit` the member then adds `frame_reached` and `environ` (the
wandb variables an exec'd restart inherits). `checkpoint` is the writer's absolute path; on another
mount use `<member dir>/restart.pth`. No record is written when nothing restarts: a no-op or
in-process self-mutation, the end-of-run guard, a failed `restart.pth`. `member_resume` and the
supervisor read it; a process that is not a PBT restart deletes it at its first epoch when it
records a decision above that process's iteration; workspace loaders and cleanup ignore it.

### Resuming a member that died

`pbt_utils.member_resume(workspace_dir, policy_idx)` returns what a relaunch of a member whose
processes are gone starts from, and `python -m rl_games.common.pbt.member_resume --workspace
<train_dir>/<workspace> --policy-idx N [--format json|shell] [--checkpoint-arg NAME]` prints it. A
launcher appends it to the member's command:

```bash
set -- <member command>
eval "$(python -m rl_games.common.pbt.member_resume --workspace <train_dir>/<workspace> \
    --policy-idx N --format shell)"
exec "$@"
```

- A restart whose process never saved (`restart.yaml`'s iteration at or above the newest numbered
  yaml's) is retried with the same kind and values: `restart.pth`, the record's params and seed,
  and its payload with `attempt`.
- Otherwise the member resumes from its newest numbered checkpoint with its yaml's params, as kind
  `resume`.
- The restart count carries over, so later restarts derive seeds no earlier one used.
- `attempt` is written back into `restart.yaml`: call it once per relaunch, and only while none of
  the member's processes runs.
- Paths are this host's. The CLI prints nothing (shell) or null (json) when there is nothing to
  resume, and the launch then starts fresh. `--checkpoint-arg` overrides the `checkpoint_arg` the
  member recorded (default `--checkpoint`). The shell format exports the payload and a retried
  restart's `environ`, and appends the arguments (argparse options and Hydra overrides take the
  last value), so it can't remove `restart_drop_args`; the supervisor does.

The payload takes the member over from its dead owner ([Owner records](#owner-records)). A resume
by hand without a payload, from a checkpoint of the same member, continues its restart count too,
but must pass the member's current values as `key=value` overrides (the `params` of `<it>.yaml` for
`<it>.pth`, of `restart.yaml` for `restart.pth`): the restore takes hyperparameters from the config
([Hyperparameters on restore](#hyperparameters-on-restore)), and the member would silently train
with its launch values again. It must also leave out `--sigma`, which the runner would apply to the
trained policy.

### wandb

The restart acts on the open run (`wandb.run`), not on `--track`; without an open run there is
nothing to do. It sets `WANDB_RUN_ID` to the run's id, `WANDB_RESUME=allow` and
`WANDB_INIT_TIMEOUT=300` where unset, and waits up to `pbt.wandb_finish_timeout` seconds (default
120) for `run.finish()`:

- after a clean finish the restarted process resumes the same run through the inherited wandb
  service;
- if `finish()` times out or raises, the member restarts anyway. `WANDB_SERVICE` is removed from
  the child's environment (the child would hang in `wandb.init` or get "run ID ... is in use"),
  `WANDB_RESUME` is forced to `allow`, and the child logs to a new run
  `<run id>-r<restart count>`; an earlier `-r<n>` suffix is replaced. The old wandb-core may go on
  uploading the old run: one stale service per timed-out restart, until the member exits.

Under `restart_mode: exit` these variables go into `restart.yaml`'s `environ`, which the supervisor
sets for the relaunch. The train script still calls `wandb.init` itself in the child.

## Multi-GPU members

- A member is one torchrun job on one node: `LOCAL_WORLD_SIZE` must equal `WORLD_SIZE`
  (`ValueError` at init). Its `args_cli` needs `distributed=True`, also with `launch_argv`.
  Otherwise rank 0's PBT decisions are not broadcast: the observer warns at init when
  `WORLD_SIZE > 1`, and the ranks diverge at the first restart.
- Rank 0 saves, loads and decides. Every step the ranks all-reduce their objective windows once.
  At each PBT iteration rank 0 broadcasts one float64 tensor `[action, n, values...]`, 2 + the
  number of mutable params long (action 0 keeps training, 1 restarts, 2 applies a self-mutation in
  process, 3 loads a transfer in process), and for an in-process transfer its payload. On a restart
  every rank restores `restart.pth`; on an in-process transfer every rank loads it from the member's
  directory.
- An exec restart re-executes the member from rank 0 as `python -m torch.distributed.run
  --standalone --nnodes=1 --nproc_per_node=WORLD_SIZE <script args>`, and the other ranks exit.
  torchrun binds a free port itself. Flags of the original torchrun command (`--master_port`,
  `--rdzv-*`, `--log-dir`, `--redirects`, `--tee`, `--max-restarts`, ...) are not passed on, and
  `args_cli.master_port` is ignored. The new ranks inherit rank 0's environment and CPU affinity:
  give a member's ranks one `CUDA_VISIBLE_DEVICES` that lists all its GPUs, not one GPU per rank
  (`srun --gpus-per-task`, torchrun's `--virtual-local-rank`).
- Each exec restart nests a launcher level: the old rank-0 process becomes a torchrun agent that
  stays until the member exits, with about 0.3 GB of host memory. Under `restart_mode: exit` the
  supervisor runs the original command again instead, with all its flags, and nothing nests.
- Keep the outer torchrun at `--max-restarts=0` (its default). With more, a crash in a later
  generation makes the outer agent rerun the original command: a duplicate member, started from its
  launch arguments.
- Stop a member by signalling its whole process tree: after an exec restart, the outer agent's
  SIGKILL escalation no longer reaches the inner workers.

## Seeds

- `rl_games.common.pbt.member_seed(seed, policy_idx, stride=1_000_000)` returns
  `seed + policy_idx * stride`; -1 and None come back unchanged. Members launched with one seed
  start as copies (weights, env and sampling streams), so the train script applies it before
  seeding; rl_games doesn't, and there is no config key. Apply it to the seed the run will use,
  `params['seed'] = member_seed(seed, policy_idx)`: a None seed leaves the Runner's
  `int(time.time())`, and members started in the same second start as copies.
- A seed of -1 (random per launch) is a train-script convention: rl_games' Runner needs a seed of
  0 or more, or None for a time-based one (numpy rejects -1 at startup). A script that accepts -1
  must replace it with a drawn seed before it sets `params['seed']`, as Isaac Lab's train.py does.
  `member_seed`, the restart's derived seed and `restart.yaml` pass -1 on unchanged.
- With `multi_gpu`, rl_games adds the global rank to `params.seed` itself. Scripts that add it as
  well (Isaac Lab) get learner seed + 2 * rank and env seed + rank, so within one member rank r's
  learner seed equals rank 2r's env seed. Across members the stride must exceed
  2 * (GPUs per member - 1).
- With `reseed_on_restart` and `seed_arg` on the command line, each restart passes a seed derived
  from the command's seed, the member and the restart count (without `launch_argv`, from the config
  seed: [The restart command](#the-restart-command)). Without it torch, numpy and the env replay
  the launch seed's streams after every restart; rank 0 prints a NOTICE at init when `launch_argv`
  has no `seed_arg` and the config seed is set (not None or -1). For a Hydra-style override, set
  `pbt.seed_arg` to its name (e.g. `seed`).
- PBT's draws come from `random.Random('pbt-draws:{seed}:{policy_idx}:{restart_count}:{start
  progress}')`, with `seed` = `params.seed` (OS entropy for None or -1), swapped into the global
  `random` module around each iteration. The donor choice, the `leader_params_prob` coin, the
  mutation coins and factors, custom mutation functions and subclasses that replace
  `_pbt_iteration` draw from it, and the env and learner streams are untouched. Draws differ across
  members, restarts and resumes, and repeat for the same (seed, member, restart count, start).
  `initial_mutation` draws from its own generator ([How a population runs](#how-a-population-runs)).

## Workspace

```
<train_dir>/<workspace>/
  000/                        a directory per member, written only by that member
    000012.yaml, 000012.pth     a scored checkpoint per PBT iteration
    restart.pth, restart.yaml   the last restart decision
    decisions.jsonl             the outcome of every PBT iteration
    owner.yaml, exit.yaml       the process that runs the member, the end of its training
  best/
    p003_000010.yaml            a member's record of a population best
    best_p003_000010.pth        its checkpoint copy
    best.yaml                   a view of the best record
  finished.yaml               the population's end (stop_with_first)
```

A workspace yaml holds `schema` (1), `time` (the wall clock at the save), `iteration`,
`true_objective`, `frame`, `params`, `checkpoint`, `pbt_checkpoint`, `experiment_name`,
`replaceable`, `checkpoint_arg`, `restart_drop_args` when set, `restart_count`, the member's
identity (below) and `forced` under `force_outcome`. Learner checkpoints and `restart.pth` carry
the member's PBT state as `pbt` (its `policy_idx`, params, restart count and identity; in
`restart.pth` the recipient's, with its new params and next restart count). A plain checkpoint has
none.

**Cleanup.** Each member deletes its own files at or below the slowest member's iteration minus
20, except its newest yaml at or below the slowest member's iteration; a member that never
reported counts as iteration 0. Above 50 iterations it thins its older files as IsaacGymEnvs does,
never the newest 10 or the oldest: disk stays at about 50 yaml/pth pairs per member, also when a
member stops or dies. Thinning may remove that newest yaml, but never the oldest file, so a live
member any number of iterations behind still finds every peer at or below its own iteration,
though an older yaml once thinning has started. Each `.yaml` is deleted before its `.pth`.

**Files.** Workspace files are plain YAML (`yaml.safe_dump`, `yaml.safe_load`): a value plain YAML
can't hold (a numpy or torch scalar) makes the save raise, a failed iteration. A reader skips a
yaml, and takes the member's next older one, when it is not plain YAML, lacks a key, or has a key
of the wrong type (`iteration` an int; `true_objective` and `frame` finite numbers; `params` a dict
of finite numbers; `checkpoint` a string). A file deleted between the listing and the read also
falls back to the next older one, without a delay.

**Shared filesystems.** A transfer uses the `.pth` next to the listed yaml, so hosts need not mount
the workspace at the same path, and a workspace can be moved or copied; the stored absolute path
is only a fallback.

- One writer per file: a member's directory, its best records and copies, and its `restart.pth`
  are written only by that member; `decisions.jsonl` only by its rank 0 (one write per line on an
  `O_APPEND` descriptor, one file per member because `O_APPEND` is not atomic over NFS). The
  exceptions: `best.yaml`, a view that whichever member records a new best replaces atomically;
  `restart.yaml`, which `member_resume` updates while the member is down; and `finished.yaml`,
  which members finishing at once may each write (any copy is valid).
- Writes go to a temp name, then an atomic rename. Mounts without atomic rename (object-store FUSE
  such as s3fs or gcsfuse) are not supported.
- Readers list a directory first; a listed file that is gone means "try the next one", never
  "no best".
- Temp files older than 1 h are swept, which assumes the hosts' clocks agree within 1 h. Liveness
  and the owner check compare the clocks of different hosts: keep them synchronized (NTP).
- Peer checkpoints are unpickled: the workspace must be writable only by the population's user.

**Population best.** The best member records itself in `best/` when its objective beats the current
best: a checkpoint copy `best_p<idx>_<it>.pth`, then the record `p<idx>_<it>.yaml`, then the view
`best.yaml`. Each member keeps its two best records and copies.
`rl_games.common.pbt.population_best(workspace_dir)` returns the authoritative best record, or
None: a dict with `schema`, `policy_idx`, `iteration`, `frame`, `true_objective`, `params`,
`checkpoint` (the copy, on this host's mount), `source_checkpoint`, and `forced` under
`force_outcome`. `best.yaml` has the same keys, but its `checkpoint` names the writer's mount path,
and on a shared filesystem it can lag briefly. A `best.yaml` without records (older versions)
counts as a record.

### Member identity

Workspace yamls record what a member runs: `rl_games_version`, `git_commit` (when rl_games runs
from a git checkout), `code_fingerprint` (the observer's argument), `precision`
(`{mixed_precision: off|fp16|bf16, torch_compile: <setting>}`), `interval_unit` and `settings`, a
12-hex hash of the population settings: `num_policies`, `interval_steps`, `objective`,
`objective_fn`, `objective_window`, `interval_unit`, `workspace`, `rank_by_previous_iteration`,
`replace_rule` and that rule's keys (dexpbt: `replace_fraction_worst`, `replace_fraction_best`,
`replace_threshold_frac_std`, `replace_threshold_frac_absolute`, `replace_threshold_absolute`,
`leader_params_prob`; threshold: `threshold_std`, `threshold_abs`). Settings at their default don't
enter the hash, and per-member keys (`policy_idx`, `mutation`, grace windows, seeds) never do.

A peer whose `code_fingerprint`, `settings` or `interval_unit` differs is `foreign`: out of the
ranking, the donors, the dexpbt gate's count and the population best. A different
`rl_games_version`, `git_commit` or `precision` only warns. Each difference warns once per peer and
value; a field missing or null on either side is unknown and changes nothing. Editing
`interval_steps` for some members of a running population thus splits them visibly.

### Reusing a workspace

Workspace files carry no run identity: a new run in the same workspace would rank, and copy, the
earlier run's files. So a fresh launch (no checkpoint, not a PBT restart, frame 0) into a member
directory that holds numbered yamls raises `RuntimeError` at its first epoch, naming the
directory. Use a new `pbt.workspace` or `train_dir`, delete the old workspace, or set
`reuse_workspace: true`: each member then deletes its own numbered files when it starts, and
`best/` keeps the earlier records, so a new best is recorded only once it beats them. Isaac Lab's
`directory: .` puts every run of a config into `logs/rl_games/<config>/pbt_workspace`, so reruns
hit this guard.

Plain resumes (frame > 0) and PBT restarts pass; a member resumed from an older checkpoint deletes
its own files above its iteration ([Resuming a member that died](#resuming-a-member-that-died)).

## Liveness and ownership

### Liveness

A member shows a sign of life with a heartbeat in its `owner.yaml`, which its rank 0 renews at
every iteration boundary (also one that waits for its objective), or with a new workspace yaml
(its `time`). With `max_member_lag` (default 10) the deciding member judges its peers against
`max_member_lag` × its own median iteration wall time: the median of its last 20 intervals between
boundaries, carried across restarts by `owner.yaml`'s `iteration_seconds`. Until that is known no
member is stale.

- `stale`: no sign of life for longer than that window. Stale members leave the ranking, the
  donors, the std and the dexpbt gate's count, and rank 0 warns naming them.
- `waiting`: a fresh heartbeat, but the yaml read is 2 or more iterations behind and the member's
  newest yaml is older than the window: it waits for its objective, or starts up. It stays ranked
  and a donor, but is not replaceable.
- `finished`: its `exit.yaml` is newer than its heartbeat. It stays ranked, a donor and counted by
  the gate, and is never replaceable, so a half-finished population keeps replacing among its live
  members.

Members without `owner.yaml` (an older rl_games) are never stale, waiting or finished.
`max_member_lag: 0` turns off the time judgement (stale, waiting) only; finished members and the
owner check below still apply. A restart whose start-up takes longer than the window shows as stale
meanwhile; its yaml already says `replaceable: false`.

### Owner records

`<member dir>/owner.yaml` names the process that runs the member: `schema`, `host`, `boot_id`,
`pid`, `create_time` (the process start), `launch_id` (new at every process start),
`restart_count`, `started`, `heartbeat` and `iteration_seconds`. Rank 0 writes it at init and at
every iteration boundary.

A plain launch, one without a restart payload for this member, raises at observer init (on rank 0,
before any collective; torchrun stops the other ranks) when the recorded owner may still run:

- on this host (same hostname and boot id): a process other than this one runs with the recorded
  pid and start time;
- on another host, or on this one before a reboot: its heartbeat is within `max_member_lag` × its
  `iteration_seconds`, or 10 minutes when that is unknown or `max_member_lag` is 0;

unless the member's `exit.yaml` says that launch ended. `force_owner: true` skips the check. A
launch with a restart payload for the member takes it over without the check: a PBT restart, an
`eval` of `member_resume`'s shell output, a supervisor's relaunch. At every boundary rank 0 reads
`owner.yaml` again; when it names another launch, the process raises (`another process took this
member over`) before it writes anything at that boundary.

### Stopping a population

At every normal end of training (`score_to_win`, `max_epochs`, `max_frames` or `stop_fn`) rank 0
writes `<member dir>/exit.yaml` (`schema`, `reason`, `frame`, `epoch`, `time`, `launch_id`) in
`after_train`; not when training raises, at a restart, or in a process another launch took over.

With `stop_with_first: true` the population ends with its first member to finish:

- The first member to reach `max_epochs` or `max_frames` (not `score_to_win` or a `stop_fn`) writes
  `<workspace>/finished.yaml` (`schema`, `policy_idx`, `reason`, `frame`, `epoch`, `max_epochs`,
  `max_frames`, `settings`, `time`) from the `after_steps` of its last epoch, where `train()` calls
  no `stop_fn`.
- Rank 0 of every other member chains the learner's `stop_fn`; the user's `stop_fn`, set before
  `train()` or changed later, is called first. The member stops at the end of its next epoch: it
  saves `last_<name>_custom_stop_ep_<epoch>.pth`, every rank returns, and the exit reason is
  `stop_fn`.
- Once the marker exists no replacement is decided: `decisions.jsonl` gets `ending` with `limit:
  finished.yaml`, and a restart decided by a subclass's `_pbt_iteration` is dropped.
- The marker counts only with the same `max_epochs`, `max_frames` and settings hash, so members
  need the same targets. Another run's marker is ignored with one warning, and this run's first
  finisher overwrites it. A fresh launch under `reuse_workspace` removes a marker written before
  it; without `reuse_workspace` the marker stays, and a member that joins a finished population
  stops after its first epoch.

## Records and logs

### decisions.jsonl

`<member dir>/decisions.jsonl` has one JSON object per line, appended by the member's rank 0.
Every line has `schema`, `time`, `iteration`, `frame`, `objective` (null for `stale` and
`restarted`), `outcome` and, under `force_outcome`, `forced`:

| `outcome` | When | Extra keys |
|---|---|---|
| `grace` | in a grace window | |
| `ending` | near the end of the run, or the population finished | `frames_left` (`epochs_left` with `interval_unit: epochs`), `limit` |
| `not_worst` | not in the worst group, not an underperformer | `worst` |
| `too_few_reported` | the reporting gate holds | `worst`, `best`, `reported`; `reported: 0` alone when no member ranks |
| `kept` | the member's best objective of the iteration reaches the top group | `worst`, `best`, `best_in_iteration` |
| `transfer`, `self_mutation` | a replacement | `worst`, `best`, `candidate`, `lead`, `std_threshold`, `abs_threshold`, `source`, `mutated`; `in_process: true` for a transfer loaded in process |
| `no_op` | a self-mutation that changed no value | the rule's numbers |
| `in_process` | a self-mutation applied in process | the rule's numbers, `mutated` |
| `forced` | `force_outcome` names a donor that has not reported | |
| `error` | a failed save or load, or a failed `restart.pth` | `error`, and for `restart.pth` the rule's numbers |
| `stale` | an iteration that waits for its objective, once per boundary | `episodes`, `valid`, `nonfinite`, `unread`, `stale_ranks` |
| `restarted` | a restarted process's first step | `kind`, `source`, `attempt`, `seconds`, `frames_discarded` |

The threshold rule gives `lower`, `upper` and `leaders` in place of dexpbt's numbers. A subclass
that replaces `_pbt_iteration` writes no iteration lines unless it returns an outcome, but `stale`
and `restarted` lines still appear. Loaders and cleanup ignore the file.

With `rank_by_previous_iteration` the rule's lines also have `ranked_iteration`, the iteration that
was ranked, and `ranked_objective`, the member's own objective there (null without a save). The
worst and top groups, the lead and the thresholds belong to that iteration; `objective` is the
newest. A `pbt_history` entry holds the two objectives that were compared. `grace` then also covers
the iteration after the window, where the member's ranked save still says `replaceable: false`.

### TensorBoard

Rank 0 writes the `pbt/*` scalars at every iteration:

| Scalar | |
|---|---|
| `pbt/objective` | the pooled objective |
| `pbt/00_best_objective` | the best reported objective in the population |
| `pbt/rank` | this member's rank, 1 the best (ties in the iteration's order) |
| `pbt/restart_count` | the process's restart count |
| `pbt/<flattened param>` | the current value of each numeric mutable param |
| `pbt/restart_seconds` | once, at a restarted process's first step: seconds since the decision (with a supervisor, its relaunch included) |
| `pbt/frames_discarded` | once, at a restarted process's first step: the decision epoch's rollout, which it plays again |

They sit at the x of the epoch's `rewards/step` point, `(frame + curr_frames * world_size) //
num_agents` (`world_size` only under `multi_gpu`): env steps after the epoch. At a restart decision
or an in-process self-mutation the new values follow at the same x, so the plot steps to them. With
the legacy `params.config.population_based_training` switch, `IntervalSummaryWriter` rate-limits
each tag by time and can drop those new values.

### Log lines

Lines of rank 0:

| Line | Meaning |
|---|---|
| the checkpoint summary table | each member's newest checkpoint at or below this iteration, with its `Status` |
| `WARNING members [..] have not reported` | no checkpoint at or below this iteration: `num_policies` larger than the population, or a member that crashed before its first save |
| `WARNING members [..] have shown no sign of life` | stale members ([Liveness](#liveness)) |
| `WARNING member j runs with <key> ...` | an identity difference, once per peer and value ([Member identity](#member-identity)) |
| `PBT iteration N waits for ...` | the objective gate ([Objective](#objective)) |
| `restore: the config changes the checkpoint's ...` | a restore with values other than the checkpoint's ([Hyperparameters on restore](#hyperparameters-on-restore)) |
| `not among the worst [..]`, `only k of n members reported`, `best objective this iteration ... reaches the top [..]`, `not an underperformer` | no replacement |
| `replace from j: lead ...`, `underperformer` | a transfer |
| `lead of j (...) too small: mutate own parameters`, `no leaders: mutate own parameters` | a self-mutation |
| `no-op self-mutation: keep training` | a self-mutation that changed no value: no restart |
| `self-mutation applied in process`, `loaded member j's checkpoint in process` | a change applied in process ([In-process changes](#in-process-changes)) |
| `[..] can't change in the running process` | an in-process mode that restarts for these keys |
| `within the grace window`, `... no replacement this close to the end`, `... nobody is compared yet` | no decision |
| `exception ... in PBT checkpoint save/load (k/n)` | a failed iteration, counted toward `max_consecutive_errors` |
| `exception ... while preparing the restart checkpoint` | a decided restart that did not happen (e.g. the source's checkpoint was cleaned up meanwhile, or holds NaN or inf): the member keeps training with its weights. It does not count toward `max_consecutive_errors`, so it can repeat at every iteration |

## Config reference

| Key | Default | Type, range | Meaning |
|---|---|---|---|
| `enabled` | `false` | bool | Read by train scripts to decide whether to attach the observer. The observer runs PBT whenever it is attached, and rank 0 warns when this is false. |
| `policy_idx` | `0` | int in [0, num_policies) | This member's index, unique in the population. |
| `num_policies` | `8` | int >= 1 | Members in the population; dexpbt needs 3 or more. |
| `directory` | `""` | str | Not read by the observer. Isaac Lab-style train scripts put their log root under it. |
| `workspace` | `pbt_workspace` | str | The workspace is `<train_dir>/<workspace>`, the same for every member. |
| `objective` | `""` | str, required unless `objective_fn` | Dotted address of the objective in the env infos ([Objective](#objective)). |
| `objective_window` | `0` | int >= 0 | 0: each env's latest finished episode (DexPBT); N: the latest N finished episodes per rank. |
| `interval_steps` | `100000` | int > 0 | Frames, or epochs with `interval_unit`, between PBT iterations. |
| `start_after` | `0` | int >= 0 | Frames (or epochs) after each process start, or a change applied in process, before the member can be replaced; also part of the end-of-run margin. |
| `initial_delay` | `0` | int >= 0 | Frames (or epochs) from the start of training before the member can be replaced. |
| `replace_rule` | `""` | `""`, `dexpbt`, `threshold` | Empty: `threshold` when `threshold_std` or `threshold_abs` is set, else `dexpbt`. |
| `replace_fraction_worst` | `0.125` | float in (0, 1] | dexpbt: the worst group is the last `ceil(fraction * num_policies)` replaceable members. |
| `replace_fraction_best` | `0.3` | float in (0, 1] | dexpbt: donors come from the best `ceil(fraction * num_policies)` reported members. |
| `replace_threshold_frac_std` | `0.5` | float >= 0 | dexpbt: a transfer needs a lead of more than this many population stds (worst 20% left out). |
| `replace_threshold_frac_absolute` | `0.05` | float >= 0 | dexpbt: and a lead of more than this fraction of the donor's absolute objective. |
| `leader_params_prob` | `0.5` | float in [0, 1] | dexpbt: probability of mutating the donor's values rather than the member's own. |
| `threshold_std` | `null` | float or null | threshold: the std margin; null means 0.10. |
| `threshold_abs` | `null` | float or null | threshold: the absolute margin; null means 0.05. |
| `mutation_rate` | `0.25` | float in [0, 1] | Probability that a replacement mutates each key. |
| `change_range` | `[1.1, 2.0]` | two finite numbers > 0, either order | Factor range of `mutate_float`, `mutate_float_min_1` and `mutate_eps_clip`. |
| `mutation` | `{}` | non-empty map | Flattened param name to mutation function ([Mutation functions](#mutation-functions)). |
| `launcher` | `""` | path or command | Executable a restart runs; empty: `sys.executable` ([The restart command](#the-restart-command)). |
| `checkpoint_arg` | `--checkpoint` | str | The train script's checkpoint argument; a restart passes `<name>=<restart.pth>`. |
| `reseed_on_restart` | `true` | bool | Replace the value of `seed_arg` on each restart's command with a derived seed ([Seeds](#seeds)). |
| `seed_arg` | `--seed` | str | The train script's seed argument (`seed` for a Hydra override). |
| `max_consecutive_errors` | `5` | int >= 1 | Raise after this many failed checkpoint save/load iterations in a row, or boundaries in a row with a failed rank ([Objective](#objective)). |
| `wandb_finish_timeout` | `120.0` | float, finite, >= 0 | Seconds a restart waits for wandb's `run.finish()` ([wandb](#wandb)). |
| `reuse_workspace` | `false` | bool | Let a fresh launch start over a member directory that holds an earlier run's files ([Reusing a workspace](#reusing-a-workspace)). |
| `replace_threshold_absolute` | `0.0` | float >= 0 | dexpbt: when > 0, the lead a transfer needs in objective units, in place of `replace_threshold_frac_absolute`'s fraction ([dexpbt](#dexpbt)). |
| `mutation_bounds` | `{}` | map of mutation key to `[lo, hi]` | Every replacement clamps the new values into these bounds; an integer param into the integers inside ([Both rules](#both-rules)). |
| `force_outcome` | `""` | `""`, `self`, `best`, `donor:<idx>` | Qualification only: every iteration outside the grace windows and the end-of-run margin restarts from this source, whatever the rule says ([Testing](#testing-and-release-qualification)). |
| `initial_mutation` | `false` | bool | A fresh member mutates its `agent.params.config` values once at init ([How a population runs](#how-a-population-runs)). |
| `restart_drop_args` | `{}` | map of argument name to nargs (int >= 0 or `?`) | Launch-only arguments every restart removes from the command ([The restart command](#the-restart-command)). |
| `self_mutation` | `restart` | `restart`, `in_process` | `in_process`: a self-mutation sets its values on the running learner, on every rank, when `set_param` takes every changed key; else it restarts ([In-process changes](#in-process-changes)). |
| `transfer` | `restart` | `restart`, `in_process` | `in_process`: every rank loads a transfer's restart.pth into the running learner at the start of the next epoch, when `set_param` takes every changed key; else it restarts. |
| `max_member_lag` | `10` | int >= 0 | A member without a heartbeat or a new yaml for this many of the deciding member's iteration times is stale and left out; 0: no member is judged by time ([Liveness](#liveness)). |
| `force_owner` | `false` | bool | Start even when the member's `owner.yaml` names a process that may still run it ([Owner records](#owner-records)). |
| `stop_with_first` | `false` | bool | The first member to reach `max_epochs` or `max_frames` writes `finished.yaml`; the others stop at the end of their next epoch ([Stopping a population](#stopping-a-population)). |
| `objective_fn` | `""` | `pkg.module:function` | A function that computes the objective in place of the `objective` lookup, which may then be empty ([Objective](#objective)). |
| `interval_unit` | `frames` | `frames`, `epochs` | What `interval_steps`, `start_after` and `initial_delay` count: frames, or the learner's completed epochs ([How a population runs](#how-a-population-runs)). |
| `restart_mode` | `exec` | `exec`, `exit` | `exit`: a restart ends the member (status 75) for its supervisor to run its command again; `exec` re-executes it in place ([Restart modes](#restart-modes)). |
| `rank_by_previous_iteration` | `false` | bool | Rank the saves of the iteration before the deciding one. They are normally complete, so every member sees the same worst group, whoever arrives first ([Ranking the previous iteration](#ranking-the-previous-iteration)). |

Integer keys accept ints, whole floats (Hydra and OmegaConf turn `2e7` into a float) and numeric
strings (PyYAML and Isaac Lab's `yaml.full_load` turn `2e7` and `1e-3` into strings; `20_000_000`
works too). Float keys accept numbers and numeric strings. For both, bool, None (except the two
thresholds), NaN and non-numeric strings raise `ValueError` naming `pbt.<key>`, as do fractions
for integer keys, at init and on every rank.

Unknown keys raise `ValueError`, listing every unknown key, with the key it likely means when one
is close. IsaacGymEnvs' `change_min` and `change_max` point to `change_range`, and `dbg_mode` to
`force_outcome`.

`rl_games.common.pbt.validate(params, extra_params=None, launcher_cwd=None, *, objective_fn=None)`
returns `(PbtCfg, mutable params)`. It touches no env and no tensors, so a train script calls it
before building the env; the observer calls it on every rank. It checks:

- the config, a non-empty `mutation`, and the objective: `objective`, or `pbt.objective_fn`, which
  it imports, or the `objective_fn` argument (not both);
- that every mutation key resolves in the flattened `{'agent': params}` or in `extra_params`;
- the function names;
- the mutation values, which come back as plain Python numbers in config order: numpy scalars,
  0-d tensors and numeric strings are converted; bool, None, containers, NaN, inf and non-numeric
  strings raise naming the key;
- the integer keys ([Mutation functions](#mutation-functions)) and their `mutation_bounds`;
- the launcher.

It prints a WARNING when `kl_threshold` is mutated without `lr_schedule: adaptive` (it has no
effect) or a configured value lies outside its `mutation_bounds`, and a note when `learning_rate`
is mutated under `adaptive`: a mutation only moves the LR the KL-driven schedule restarts from.

At init rank 0 also prints the resolved rule and its margins when `replace_rule` is unset; a
warning for keys of the inactive rule (`threshold_*` under dexpbt; `replace_fraction_*`,
`replace_threshold_*` and `leader_params_prob` under threshold); the dexpbt warning for
`num_policies <= 2`; the warning for `enabled: false`; and a note for
`params.config.population_based_training` ([Porting](#porting-from-isaacgymenvs-and-isaac-lab)).

## Mutation functions

| Function | New value |
|---|---|
| `mutate_float` | multiplied or divided (even odds) by a factor drawn uniformly from `change_range` |
| `mutate_float_min_1` | `mutate_float`, floored at 1.0 |
| `mutate_eps_clip` | `mutate_float`, clamped to [0.01, 0.3] |
| `mutate_mini_epochs` | +1 or -1, clamped to [1, 8]; the value must be an integer |
| `mutate_discount` | 1 - x mutated by a factor in [1.1, 1.2], ignoring `change_range`: for gamma-like values near 1 |

A replacement mutates each key with probability `mutation_rate`. A value of 0 never changes under
`mutate_float`, nor 1.0 under `mutate_discount`.

Integer settings are recognised by the last component of their key, so
`central_value_config.<key>` is covered too:

- `mini_epochs` and `mini_epochs_num` need `mutate_mini_epochs` or a custom function;
- `horizon_length`, `minibatch_size`, `minibatch_size_per_env`, `seq_length` and `num_actors` need
  a custom function. No built-in keeps them valid: `mutate_mini_epochs` clamps to [1, 8], the
  others return floats.

Integer values of float settings (e.g. `critic_coef: 4` with `mutate_float`) are fine.

Custom functions are added to `rl_games.common.pbt.mutation.MUTATION_FUNCS` before the observer or
`validate()` runs, in every process, e.g. when the train script is imported (restarts run it
again). They are called as `fn(value, change_min=..., change_max=...)` and should draw from
`random`, which holds the member's private stream then. They may return numpy or torch scalars:
the workspace, the restart command and its payload get plain Python numbers.

## Extending the observer

**Observer hooks.** `AlgoObserver` has two hooks for PPO agents (SAC calls neither), no-ops by
default, which `rl_games.common.pbt.MultiObserver` forwards:

- `before_steps()`: on every rank at the start of every training epoch (`epoch_num` already counts
  it), before the rollout, `vec_env.set_train_info` and `set_eval`'s periodic env reset. The PBT
  observer loads a pending in-process transfer there.
- `after_train(reason)`: on every rank right before `train()` returns normally, with `reason` one
  of `score_to_win`, `max_epochs`, `max_frames`, `stop_fn`
  (`rl_games.common.a2c_common.EXIT_REASONS`), the first that holds in that order: rank 0's
  decision, sent in the loop's per-epoch broadcast. Not called when training raises, or when a
  process re-executes or exits for a PBT restart. The PBT observer writes `exit.yaml` there.

Isaac Lab's `isaaclab_rl` `MultiObserver` is an older copy that inherits both as silent no-ops:
exit records and in-process transfers need rl_games' `MultiObserver`.

**Learner interface.** What the observer needs from a learner, beyond its counters and its writer,
is declared on `rl_games.interfaces.base_algorithm.BaseAlgorithm`:

- `check_pbt_support()`: called at `after_init`. The default raises `NotImplementedError` naming
  the algorithm; PPO returns, SAC inherits the default.
- `load_state_in_process(state)`: loads another member's checkpoint into the running learner for
  an in-process transfer and starts its envs, episodes and RNN states over. The default raises.
- `SET_PARAMS`, the keys `set_param` takes (below; empty by default), and `pbt_state` and
  `pbt_history`, which the learner's checkpoints carry.

The observer runs the check for learners built on `BaseAlgorithm`.

**set_param.** `algo.set_param(name, value)` changes a running learner's hyperparameter with its
config key's meaning and updates the config too, so the next checkpoint's `config_hparams` holds
the new `learning_rate` and `entropy_coef`. The in-process modes build on it.

- Keys (`A2CBase.SET_PARAMS`): `learning_rate`, `entropy_coef`, `weight_decay`, `kl_threshold`,
  `mini_epochs` (also as `mini_epochs_num`), `grad_norm`, `critic_coef`, `bounds_loss_coef`,
  `gamma`, `tau`, `e_clip`. Other keys raise `NotImplementedError` naming the key.
- Call it on every rank with the same value. It runs no collective: ranks that step with different
  values desynchronize the DDP replicas for good, and a different `mini_epochs` hangs them.
- `learning_rate`: under identity the LR itself; under linear the schedule's start, and the current
  LR times new/old until rank 0's next scheduler step; under adaptive the adapted LR times new/old
  within `[min_lr, max_lr]`, the restore's rule. `entropy_coef` under a linear entropy schedule
  moves the schedule's start and scales the current value by new/old. An old value of 0 takes the
  new one. `weight_decay` applies to every param group. `kl_threshold` is
  kept on every rank, and rank 0's adaptive scheduler uses it.
- `mini_epochs` is an int, every other value a float, so YAML integers such as `critic_coef: 2`
  can be set to fractions.

**Subclasses.**

- To apply a self-mutation in the running process your own way, override
  `_apply_self_mutation(self, changed: dict) -> bool`. It is called on rank 0 in `_pbt_iteration`
  for a self-mutation with changes, before anything is written for a restart; `changed` is
  `{flattened key: new value}`. Return True when the self-mutation is applied: the observer then
  takes the values as `pbt_params`, records them as for `self_mutation: in_process`
  ([In-process changes](#in-process-changes)), restarts the grace window and keeps training. The
  base returns True under `self_mutation: in_process` when `set_param` takes every changed key,
  and only then does the observer broadcast the values and set them on every rank; else it returns
  False and the member restarts. A subclass that applies the values itself returns True without
  calling `super()`: it gets no values from the base, must apply them on every rank (e.g. with its
  own broadcast after `super().after_steps()`, which every rank reaches at the same boundaries) and
  should call `self._reset_objective_window()` on every rank, so the next iteration ranks the
  member by episodes played with the new values.
- Don't replace `_pbt_iteration`: a copy misses the parts added since it was taken (a copy older
  than this version misses the replaceable marks, `restart.pth`'s base values, watermark and
  completed epoch, the no-op check, the end-of-run guard, the tie order, `mutation_bounds`,
  in-process transfers, `rank_by_previous_iteration` and the decision lines). It returns the outcome
  dict that `after_steps` appends to `decisions.jsonl`. A copy requests a restart with
  `self.restart_flag[0] = 1`, which is acted on in the same step, and compares its grace windows in
  the configured unit: `self._progress(frame)` against `self.initial_frame`, which holds the start
  in that unit (a copy that compares frames is right at the default unit). `pbt_utils.select_dexpbt`
  and `select_threshold` apply `force_outcome` for it.
- A subclass that applies values in process calls `self._set_pbt_params(new_params)`, so the
  learner's checkpoints carry them.
- Integrations that write their own `pbt/*` scalars from `_pbt_iteration` use
  `self._summary_step(frame)` for the x.

## Limitations

- PPO agents only (`a2c_continuous`, `a2c_discrete`).
- A restart re-executes the member, or ends it for its supervisor: the env is built again, and the
  train script must accept the restart's command line. Only in-process self-mutations and
  transfers of `set_param` keys avoid it.
- A member runs on one node.
- A member that stopped keeps its last checkpoint in its peers' ranking until it is stale
  (`max_member_lag`); while it ranks lowest it can hold a worst slot. A member that crashed stays
  down until it is resumed, by hand or by its supervisor
  ([Resuming a member that died](#resuming-a-member-that-died)).
- The supervisor needs POSIX (process groups, signals).
- Env state is rank 0's on every rank; per-rank env state is the env's job.
- The workspace needs a filesystem with atomic rename, writable only by the population's user.

## Porting from IsaacGymEnvs and Isaac Lab

- Mutation keys are flattened from the agent config: IsaacGymEnvs' `train.params.config.<key>`
  becomes `agent.params.config.<key>`, and the train script must accept that override name. Env
  values (`task.env.*`) go through `extra_params`, keyed by the train script's override name.
- `change_min` and `change_max` become `change_range: [min, max]`. IsaacGymEnvs' defaults differ:
  a change range of [1.1, 1.5] (rl_games: [1.1, 2.0]), `mutation_rate` 0.15, `interval_steps` 1e7,
  `start_after` 1e7, `initial_delay` 2e7. `dbg_mode` is not supported: `force_outcome` qualifies an
  integration ([Testing](#testing-and-release-qualification)).
- Set `objective`: IsaacGymEnvs read `infos['true_objective']`, or the mean reward without it.
- `initial_mutation: true` takes the place of `initial_pbt_check`; without it members start with
  their configured values ([How a population runs](#how-a-population-runs)). Give them distinct
  seeds (`member_seed`).
- The restart passes neither `+full_experiment_name` nor `++pbt_restart=True`. Give each member a
  fixed `full_experiment_name` on every launch; rl_games marks a restart itself
  ([restart_info()](#restart_info-and-restartyaml)).
- Isaac Lab's `PbtCfg` keys are a subset of rl_games': its `pbt` sections construct as they are.
  Isaac Lab has only the threshold rule. A section with `threshold_std` or `threshold_abs` and no
  `replace_rule` keeps it; set `replace_rule: dexpbt` for DexPBT's. A section that leaves the
  thresholds at Isaac Lab's defaults (neither key) runs dexpbt here, and only rank 0's init notice
  says so: set `replace_rule: threshold` to keep Isaac Lab's rule. Isaac Lab's train.py builds the
  observer without `launch_argv`, so its restarts drop launch flags
  ([The restart command](#the-restart-command)): pass `launch_argv`.
- `params.config.population_based_training` is an older, separate switch. It does not enable this
  PBT (attaching the observer does), needs `params.config.pbt_idx` (KeyError without it), adds
  `_pbt_<pbt_idx>` to the run name unless `full_experiment_name` is set, and routes summaries
  through `IntervalSummaryWriter`, which drops points. Rank 0 prints a note when it is set; remove
  it.

## Upgrading a running population

- New keys in checkpoints (`config_hparams`, `pbt_history`, `pbt`), workspace yamls (`schema`,
  `time`, `replaceable`, `restart_count`, the identity fields, ...), best records, `restart.yaml`
  and the restart payload are ignored by older readers. Yamls without `replaceable` count as
  replaceable, and without identity fields as unknown. fbc87fa's loader reads numbered files only,
  so it ignores `restart.yaml`, `decisions.jsonl`, `owner.yaml` and `exit.yaml`.
- Resumes take `weight_decay`, `entropy_coef` (except under a linear entropy schedule) and, under
  identity, the LR from the config. Under `adaptive` or `linear`, a `learning_rate` that differs
  from the checkpoint's stored one rescales the checkpoint's LR
  ([Hyperparameters on restore](#hyperparameters-on-restore)). Before, in the development versions
  after 1.6.5, a plain resume kept the checkpoint's LR and entropy. 1.6.5 itself started the
  adaptive LR over from the config's `learning_rate` and kept the checkpoint's `weight_decay`.
- A `restart.pth` written by an older parent has no base values: under `adaptive` the child scales
  the donor's walk by the ratio of its config LR to the donor's stored one, for that restart.
- `central_value_config.lr_schedule: linear` follows the learner's schedule: with `max_epochs` -1
  it runs on `max_frames`, counted like the learner's frames (every agent on every rank); before,
  it sat at `min_lr` from the first epoch. With both limits -1 it stays constant and prints a
  notice, as the learner does.
- `pbt` sections with unknown keys or invalid values raise at init.
- A section written for master #359 without `replace_rule`, `threshold_std` and `threshold_abs`
  runs the dexpbt rule (rank 0 prints the resolved rule); set `replace_rule: threshold` to keep
  the band rule.
- New settings at their defaults (`objective_fn`, `interval_unit`, ...) keep the settings hash;
  changing a population setting for some members of a running population splits it
  ([Member identity](#member-identity)).
- The loader of master #359 runs `int()` on every `*.yaml` name and fails on `restart.yaml`,
  `owner.yaml` and `exit.yaml`: don't mix #359 members with members of this version in one
  workspace.

## Testing and release qualification

**Qualifying an integration.** `force_outcome: self`, `best` or `donor:<idx>` makes the member
restart from that source at every iteration outside the grace windows and the end-of-run margin,
skipping the reporting gate, the worst group and the best-in-iteration check, so it works with 1 or
2 members. A self-mutation that changes nothing still keeps training: set `mutation_rate: 1.0` to
restart at every iteration. `donor:k` does nothing until member k reports. Every rank prints a
WARNING at init, and workspace yamls, best records, `restart.yaml` and `decisions.jsonl` lines carry
`forced: <value>`. It is not for training. `pbt_utils.select_dexpbt` and `select_threshold` apply
it, so a copy of `_pbt_iteration` that calls them does too; `pbt_utils.select_forced(force_outcome,
policy_idx, objectives, order)` is the helper.

`python -m pytest tests/test_pbt_e2e.py` runs the example's 3-member CPU population with real
restarts in CI, five ways (exec, both in-process modes, each of them alone, supervised), plus a
`member_resume` relaunch after a kill, in about 90 s. Multi-GPU members can't run in CI: before a
release, run the GPU qualification of
[examples/pbt/README.md](../examples/pbt/README.md#gpu-qualification-nccl), also with the
in-process modes and supervised:

```bash
bash examples/pbt/run_nccl_qualification.sh --self-mutation in_process --transfer in_process
bash examples/pbt/run_nccl_qualification.sh --supervise
```

With an in-process mode every rank also prints an `in_process` `PBT_MEMBER` line at the first env
step after each change, and the checker requires that the ranks agree on hashes and values (for a
self-mutation, after the update its values ran), that every rank loaded an in-process transfer's
`restart.pth` (model hash and fp16 scale), and at least 2 in-process changes
(`check_qualification.py --min-in-process`). An in-process transfer counts as a restart for
`--min-restarts`.
