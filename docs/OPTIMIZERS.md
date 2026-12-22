# Optimizers

PPO, its central value network and SAC build their optimizers through one registry,
`rl_games/algos_torch/optimizers.py`. Without the keys below each builds the Adam it built before.

## Config

A name, or a mapping with the optimizer's settings:

```yaml
config:
  optimizer: adamw
  weight_decay: 0.01        # PPO. SAC: actor_weight_decay, critic_weight_decay
```

```yaml
config:
  optimizer: {name: adam, eps: 1.0e-5}   # the epsilon of OpenAI's PPO code (baselines); the default is 1e-8
```

| Key | Used by | Default |
|---|---|---|
| `optimizer` | PPO (`a2c_continuous`, `a2c_discrete`); SAC, for the actor and the critic | `adam` |
| `central_value_config: optimizer` | PPO's central value network, which does not take the learner's | `adam` |
| `actor_optimizer`, `critic_optimizer` | SAC; each overrides `optimizer` for its network | unset |

The learning rate and the weight decay keep their own keys. SAC's temperature always uses Adam without decay. An
unknown name or setting, or a value the optimizer refuses, stops the run at start.

An `sgd` step is the rate times the gradient: with `grad_norm: 1` it moves the whole network by at most the rate (ten
times that with `momentum: 0.9`), where an Adam step moves every weight by about the rate. So `sgd` needs a much larger
rate than `adam`. `lr_schedule: adaptive` raises no rate above `max_lr` (1e-3 by default, an Adam value): its first raise
cuts an `sgd` rate of 0.03 to that. Set `max_lr` above `learning_rate`; rank 0 warns when it is not.

## Built in

| Name | Optimizer | Settings | Weight decay |
|---|---|---|---|
| `adam` | `torch.optim.Adam`, fused | `betas`, `eps`, `fused` | an L2 term added to the gradient |
| `adamw` | `torch.optim.AdamW`, fused | `betas`, `eps`, `fused` | decoupled from the gradient |
| `nadam` | `torch.optim.NAdam` | `betas`, `eps`, `momentum_decay`, `decoupled_weight_decay` | an L2 term; decoupled with `decoupled_weight_decay: true` |
| `radam` | `torch.optim.RAdam` | `betas`, `eps`, `decoupled_weight_decay` | an L2 term; decoupled with `decoupled_weight_decay: true` |
| `sgd` | `torch.optim.SGD` | `momentum`, `dampening`, `nesterov` | an L2 term |

PPO's `eps` of 1e-8, SAC's `actor_betas` and `critic_betas` and torch's fused implementation reach every optimizer
that takes them. A setting in the mapping overrides them. `sgd` has no `fused`: after a first step that the gradient
scaler skipped, torch's fused SGD goes on with momentum buffers that nothing was written to
([pytorch#201615](https://github.com/pytorch/pytorch/issues/201615)).

## Param groups and weight decay

- Tensors with two or more dimensions decay. Biases and normalization gains do not: they are a second param group,
  marked `no_decay`, which a restore, `set_param('weight_decay', ...)` and an in-process PBT transfer leave at 0.
- The default `adam` keeps the layout it had: one group. Under PPO every parameter in it decays, biases included.
  SAC's `adam` has the two groups when a weight decay is set.
- A layer can keep parameters of its own out of the decay with a class attribute: `no_weight_decay = ('weight',
  'bias')` for tensors that are not weights (the gains an ensemble stacks as `(members, dim)`), `fixed_norm =
  ('weight',)` for weights that are projected back to a fixed norm after every step. On `flash_sac` this leaves the
  policy head and the window encoder as the layers that decay. A decay of 0.01 on its projected layers under `adam`
  cost reward on the `point_mass_tracking` test task: 0.83 per step against 0.92 (mean of three seeds, lower on each).
- Rank 0 prints one line for each optimizer that is not the default:
  `PPO optimizer: AdamW, weight decay 0.01 on 6 of 12 tensors (2,400 of 2,531 values)`. Where a network has nothing
  that decays, such as the `flash_sac` critic without a window encoder, it says `on 0 of 12 tensors`.

### Restoring a checkpoint

- The optimizer's settings and the weight decay are the config's, not the checkpoint's. Rank 0 prints what differs
  in one `restore:` line. The learning rate follows PPO's restore rule
  ([CONFIG_PARAMS.md](CONFIG_PARAMS.md#hyperparameters-when-a-checkpoint-is-restored)); SAC keeps the checkpoint's.
  SAC's temperature optimizer keeps the checkpoint's settings, except `fused`.
- Every parameter keeps its step count and moments when the param groups change, from `adam` to `adamw` or back.
- State of another update rule is not loaded: a checkpoint trained with `adam` and restored with `sgd` starts
  without optimizer state, and the `restore:` line says so.
- A checkpoint written by release 1.6.1 or earlier resumes on the fused Adam, with differences at rounding level.
- A checkpoint with two or more param groups (any optimizer but `adam`; SAC's `adam` with a weight decay) does not
  resume on a release without this registry. Its groups hold torch's `param_names`, `no_decay` and, when the state
  is not Adam's, `rule`. These names are part of the checkpoint format.

## Mixed precision and captured updates

Every built-in works with `mixed_precision: fp16`. SAC's `update_cuda_graph` takes the fused `adam` and `adamw`
only and stops at start with any other: a replayed update runs no host code, so an optimizer that reads the learning
rate or the gradient scaler's decision there would keep the values of the captured step.

## An optimizer by its import path

`name` can be the import path of an optimizer class, from torch or from an installed package
(`torch.optim.Adamax`, `lion_pytorch.Lion`; `package.module:Class` works too):

```yaml
config:
  optimizer: {name: torch.optim.RMSprop, alpha: 0.95}
```

- The class is called as `Class(params, lr, **settings)`. A wrong setting stops the run at start with the class's own
  message. The algorithm's own values (PPO's `eps`, SAC's betas, `fused`) do not reach it.
- Param groups, weight decay and restores work as for the built-in optimizers; its state is loaded into the same
  class only.
- `step()` must need nothing but the gradients. LBFGS, SparseAdam and the schedule-free optimizers do not work here:
  each stops with an error, at start or at the first step.

## Registering an optimizer

A registration gives an optimizer a short name, a checked list of settings and the algorithm's own values. PPO's
`adam` decays biases too; Adam under a name of its own decays the weight tensors only, and continues from a checkpoint
of the default:

```python
import torch
from rl_games.algos_torch.optimizers import register_optimizer

register_optimizer('adam_weights', torch.optim.Adam, settings=('betas', 'eps', 'fused'), rule='adam')
```

```yaml
config:
  optimizer: adam_weights
  weight_decay: 0.0001
```

- Register before the agent is created: next to `env_configurations.register` in the script that starts the runner,
  or in a module of your own that the config names, `import_modules: [my_optimizers]` under `config:`. A name that is
  already registered is replaced; names are not case sensitive.
- The factory is called as `factory(params, lr, **settings)`. `params` are param groups whose `params` are
  `(name, tensor)` pairs. A torch optimizer class is a factory as it is.
- `settings`: the names the config may set, checked at start; `eps`, `betas` and `fused` in the list also receive the
  algorithm's own values. Without a list every setting goes to the factory unchecked.
- `rule='adam'`: the optimizer keeps Adam's per-parameter state, so checkpoints move between the two. By default a
  state is loaded only into the optimizer of the same name.
