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

Every weight decay is 0 by default: `adamw` without one trains exactly as `adam` (torch's own default of 0.01 is not
used).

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

An `sgd` step is the rate times the gradient: with `truncate_grads: True` and `grad_norm: 1` it moves the whole network
by at most the rate (ten times that with `momentum: 0.9`), where an Adam step moves every weight by about the rate. So
`sgd` needs a much larger rate than `adam`. `lr_schedule: adaptive` raises no rate above `max_lr` (1e-3 by
default, an Adam value): its first raise cuts an `sgd` rate of 0.03 to that. Set `max_lr` above `learning_rate`; rank 0
warns when it is not.

## Built in

| Name | Optimizer | Settings | Weight decay |
|---|---|---|---|
| `adam` | `torch.optim.Adam`, fused | `betas`, `eps`, `fused` | an L2 term added to the gradient |
| `adamw` | `torch.optim.AdamW`, fused | `betas`, `eps`, `fused` | decoupled from the gradient |
| `nadam` | `torch.optim.NAdam` | `betas`, `eps`, `momentum_decay`, `decoupled_weight_decay` | an L2 term; decoupled with `decoupled_weight_decay: true` |
| `radam` | `torch.optim.RAdam` | `betas`, `eps`, `decoupled_weight_decay` | an L2 term; decoupled with `decoupled_weight_decay: true` |
| `sgd` | `torch.optim.SGD` | `momentum`, `dampening`, `nesterov` | an L2 term |
| `muon` | Muon on the hidden layers, an auxiliary optimizer on the rest | `momentum`, `nesterov`, `ns_steps`, `adjust_lr_fn`, `lr_scale`, `exclude`, `aux` | decoupled |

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

- The settings, the weight decay and the learning rate are the config's, not the checkpoint's, for SAC's temperature
  too. Rank 0 prints what that changes in `restore:` lines, except a new rate or decay of the central value network and
  a new rate of SAC under `cosine`.
- A learning rate that a schedule moves continues: PPO's `adaptive` and `linear` from the checkpoint's value
  ([CONFIG_PARAMS.md](CONFIG_PARAMS.md#hyperparameters-when-a-checkpoint-is-restored)), SAC's `cosine` at the
  checkpoint's update count, from the config's rate.
- Every parameter keeps its step count and moments when the param groups change, from `adam` to `adamw` or back.
- State of another update rule is not loaded: a checkpoint trained with `adam` and restored with `sgd` starts
  without optimizer state, and the `restore:` line says so.
- A checkpoint written by release 1.6.1 or earlier resumes on the fused Adam, with differences at rounding level.
- A checkpoint with two or more param groups (any optimizer but `adam`; SAC's `adam` with a weight decay) does not
  resume on a release without this registry. Its groups hold torch's `param_names`, `no_decay` and, when the state
  is not Adam's, `rule`. These names are part of the checkpoint format.

## Muon

Muon (Keller Jordan et al., [Muon: An optimizer for hidden layers in neural
networks](https://kellerjordan.github.io/posts/muon/), [reference code](https://github.com/KellerJordan/Muon))
replaces the momentum of each weight matrix by an approximation of the nearest semi-orthogonal matrix before it is
applied. Its authors use it for hidden weight matrices and keep input layers, output heads, gains and biases on
AdamW. `optimizer: muon` does the same with one optimizer object: Muon on the hidden layers, the auxiliary optimizer
`aux` on everything else. The start-up line says how many tensors each part got.

```yaml
config:
  optimizer: {name: muon, aux: {name: adamw, betas: [0.9, 0.95]}}
  weight_decay: 0.01
```

The networks say which layers are hidden:

| Network | On Muon |
|---|---|
| `actor_critic`, `resnet_actor_critic` (PPO), `soft_actor_critic` (SAC) | the linear layers of each MLP after the first; not the heads, recurrent layers and convolutions |
| `flash_sac` actor | `w1` and `w2` of the residual blocks |
| `flash_sac` critic | nothing, its weights are 3-D stacks: set `critic_optimizer: adamw` |

- A network that leaves Muon nothing, such as MLPs with one hidden layer or none, stops the run at start.
- In a network of your own, a module names its hidden layers in `hidden_weights`, for example
  `hidden_weights = ('layer1.weight', 'layer2.weight')`. What no module names goes to `aux`, also when only a part of
  the network is an MLP of this package. If no module has `hidden_weights`, Muon takes every 2-D weight.
- `exclude` replaces the choice of the networks: Muon then takes every 2-D weight whose name none of the regular
  expressions finds, and all of them with `exclude: []`. The names: `[name for name, _ in
  agent.model.named_parameters()]` (SAC: `agent.model.sac_network.actor` and `.critic`).

| Setting | Default | Meaning |
|---|---|---|
| `momentum` | `0.95` | `M <- momentum M + (1 - momentum) G` |
| `nesterov` | `true` | Orthogonalize `(1 - momentum) G + momentum M` instead of `M` |
| `ns_steps` | `5` | Newton-Schulz iterations |
| `adjust_lr_fn` | `match_rms_adamw` | Scale of the update. `match_rms_adamw` ([Muon is Scalable for LLM Training](https://arxiv.org/pdf/2502.16982)): about the size of an AdamW step, so one `learning_rate` serves both parts. `original`: the reference code's, which uses a learning rate of 0.02 |
| `lr_scale` | `1.0` | Factor on the learning rate of the Muon weights only, and so on their weight decay per step |
| `exclude` | none | Regular expressions on parameter names: the 2-D weights for `aux`, instead of what the networks say |
| `aux` | `adamw` | The auxiliary optimizer: a name or a mapping |

Limits:

- Convolution filters stay on the auxiliary optimizer (the reference code flattens them to 2-D).
- Five iterations are 15 matrix products per weight and step, 32 GFLOP for one 1,024 x 1,024 weight. They run in
  bfloat16 on a GPU that has it, as in the reference code, and in the weight's own precision elsewhere.
- On several GPUs each rank computes them itself, and no weight is copied between ranks after the start of a run. The
  ranks stay equal only where the products give the same bits: do not mix GPU models in one run.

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
  class only. What the class keeps itself, such as a step count in its param groups, continues from the checkpoint. A
  weight decay on a class without one (Rprop) stops the run at start.
- A setting that needs state the checkpoint does not hold, such as `momentum` for an RMSprop that ran without, stops a
  resumed run at its first step.
- `step()` must need nothing but the gradients. LBFGS, SparseAdam and the schedule-free optimizers do not work here:
  each stops with an error, at start or at the first step. An optimizer for 2-D weights only, such as
  `torch.optim.Muon`, needs a registration with `matrices_only=True`.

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
  or in a module of your own that the config names, `import_modules: [my_optimizers]` under `config:` (Python must find
  it: next to `runner.py`, installed, or on `PYTHONPATH`; the current folder is not searched). A name that is
  already registered is replaced; names are not case sensitive.
- The factory is called as `factory(params, lr, **settings)`. `params` are param groups whose `params` are
  `(name, tensor)` pairs. A torch optimizer class is a factory as it is. One registered as `adam` replaces the default
  and gets what that gets: a plain list of tensors, under PPO with `weight_decay`; param groups when SAC sets a decay.
- `settings`: the names the config may set, checked at start; `eps`, `betas` and `fused` in the list also receive the
  algorithm's own values. Without a list every setting goes to the factory unchecked.
- `rule='adam'`: the optimizer keeps Adam's per-parameter state, so checkpoints move between the two. By default a
  state is loaded only into the optimizer of the same name.
- `matrices_only=True`: the optimizer takes 2-D weights only. It gets `exclude` and `aux` and the hidden layers, as
  Muon does.
