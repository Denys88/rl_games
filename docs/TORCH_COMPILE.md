# torch.compile Support in RL-Games

## Overview

`torch_compile` wraps the model forwards in PyTorch's `torch.compile`. It is off by default, and it adds startup
time. In August 2026, before the normalizers were compiled with the model, PPO on MJLab's Go1 gained nothing from
it at the default network size (−0.9 to +0.1 % of total throughput) and 2–3 % at `[4096, 2048, 1024]`. SAC gained
more: 17 and 28 % in two comparisons with `reduce-overhead`, the mode that `torch_compile: true` selects for SAC.

## Configuration

Add `torch_compile` to your YAML config under `params.config`:

```yaml
# Compile (PPO: mode `default`, SAC: mode `reduce-overhead`)
torch_compile: true

# No compilation (the default)
torch_compile: false

# Specify mode as string
torch_compile: "default"         # Kernel fusion + operator optimization (what `true` selects for PPO)
torch_compile: "reduce-overhead" # Adds CUDA graph capture/replay (FF models only)
torch_compile: "max-autotune"    # Longest compilation (FF models only)

# Advanced configuration (dict format)
torch_compile:
  mode: "reduce-overhead"        # Actor/main model mode
  critic_mode: "default"         # Mode of SAC's critics or of the central value network (optional, see "Separate Actor and Critic Modes")
```

## Performance Modes

- **`default`**: Kernel fusion, operator optimization, and graph-level optimizations. Works with every model type.
- **`reduce-overhead`**: Adds CUDA graph capture/replay on top of `default`. **Not compatible with RNN/LSTM models** (see warning below).
- **`max-autotune`**: Tries many kernel variants, which takes long to compile. In PPO on Isaac Lab's Humanoid the later epochs were not faster than with `reduce-overhead`. **Not compatible with RNN/LSTM models** (see warning below).

### WARNING: RNN/LSTM Incompatibility

`reduce-overhead` and `max-autotune` modes use CUDA graphs, which are **incompatible with RNN/LSTM models**. Two issues arise:

1. **Rollout buffer corruption**: CUDA graph output tensors are graph-owned buffers that get overwritten on the next graph replay. In sequential RNN rollout loops, each timestep's outputs get corrupted by the next call.
2. **Backward pass failure**: LSTM internal allocations create tensors outside the CUDA graph memory pool, causing `RuntimeError: storage data ptrs are not allocated in pool` during `loss.backward()`.

**Use `default` mode for any config with RNN/LSTM** (including asymmetric actor-critic with LSTM central value networks). For feed-forward models, `reduce-overhead` works well.

## Compilation Overhead

The first epoch is slower, because the model is compiled then. Measured with PPO on Isaac Lab's Humanoid
(4,096 envs, RTX PRO 6000), where the first epoch takes 1.9 s without compilation and a later one 0.4 s:
- **`default`**: about 2 s longer
- **`reduce-overhead`**: about 3 s longer
- **`max-autotune`**: about 34 s longer

CUDA Graph warnings during startup are normal and can be ignored.

## When to Use Each Mode

**Should you turn it on?** For SAC yes. For PPO it helps when the network update takes a large part of the time, for
example with large networks. With a default-size network and a GPU simulator, expect little. The first epoch becomes
about 2 to 34 s longer, depending on the mode.

**Use `default` (recommended for PPO) when:**
- Training any model type (FF or RNN/LSTM)
- You want reliable performance across all configurations
- Iterating during development/tuning

**Use `reduce-overhead` when:**
- Training **feed-forward only** models (no RNN/LSTM)
- Training for moderate to long duration (100-10,000 epochs)
- Training SAC, for which `true` selects it, or you have measured that it beats `default` on your model

**Use `max-autotune` when:**
- Training **feed-forward only** models for very long runs (10,000+ epochs)
- You have measured that it beats `reduce-overhead` on your model

## Advanced Configuration

### Separate Actor and Critic Modes

`critic_mode` applies to SAC's critics and to the network of `central_value_config`, which enables asymmetric actor-critic training:

```yaml
torch_compile:
  mode: "reduce-overhead"        # Actor network
  critic_mode: "default"         # Critic network (compiles faster)
```

**When is central_value_config used?**
- **Asymmetric actor-critic**: Actor and critic see different observations (e.g., critic gets privileged state information)
- **Multi-agent centralized critic**: Critic sees all agents' observations + global state

For standard PPO, only the main model is compiled (which includes both actor and critic heads). For SAC, the actor, the critic and the target critic are compiled separately.

**Note:** `separate: true` in network config creates separate network towers for actor/critic, but they're still compiled together as one model unless using `central_value_config`.

## Performance Expectations

Total training throughput of PPO on MJLab's Go1 with 16,384 envs per GPU (RTX PRO 6000, torch 2.13,
August 2026, before the normalizers were compiled with the model):

| Policy network | `torch_compile: true` vs `false` |
|---|---|
| default size, `[512, 256, 128]` (four comparisons) | −0.9 to +0.1 % |
| `[4096, 2048, 1024]` | +2 to +3 % |

The simulator takes about 80 % of an iteration with the default size and about 40 % with the large network,
so a faster update shows only in part in these totals.

With the normalizers compiled too, as in 2.0.0, and an env that takes no time, a PPO epoch took 7 % less time with
`torch_compile: true` than without at 4,096 envs and 21 % less at 32,768 (network `[256, 128, 64]`, torch 2.14.1,
December 2026).

## Troubleshooting

### Compilation Errors

If you encounter compilation errors:
1. Set `torch_compile: false` to disable compilation
2. Update to a newer PyTorch (rl_games 2.0.0 needs 2.7 or newer)
3. Check for custom operations that may not support torch.compile

### CUDA Graph Errors with RNN/LSTM

If you see errors like:
- `RuntimeError: accessing tensor output of CUDAGraphs that has been overwritten`
- `RuntimeError: storage data ptrs are not allocated in pool`

Switch to `default` mode:
```yaml
torch_compile: "default"
```

### Performance Regression

If compiled code is slower:
- Try `mode: "default"` for smaller models
- Profile to verify bottleneck is in RL update, not environment
