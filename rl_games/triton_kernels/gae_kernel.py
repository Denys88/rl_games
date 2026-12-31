"""GAE (Generalized Advantage Estimation) with optional Triton acceleration.

Provides compute_gae() which automatically dispatches to a Triton kernel
when available and enabled, otherwise falls back to the PyTorch loop.
It does the same when Triton cannot build the kernel: that needs a C compiler.

Disable Triton: export RLG_NO_TRITON=1
"""

import torch
from rl_games.triton_config import USE_TRITON, TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _gae_kernel(
        rewards_ptr, values_ptr, dones_ptr,
        last_values_ptr, last_dones_ptr, advs_ptr,
        gamma, lam,
        horizon: tl.constexpr,
        value_size: tl.constexpr,
        rewards_stride_t, rewards_stride_env,
        values_stride_t, values_stride_env,
        dones_stride_t, dones_stride_env,
        advs_stride_t, advs_stride_env,
    ):
        pid = tl.program_id(0)
        env_idx = pid // value_size
        val_idx = pid % value_size

        last_val = tl.load(last_values_ptr + env_idx * value_size + val_idx)
        last_done = tl.load(last_dones_ptr + env_idx)
        lastgaelam = 0.0

        for t_fwd in range(horizon):
            t = horizon - 1 - t_fwd

            r_offset = t * rewards_stride_t + env_idx * rewards_stride_env + val_idx
            v_offset = t * values_stride_t + env_idx * values_stride_env + val_idx
            d_offset = t * dones_stride_t + env_idx * dones_stride_env

            reward_t = tl.load(rewards_ptr + r_offset)
            value_t = tl.load(values_ptr + v_offset)

            if t == horizon - 1:
                nextvalue = last_val
                nextnonterminal = 1.0 - last_done
            else:
                next_v_offset = (t + 1) * values_stride_t + env_idx * values_stride_env + val_idx
                next_d_offset = (t + 1) * dones_stride_t + env_idx * dones_stride_env
                nextvalue = tl.load(values_ptr + next_v_offset)
                nextnonterminal = 1.0 - tl.load(dones_ptr + next_d_offset)

            delta = reward_t + gamma * nextvalue * nextnonterminal - value_t
            lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam

            adv_offset = t * advs_stride_t + env_idx * advs_stride_env + val_idx
            tl.store(advs_ptr + adv_offset, lastgaelam)


def _pytorch_gae(mb_rewards, mb_values, mb_dones, last_values, last_dones, gamma, tau):
    """GAE via PyTorch — reverse Python loop over horizon timesteps."""
    horizon_length = mb_rewards.shape[0]
    mb_advs = torch.zeros_like(mb_rewards)
    lastgaelam = 0

    for t in reversed(range(horizon_length)):
        if t == horizon_length - 1:
            nextnonterminal = 1.0 - last_dones
            nextvalues = last_values
        else:
            nextnonterminal = 1.0 - mb_dones[t + 1]
            nextvalues = mb_values[t + 1]
        nextnonterminal = nextnonterminal.unsqueeze(1)

        delta = mb_rewards[t] + gamma * nextvalues * nextnonterminal - mb_values[t]
        mb_advs[t] = lastgaelam = delta + gamma * tau * nextnonterminal * lastgaelam
    return mb_advs


def _triton_gae(mb_rewards, mb_values, mb_dones, last_values, last_dones, gamma, tau):
    """GAE via Triton — single kernel launch, one program per (env, value) pair.

    Each Triton program scans backwards over the full horizon in-kernel,
    eliminating the per-timestep kernel launch overhead of the PyTorch loop.

    Tensor layout:
        mb_rewards:  [horizon_length, num_envs, value_size]
        mb_values:   [horizon_length, num_envs, value_size]
        mb_dones:    [horizon_length, num_envs]
        last_values: [num_envs, value_size]
        last_dones:  [num_envs]
    """
    horizon_length, num_envs, value_size = mb_rewards.shape

    # The kernel assumes densely packed inputs (unit last-dim stride,
    # flat last_values/last_dones indexing) — enforce it for view inputs.
    mb_rewards = mb_rewards.contiguous()
    mb_values = mb_values.contiguous()
    mb_dones = mb_dones.float().contiguous()
    last_values = last_values.contiguous()
    last_dones = last_dones.float().contiguous()

    mb_advs = torch.empty_like(mb_rewards)

    grid = (num_envs * value_size,)

    # Triton resolves pointers in the CURRENT CUDA context, not the tensor's:
    # `device: cuda:N` single-process runs (no set_device) crash at launch.
    with torch.cuda.device(mb_rewards.device):
        _gae_kernel[grid](
            mb_rewards, mb_values, mb_dones, last_values, last_dones, mb_advs,
            gamma, tau, horizon_length, value_size,
            mb_rewards.stride(0), mb_rewards.stride(1),
            mb_values.stride(0), mb_values.stride(1),
            mb_dones.stride(0), mb_dones.stride(1),
            mb_advs.stride(0), mb_advs.stride(1),
        )

    return mb_advs


_backend_logged = False
_triton_state = 'untried'   # after the first launch: 'works' or 'failed'


def compute_gae(mb_rewards, mb_values, mb_dones, last_values, last_dones, gamma, tau):
    """Compute GAE advantages. Uses Triton kernel when enabled and on CUDA.

    Args:
        mb_rewards:  [horizon_length, num_envs, value_size]
        mb_values:   [horizon_length, num_envs, value_size]
        mb_dones:    [horizon_length, num_envs]
        last_values: [num_envs, value_size]
        last_dones:  [num_envs]
        gamma:       discount factor
        tau:         GAE lambda

    Returns:
        mb_advs: [horizon_length, num_envs, value_size]
    """
    global _backend_logged, _triton_state
    inputs = (mb_rewards, mb_values, mb_dones, last_values, last_dones, gamma, tau)
    use_triton = USE_TRITON and mb_rewards.is_cuda and _triton_state != 'failed'
    mb_advs = None
    if use_triton and _triton_state == 'untried':
        # The first launch builds the kernel, and Triton needs a C compiler for that. torch brings
        # Triton along but no compiler, so on a machine without one this has to work as well.
        try:
            mb_advs = _triton_gae(*inputs)
            _triton_state = 'works'
        except Exception as e:
            _triton_state, use_triton = 'failed', False
            print(f'compute_gae: Triton could not build its kernel ({type(e).__name__}: {e}). '
                  'The PyTorch loop computes the same advantages; the training goes on with it.')
    if not _backend_logged:
        print(f'compute_gae: using {"Triton" if use_triton else "PyTorch"} backend')
        _backend_logged = True
    if mb_advs is not None:
        return mb_advs
    return _triton_gae(*inputs) if use_triton else _pytorch_gae(*inputs)
