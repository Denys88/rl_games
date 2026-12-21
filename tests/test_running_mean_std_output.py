"""RunningMeanStd gives the numbers of its defining expression and leaves its input alone.

The module divides and clamps in place on its own intermediate result and takes the batch mean and
variance in one pass. These tests pin what must not change with that: the output (bit for bit), the
gradient, the caller's tensor, and the statistics (to float32 rounding).
"""

import pytest
import torch

from rl_games.algos_torch.running_mean_std import RunningMeanStd

# insize, per_channel, input shape
LAYOUTS = [
    pytest.param((6,), False, (64, 6), id='flat'),
    pytest.param((3, 8, 8), True, (16, 3, 8, 8), id='per-channel image'),
    pytest.param((4, 10), True, (16, 4, 10), id='per-channel sequence'),
    pytest.param((5,), True, (32, 5), id='per-channel flat'),
]


def _trained(insize, per_channel, shape, norm_only=False, seed=0):
    """A normalizer after three training batches, in eval mode, and one more batch."""
    torch.manual_seed(seed)
    rms = RunningMeanStd(insize, per_channel=per_channel, norm_only=norm_only)
    rms.train()
    for _ in range(3):
        rms(torch.randn(shape) * 4 + 2)
    rms.eval()
    return rms, torch.randn(shape) * 16 + 2  # four times the training spread: some values reach the clamp


def _stats_like(rms, x):
    mean, var = rms.running_mean, rms.running_var
    if rms.per_channel:
        view = [1, rms.insize[0]] + [1] * (x.dim() - 2)
        mean, var = mean.view(view), var.view(view)
    return mean.float(), var.float()


def reference(rms, x, denorm=False):
    """The defining expression, out of place."""
    mean, var = _stats_like(rms, x)
    if denorm:
        return torch.sqrt(var + rms.epsilon) * torch.clamp(x, min=-5.0, max=5.0) + mean
    if rms.norm_only:
        return x / torch.sqrt(var + rms.epsilon)
    return torch.clamp((x - mean) / torch.sqrt(var + rms.epsilon), min=-5.0, max=5.0)


@pytest.mark.parametrize('insize, per_channel, shape', LAYOUTS)
@pytest.mark.parametrize('denorm', [False, True], ids=['normalize', 'denormalize'])
def test_output_equals_the_defining_expression_bit_for_bit(insize, per_channel, shape, denorm):
    rms, x = _trained(insize, per_channel, shape)

    got = rms(x, denorm=denorm)

    assert got.dtype == torch.float32 and got.shape == x.shape
    assert torch.equal(got, reference(rms, x, denorm)), \
        f'largest difference {float((got - reference(rms, x, denorm)).abs().max()):.2e}'
    if not denorm:
        assert float(got.max()) == 5.0 or float(got.min()) == -5.0, 'no value reached the clamp: the test is too weak'


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_denorm_preserves_type_promotion_and_range(dtype):
    rms = RunningMeanStd((2,)).eval()
    rms.running_mean.copy_(torch.tensor([2048., 0.]))
    rms.running_var.copy_(torch.tensor([1., 20000. ** 2]))
    x = torch.tensor([[1., 4.], [-6., 6.]], dtype=dtype)
    before = x.clone()
    expected = reference(rms, x, denorm=True)

    actual = rms(x, denorm=True)

    assert torch.equal(x, before)
    assert actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, expected)


def test_norm_only_divides_without_centering_or_clamping():
    rms, x = _trained((6,), False, (64, 6), norm_only=True)

    assert torch.equal(rms(x), reference(rms, x))


@pytest.mark.parametrize('insize, per_channel, shape', LAYOUTS)
@pytest.mark.parametrize('training', [False, True], ids=['eval', 'train'])
@pytest.mark.parametrize('denorm', [False, True], ids=['normalize', 'denormalize'])
def test_the_callers_tensor_is_not_changed(insize, per_channel, shape, training, denorm):
    rms, x = _trained(insize, per_channel, shape)
    before = x.clone()
    rms.train(training)

    out = rms(x, denorm=denorm)

    assert torch.equal(x, before), 'the input was modified in place'
    assert out is not x and out.data_ptr() != x.data_ptr()


def test_the_running_statistics_are_not_changed_by_a_call_in_eval_mode():
    rms, x = _trained((6,), False, (64, 6))
    before = {k: v.clone() for k, v in rms.state_dict().items()}

    rms(x), rms(x, denorm=True)

    for key, value in before.items():
        assert torch.equal(rms.state_dict()[key], value), f'{key} changed in eval mode'


@pytest.mark.parametrize('denorm', [False, True], ids=['normalize', 'denormalize'])
def test_the_gradient_equals_the_defining_expressions(denorm):
    rms, x = _trained((6,), False, (64, 6))
    weights = torch.randn(64, 6)
    x_got, x_want = x.clone().requires_grad_(True), x.clone().requires_grad_(True)

    got, = torch.autograd.grad((rms(x_got, denorm=denorm) * weights).sum(), x_got)
    want, = torch.autograd.grad((reference(rms, x_want, denorm) * weights).sum(), x_want)

    assert torch.equal(got, want)
    assert (got == 0).any() and (got != 0).any(), 'the batch has no clamped or no unclamped value'


@pytest.mark.parametrize('insize, per_channel, shape', LAYOUTS)
def test_training_updates_follow_the_batch_mean_and_variance(insize, per_channel, shape):
    """The statistics of three batches equal those of the batches put together (count 1 is the prior)."""
    torch.manual_seed(2)
    rms = RunningMeanStd(insize, per_channel=per_channel)
    stats_dtype = rms.running_mean.dtype
    batches = [torch.randn(shape) * 3 + 1 for _ in range(3)]
    axis = [0] + list(range(2, len(shape))) if per_channel else [0]
    # the reference is the update rule applied to the mean and variance taken separately, in float64
    mean = torch.zeros(rms.running_mean.shape, dtype=torch.float64)
    var = torch.ones(rms.running_var.shape, dtype=torch.float64)
    count = 1
    rms.train()
    for batch in batches:
        rms(batch)
        b_mean, b_var, n = batch.mean(axis).double(), batch.var(axis, unbiased=False).double(), batch.shape[0]
        delta, total = b_mean - mean, count + n
        var = (var * count + b_var * n + delta ** 2 * count * n / total) / total
        mean, count = mean + delta * n / total, total

    assert int(rms.count) == count
    assert rms.running_mean.dtype == rms.running_var.dtype == stats_dtype
    torch.testing.assert_close(rms.running_mean.double(), mean, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(rms.running_var.double(), var, rtol=1e-6, atol=1e-6)


def test_an_empty_batch_in_training_mode_changes_nothing():
    rms, _ = _trained((6,), False, (64, 6))
    before = {k: v.clone() for k, v in rms.state_dict().items()}
    rms.train()

    out = rms(torch.empty(0, 6))

    assert out.shape == (0, 6)
    for key, value in before.items():
        assert torch.equal(rms.state_dict()[key], value)


@pytest.mark.parametrize('insize, per_channel, shape', LAYOUTS)
def test_a_training_update_writes_into_the_same_buffers(insize, per_channel, shape):
    """A compiled model keeps the addresses of its buffers. A buffer replaced by a graph's output
    is overwritten by the next run of that graph (see the CUDA test below)."""
    rms = RunningMeanStd(insize, per_channel=per_channel).train()
    before = {name: (buffer, buffer.data_ptr(), buffer.clone()) for name, buffer in rms.named_buffers()}

    rms(torch.randn(shape) * 4 + 2)

    for name, buffer in rms.named_buffers():
        same, address, value = before[name]
        assert buffer is same and buffer.data_ptr() == address, f'{name} was replaced'
        assert not torch.equal(buffer, value), f'{name} was not updated'


def test_a_training_update_does_not_attach_the_statistics_to_the_inputs_graph():
    rms = RunningMeanStd((6,)).train()

    rms(torch.randn(64, 6, requires_grad=True))

    assert not any(buffer.requires_grad for buffer in rms.buffers())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs need a GPU')
def test_training_updates_under_cuda_graphs_equal_the_eager_ones():
    """torch_compile: 'reduce-overhead' puts the normalizer into a CUDA graph with the model."""
    torch.manual_seed(3)
    eager = RunningMeanStd((6,)).cuda().train()
    module = RunningMeanStd((6,)).cuda().train()
    compiled = torch.compile(module, mode='reduce-overhead')

    with torch.no_grad():
        for _ in range(8):  # eager warm-up, recording, replays
            batch = torch.randn(64, 6, device='cuda') * 4 + 2
            torch.compiler.cudagraph_mark_step_begin()
            torch.testing.assert_close(compiled(batch), eager(batch), rtol=1e-5, atol=1e-5)

    assert int(module.count) == int(eager.count) == 1 + 8 * 64
    torch.testing.assert_close(module.running_mean, eager.running_mean)
    torch.testing.assert_close(module.running_var, eager.running_var)
