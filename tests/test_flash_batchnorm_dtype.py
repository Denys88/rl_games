import pytest
import torch

from rl_games.algos_torch.flash_sac_network import EnsembleCritic, UnitBatchNorm


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_ensemble_batch_norm_matches_native_members_after_dtype_conversion(dtype):
    torch.manual_seed(7)
    ensemble = UnitBatchNorm(4, members=2, momentum=0.2).to(dtype)
    native = torch.nn.ModuleList(torch.nn.BatchNorm1d(4, momentum=0.2) for _ in range(2)).to(dtype)
    data = torch.randn(2, 16, 4).to(dtype)
    actual_input = data.clone().requires_grad_()
    expected_input = data.clone().requires_grad_()
    actual = ensemble(actual_input)
    expected = torch.stack([layer(expected_input[i]) for i, layer in enumerate(native)])
    tolerance = {torch.float16: 3e-3, torch.bfloat16: 3e-2,
                 torch.float32: 1e-5, torch.float64: 1e-12}[dtype]

    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(ensemble.running_mean, torch.stack([m.running_mean for m in native]),
                               rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(ensemble.running_var, torch.stack([m.running_var for m in native]),
                               rtol=tolerance, atol=tolerance)

    gradient = torch.randn_like(data)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(actual_input.grad, expected_input.grad,
                               rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(ensemble.weight.grad, torch.stack([m.weight.grad for m in native]),
                               rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(ensemble.bias.grad, torch.stack([m.bias.grad for m in native]),
                               rtol=tolerance, atol=tolerance)

    ensemble.eval()
    native.eval()
    torch.testing.assert_close(ensemble(data), torch.stack([m(data[i]) for i, m in enumerate(native)]),
                               rtol=tolerance, atol=tolerance)


def test_converted_flash_critic_can_complete_a_training_update():
    torch.manual_seed(5)
    critic = EnsembleCritic(3, 2, 1, units=8, blocks=1, expansion=2).double()
    optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)
    observations = torch.randn(16, 3, dtype=torch.float64)
    actions = torch.randn(16, 2, dtype=torch.float64)

    values, _ = critic(observations, actions)
    loss = values.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in critic.parameters())
    optimizer.step()
    critic.eval()
    values, _ = critic(observations, actions)
    assert torch.isfinite(values).all()
