"""Masked half-precision policies must keep probability gradients finite."""

import pytest
import torch

from rl_games.algos_torch.model_builder import ModelBuilder
from rl_games.common.common_losses import actor_loss
from rl_games.common.extensions.distributions import CategoricalMasked


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_masked_distribution_matches_valid_actions_only(dtype):
    logits = torch.tensor([[0.5, 1., -1.], [1., 2., 3.]], dtype=dtype, requires_grad=True)
    masks = torch.tensor([[True, False, True], [False, True, True]])
    actions = torch.tensor([0, 2])
    actual = CategoricalMasked(logits=logits, masks=masks)

    reference_logits = logits.detach().double().requires_grad_()
    references = [torch.distributions.Categorical(logits=row[mask])
                  for row, mask in zip(reference_logits, masks)]
    expected_entropy = torch.stack([dist.entropy() for dist in references])
    expected_logp = torch.stack([dist.log_prob(torch.tensor(action))
                                for dist, action in zip(references, [0, 1])])
    tolerance = 0.01 if dtype == torch.bfloat16 else 0.001 if dtype == torch.float16 else 1e-6
    torch.testing.assert_close(actual.entropy().double(), expected_entropy, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual.log_prob(actions).double(), expected_logp, atol=tolerance, rtol=tolerance)
    (actual.entropy() - actual.log_prob(actions)).sum().backward()
    (expected_entropy - expected_logp).sum().backward()
    assert torch.isfinite(logits.grad).all()
    torch.testing.assert_close(logits.grad.double(), reference_logits.grad, atol=tolerance, rtol=tolerance)
    assert torch.equal(actual.probs[~masks], torch.zeros_like(actual.probs[~masks]))
    assert torch.equal(logits.grad[~masks], torch.zeros_like(logits.grad[~masks]))
    samples = actual.sample((100,))
    assert masks.unsqueeze(0).expand(100, -1, -1).gather(-1, samples.unsqueeze(-1)).all()


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_unmasked_distribution_is_unchanged(dtype):
    logits = torch.tensor([[0.5, 1., -1.]], dtype=dtype, requires_grad=True)
    actual = CategoricalMasked(logits=logits)
    reference = torch.distributions.Categorical(logits=logits)
    assert actual.logits.dtype == dtype
    torch.testing.assert_close(actual.logits, reference.logits, rtol=0, atol=0)
    torch.testing.assert_close(actual.entropy(), reference.entropy(), rtol=0, atol=0)


@pytest.mark.parametrize('multi_discrete', [False, True])
@pytest.mark.parametrize('entropy_coef', [0., 0.01])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA'))])
def test_masked_autocast_policy_optimizer_step(device, multi_discrete, entropy_coef):
    torch.manual_seed(7)
    space = 'multi_discrete' if multi_discrete else 'discrete'
    model = ModelBuilder().load({
        'model': {'name': 'multi_discrete_a2c' if multi_discrete else 'discrete_a2c'},
        'network': {
            'name': 'actor_critic', 'separate': False, 'space': {space: {}},
            'mlp': {'units': [16], 'activation': 'elu', 'initializer': {'name': 'default'}},
        },
    }).build({'actions_num': [3, 5] if multi_discrete else 3, 'input_shape': (4,),
              'num_seqs': 1, 'value_size': 1, 'normalize_value': False,
              'normalize_input': False}).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    obs = torch.randn(8, 4, device=device)
    masks = torch.ones(8, 8 if multi_discrete else 3, dtype=torch.bool, device=device)
    masks[:, 1] = False
    if multi_discrete:
        masks[:, 4] = False

    with torch.no_grad(), torch.autocast(device, dtype=torch.float16):
        rollout = model({'obs': obs, 'action_masks': masks, 'is_train': False})
    before = [parameter.detach().clone() for parameter in model.parameters()]
    with torch.autocast(device, dtype=torch.float16):
        result = model({'obs': obs, 'action_masks': masks, 'prev_actions': rollout['actions']})
        advantage = torch.linspace(-1, 1, 8, device=device)
        policy_loss = actor_loss(rollout['neglogpacs'], result['prev_neglogp'], advantage, True, 0.2)
        loss = policy_loss.mean() + 0.5 * result['values'].float().square().mean()
        loss = loss - entropy_coef * result['entropy'].mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
    optimizer.step()
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    assert any(not torch.equal(old, parameter) for old, parameter in zip(before, model.parameters()))
    torch.testing.assert_close(model.kl(result, result), torch.zeros(8, device=device))
