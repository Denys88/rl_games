"""The masked variance normalizes PPO's advantages on envs with next-step autoreset. As E[x^2] - E[x]^2 it
went negative in float32 for nearly equal values, and one update turned the weights into NaN."""

import pytest
import torch

from rl_games.algos_torch.torch_ext import get_mean_var_with_masks, normalization_with_masks
from tests.test_ppo_masking import _rollout_batch, make_ppo_agent


def _row_mask(n, n_valid):
    mask = torch.zeros(n)
    mask[:n_valid] = 1.0
    return mask


def test_equal_values_give_a_finite_normalization():
    values, mask = torch.full((16,), 0.1), _row_mask(16, 15)
    mean, var = get_mean_var_with_masks(values, mask)
    torch.testing.assert_close(mean, torch.tensor(0.1))
    assert var >= 0
    assert torch.isfinite(normalization_with_masks(values, mask)).all()


@pytest.mark.parametrize('offset', [0.0, 100.0, 1000.0])
@pytest.mark.parametrize('columns', [1, 2])
def test_moments_match_the_valid_values(offset, columns):
    torch.manual_seed(0)
    values = offset + 0.1 * torch.randn(4096, columns)
    mask = _row_mask(4096, 3000).unsqueeze(1).expand_as(values)
    mean, var = get_mean_var_with_masks(values, mask)
    valid = values[:3000].double()
    torch.testing.assert_close(mean.double(), valid.mean(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(var.double(), valid.var(), rtol=1e-3, atol=0)


@pytest.mark.parametrize('advantage', [0.7, 1.0])
def test_weights_stay_finite_when_all_advantages_are_equal(advantage):
    agent, _ = make_ppo_agent(seed=5)
    batch = _rollout_batch(agent)
    assert (batch['rnn_masks'] == 0).any()
    batch['returns'] = batch['values'] + advantage
    agent.prepare_dataset(batch)
    assert torch.isfinite(agent.dataset.values_dict['advantages']).all()
    for i in range(len(agent.dataset)):
        agent.train_actor_critic(agent.dataset[i])
    for name, weights in agent.model.state_dict().items():
        assert torch.isfinite(weights).all(), name
