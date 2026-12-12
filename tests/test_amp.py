"""The pieces of the AMP discriminator (rl_games/algos_torch/amp.py), ported from MimicKit.

The parity test runs MimicKit's own `_compute_disc_loss` next to ours; it needs MIMICKIT_ROOT.
"""

import math
import os
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from rl_games.algos_torch.amp import Discriminator, DiscReplayBuffer, disc_loss, disc_reward


def test_disc_reward_values():
    assert disc_reward(torch.tensor([0.0]), 2.0).item() == pytest.approx(2 * math.log(2), abs=1e-6)
    # the probability of "agent" is clipped at 1e-4, which caps the reward
    assert disc_reward(torch.tensor([50.0]), 2.0).item() == pytest.approx(-2 * math.log(1e-4), abs=1e-4)
    assert disc_reward(torch.tensor([-50.0]), 2.0).item() == pytest.approx(0.0, abs=1e-6)
    assert disc_reward(torch.zeros(5, 3, 1), 1.0).shape == (5, 3, 1)


def test_discriminator_init():
    disc = Discriminator(7, units=(32, 16))
    linears = [m for m in disc.modules() if isinstance(m, torch.nn.Linear)]
    assert [(l.in_features, l.out_features) for l in linears] == [(7, 32), (32, 16), (16, 1)]
    assert all(torch.count_nonzero(l.bias) == 0 for l in linears)
    last = linears[-1].weight
    assert last.abs().max() <= 1.0 and last.abs().max() > 0.5       # uniform in [-1, 1]; the default init stays below 0.25
    assert torch.equal(disc.logit_weights(), last.flatten())
    assert disc(torch.randn(5, 7)).shape == (5, 1)


def _linear_disc(w):
    disc = Discriminator(len(w), units=())
    with torch.no_grad():
        disc.logit_weights().copy_(torch.tensor(w))
    return disc


def test_disc_loss_linear_case():
    w = [0.5, -1.0, 0.25]
    disc = _linear_disc(w)
    agent = torch.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]])
    demo = torch.tensor([[2.0, -1.0, 0.0], [1.0, 1.0, 4.0], [0.0, 0.0, 0.0]])
    w_t = torch.tensor(w)
    w_sq = float(w_t.square().sum())
    bce = 0.5 * (F.binary_cross_entropy_with_logits(agent @ w_t, torch.zeros(2))
                 + F.binary_cross_entropy_with_logits(demo @ w_t, torch.ones(3)))
    loss, info = disc_loss(disc, agent, demo, grad_penalty=5.0, logit_reg=0.01)
    # a linear discriminator's gradient with respect to its input is w everywhere
    assert info['disc_grad_penalty'].item() == pytest.approx(w_sq, rel=1e-6)
    assert info['disc_logit_loss'].item() == pytest.approx(w_sq, rel=1e-6)
    assert loss.item() == pytest.approx(float(bce) + 5.0 * w_sq + 0.01 * w_sq, rel=1e-6)
    assert loss.requires_grad and not any(v.requires_grad for v in info.values())


def test_gradient_penalty_covers_agent_rows_too():
    # D(x) = v * relu(w.x): the input gradient is v*w where w.x > 0 and zero elsewhere. Agent rows sit on the
    # active side, demo rows on the dead side, so the whole penalty comes from the agent rows.
    disc = Discriminator(2, units=(1,))
    with torch.no_grad():
        disc.layers[0].weight.copy_(torch.tensor([[2.0, 0.0]]))
        disc.logits.weight.copy_(torch.tensor([[3.0]]))
    agent = torch.tensor([[1.0, 5.0], [2.0, -1.0]])
    demo = torch.tensor([[-1.0, 0.0], [-3.0, 2.0]])
    _, info = disc_loss(disc, agent, demo, grad_penalty=5.0, logit_reg=0.0)
    assert info['disc_grad_penalty'].item() == pytest.approx(0.5 * (0.0 + (3.0 * 2.0) ** 2))
    _, swapped = disc_loss(disc, demo, agent, grad_penalty=5.0, logit_reg=0.0)
    assert swapped['disc_grad_penalty'].item() == pytest.approx(0.5 * (3.0 * 2.0) ** 2)


def test_disc_loss_accuracy_and_logits():
    disc = _linear_disc([1.0])
    agent = torch.tensor([[-1.0], [-3.0]])
    demo = torch.tensor([[2.0], [4.0]])
    _, info = disc_loss(disc, agent, demo, grad_penalty=0.0, logit_reg=0.0)
    assert info['disc_agent_acc'].item() == 1.0 and info['disc_demo_acc'].item() == 1.0
    assert info['disc_agent_logit'].item() == pytest.approx(-2.0)
    assert info['disc_demo_logit'].item() == pytest.approx(3.0)
    _, info = disc_loss(disc, demo, agent, grad_penalty=0.0, logit_reg=0.0)
    assert info['disc_agent_acc'].item() == 0.0 and info['disc_demo_acc'].item() == 0.0


@pytest.mark.skipif(not os.environ.get('MIMICKIT_ROOT'), reason='needs MIMICKIT_ROOT (a MimicKit checkout)')
def test_disc_loss_matches_mimickit():
    sys.path.insert(0, os.path.join(os.environ['MIMICKIT_ROOT'], 'mimickit'))
    try:
        import learning.amp_agent as mk
    finally:
        sys.path.pop(0)
    torch.manual_seed(3)
    disc = Discriminator(6, units=(32, 16))
    agent, replay, demo = torch.randn(8, 6), torch.randn(8, 6), torch.randn(8, 6) + 0.5

    stub = types.SimpleNamespace(
        _disc_obs_norm=types.SimpleNamespace(normalize=lambda x: x.clone()),
        _disc_buffer=types.SimpleNamespace(sample=lambda n: {'disc_obs': replay[:n]}),
        _model=types.SimpleNamespace(eval_disc=disc, get_disc_logit_weights=disc.logit_weights),
        _disc_logit_reg=0.01, _disc_grad_penalty=5.0)
    for name in ('_disc_loss_neg', '_disc_loss_pos', '_compute_disc_acc'):
        setattr(stub, name, types.MethodType(getattr(mk.AMPAgent, name), stub))
    theirs = mk.AMPAgent._compute_disc_loss(stub, {'disc_obs': agent, 'disc_obs_demo': demo})

    loss, info = disc_loss(disc, torch.cat([agent, replay]), demo, grad_penalty=5.0, logit_reg=0.01)
    assert loss.item() == pytest.approx(theirs['disc_loss'].item(), rel=1e-5)
    for key in ('disc_grad_penalty', 'disc_agent_acc', 'disc_demo_acc', 'disc_agent_logit', 'disc_demo_logit',
                'disc_logit_loss'):
        assert info[key].item() == pytest.approx(theirs[key].item(), rel=1e-5, abs=1e-6), key
    # and the gradients the two losses send into the discriminator are the same
    ours = torch.autograd.grad(loss, list(disc.parameters()))
    mk_grads = torch.autograd.grad(theirs['disc_loss'], list(disc.parameters()))
    for a, b in zip(ours, mk_grads):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def _rows(start, n, dim=2):
    return torch.arange(start, start + n, dtype=torch.float32).unsqueeze(1).repeat(1, dim)


def test_replay_buffer_ring():
    buf = DiscReplayBuffer(10, 2, 'cpu')
    assert len(buf) == 0 and not buf.is_full()
    buf.push(_rows(0, 6))
    assert len(buf) == 6 and not buf.is_full()
    assert set(buf.sample(500)[:, 0].tolist()) <= set(range(6))     # only the filled part is sampled
    buf.push(_rows(6, 6))
    assert len(buf) == 10 and buf.is_full()
    sampled = buf.sample(1000)
    assert sampled.shape == (1000, 2)
    assert set(sampled[:, 0].tolist()) == set(range(2, 12))         # rows 0 and 1 were overwritten


def test_replay_buffer_push_larger_than_capacity():
    buf = DiscReplayBuffer(10, 2, 'cpu')
    buf.push(_rows(0, 25))
    assert len(buf) == 10 and buf.is_full()
    stored = buf.sample(2000)[:, 0].tolist()
    assert set(stored) <= set(range(25))
    assert len(set(stored)) == 10                                   # ten distinct rows of the 25 were kept
