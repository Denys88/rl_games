"""Muon and the combined optimizer of rl_games.algos_torch.optimizers.

The Newton-Schulz iteration and the Muon step against a float64 reference written from its sources; the checks
of its settings; `optimizer: muon` through the builder (Muon on the hidden layers the network names or on what
exclude leaves, the auxiliary optimizer on the rest); the combined optimizer as one optimizer object; restores from
and into other rules; and Muon in the SAC and PPO agents: which tensors it takes on the repository's networks,
training, restores, two ranks, the gradient scaler and the captured-update refusal."""
import copy
import re
import warnings

import numpy as np
import pytest
import torch
import yaml

from rl_games.algos_torch import optimizers
from rl_games.algos_torch.network_builder import NetworkBuilder
from rl_games.algos_torch.optimizers import Combined, Muon, build_optimizer, load_state, orthogonalize
from tests import test_ppo_optimizers as ppo
from tests import test_sac_optimizers as sac
from tests.test_critical_fixes import make_cartpole_agent
from tests.test_optimizers import (FixedNorm, assert_a_skipped_first_step_leaves_nothing,
                                   assert_builds_steps_and_restores, assert_same_entries, config_settings,
                                   group_names, network, optimizers_md, set_gradients, state_by_name, stepped)

MAPPING = {'name': 'muon', 'momentum': 0.9, 'nesterov': False, 'ns_steps': 6, 'adjust_lr_fn': 'original',
           'lr_scale': 20.0, 'exclude': [r'^4\.'], 'aux': {'name': 'adamw', 'betas': [0.9, 0.95]}}
EVERY_MATRIX = {'name': 'muon', 'exclude': []}  # for the PPO test networks, whose one hidden layer leaves muon nothing


@pytest.fixture(autouse=True)
def registry():
    """Tests that register an optimizer leave the registry as they found it."""
    before = dict(optimizers.OPTIMIZER_REGISTRY)
    yield
    optimizers.OPTIMIZER_REGISTRY.clear()
    optimizers.OPTIMIZER_REGISTRY.update(before)


@pytest.fixture(autouse=True)
def few_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(min(4, before))
    yield
    torch.set_num_threads(before)


# the iteration and the step


def newton_schulz_reference(matrix, steps=5):
    """The write-up's iteration on the singular values: G / ||G||_F = U S V^T goes to U phi^steps(S) V^T with
    phi(x) = a x + b x^3 + c x^5. The reference code adds 1e-7 to the norm."""
    a, b, c = 3.4445, -4.7750, 2.0315
    u, s, vt = np.linalg.svd(matrix / (np.linalg.norm(matrix) + 1e-7), full_matrices=False)
    for _ in range(steps):
        s = a * s + b * s ** 3 + c * s ** 5
    return (u * s) @ vt, s


@pytest.mark.parametrize('shape', [(16, 16), (24, 8), (8, 24), (3, 64)])
def test_orthogonalize_matches_the_polynomial_on_the_singular_values(shape):
    rng = np.random.default_rng(0)
    matrix = rng.standard_normal(shape)
    reference, singular = newton_schulz_reference(matrix)
    out = orthogonalize(torch.from_numpy(matrix))
    assert out.dtype == torch.float64 and out.shape == shape
    assert np.allclose(out.numpy(), reference, rtol=1e-9, atol=1e-9)
    # 32-bit floats, the dtype of the parameters, give the same matrix to about 1e-5
    assert np.allclose(orthogonalize(torch.from_numpy(matrix).float()).numpy(), reference, atol=2e-5)


def test_orthogonalized_update_has_singular_values_near_one():
    """The sources give the band: the write-up picks the coefficients so that the iterates stay in [0.7, 1.3],
    the reference code describes the result as U S' V^T with S' about uniform in (0.5, 1.5). Five steps bring
    every singular value above 0.002 of the Frobenius norm into [0.68, 1.21]."""
    rng = np.random.default_rng(1)
    u, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    v, _ = np.linalg.qr(rng.standard_normal((48, 32)))
    spectrum = np.logspace(0, -2.3, 32)  # condition number 200; the smallest is 0.0026 of the Frobenius norm
    matrix = (u * spectrum) @ v.T
    assert 0.002 < spectrum.min() / np.linalg.norm(matrix) < 0.003
    orthogonal = orthogonalize(torch.from_numpy(matrix)).numpy()
    out = np.linalg.svd(orthogonal, compute_uv=False)
    assert 0.68 <= out.min() and out.max() <= 1.21
    # the same directions: O = U S' V^T with the U and V of the input
    core = u.T @ orthogonal @ v
    assert np.allclose(core, np.diag(np.diag(core)), atol=1e-9) and (np.diag(core) >= 0.68).all()
    # a singular value far below that reaches only part of the way
    tiny = (u * np.concatenate([np.ones(31), [1e-4]])) @ v.T
    assert np.linalg.svd(orthogonalize(torch.from_numpy(tiny)).numpy(), compute_uv=False).min() < 0.5


def test_rows_that_have_decayed_to_nothing_stay_out_of_the_products():
    """A unit that gets no gradient any more: its row of the momentum shrinks by 0.95 per step. Products of such small
    numbers are subnormal, which an Intel CPU computes many times slower, so the row has to count as zero."""
    matrix = torch.randn(24, 32, generator=torch.Generator().manual_seed(0))
    zero, decayed = matrix.clone(), matrix.clone()
    zero[:6] = 0.0
    decayed[:6] *= 1e-19
    for a, b in ((zero, decayed), (zero.T, decayed.T)):
        out = orthogonalize(b)
        assert torch.equal(out, orthogonalize(a))
        assert not ((out != 0) & (out.abs() < 1e-30)).any()


@pytest.mark.parametrize('device, region', [('cpu', torch.bfloat16), pytest.param(
    'cuda', torch.float16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA'))])
def test_an_autocast_region_does_not_change_the_iteration(device, region):
    """The agents step outside autocast, a user's script may step inside it. The iteration is 32-bit on the CPU and
    bfloat16 on CUDA, which moves the result by about 1 %."""
    matrix = torch.randn(24, 64, generator=torch.Generator().manual_seed(0))
    expected = orthogonalize(matrix.to(device))
    with torch.autocast(device, dtype=region):
        assert (matrix.to(device) @ matrix.T.to(device)).dtype is region  # the region lowers such products
        assert torch.equal(orthogonalize(matrix.to(device)), expected)
    reference = orthogonalize(matrix.double())
    assert expected.dtype is torch.float32
    assert (expected.cpu() - reference).norm() < (0.03 if device == 'cuda' else 1e-5) * reference.norm()


@pytest.mark.parametrize('nesterov', [True, False])
@pytest.mark.parametrize('adjust_lr_fn', ['match_rms_adamw', 'original'])
def test_muon_step_matches_a_float64_reference(nesterov, adjust_lr_fn):
    """Momentum M <- mu M + (1 - mu) G, the update (1 - mu) G + mu M with Nesterov (else M), its
    orthogonalization, decoupled weight decay with the unscaled learning rate, and the shape factor: the
    reference code's sqrt(max(1, rows / cols)) or match_rms_adamw's 0.2 sqrt(max(rows, cols))."""
    rng = np.random.default_rng(2)
    lr, momentum, decay, lr_scale = 0.01, 0.9, 0.1, 3.0
    shapes = [(12, 5), (5, 12), (7, 7)]
    params = [torch.nn.Parameter(torch.from_numpy(rng.standard_normal(shape))) for shape in shapes]
    optimizer = Muon(params, lr, momentum=momentum, nesterov=nesterov, weight_decay=decay,
                     adjust_lr_fn=adjust_lr_fn, lr_scale=lr_scale)
    value = [p.detach().numpy().copy() for p in params]
    buffer = [np.zeros(shape) for shape in shapes]
    for _ in range(4):
        for i, (p, (rows, cols)) in enumerate(zip(params, shapes)):
            grad = rng.standard_normal((rows, cols))
            p.grad = torch.from_numpy(grad.copy())
            buffer[i] = momentum * buffer[i] + (1 - momentum) * grad
            update = (1 - momentum) * grad + momentum * buffer[i] if nesterov else buffer[i]
            scale = np.sqrt(max(1, rows / cols)) if adjust_lr_fn == 'original' else 0.2 * np.sqrt(max(rows, cols))
            step = lr * lr_scale
            value[i] = value[i] * (1 - step * decay) - step * scale * newton_schulz_reference(update)[0]
        optimizer.step()
        for p, reference in zip(params, value):
            assert np.allclose(p.detach().numpy(), reference, rtol=1e-9, atol=1e-10)


@pytest.mark.skipif(not hasattr(torch.optim, 'Muon'), reason='torch has Muon from 2.9')
@pytest.mark.parametrize('adjust_lr_fn', ['match_rms_adamw', 'original'])
def test_muon_steps_as_torch_optim_muon(adjust_lr_fn):
    """To the precision of torch's iteration, which is in bfloat16 on every device."""
    start = torch.randn(32, 20, generator=torch.Generator().manual_seed(0))
    params = [torch.nn.Parameter(start.clone()) for _ in range(2)]
    steppers = [cls([p], 0.01, momentum=0.9, weight_decay=0.1, adjust_lr_fn=adjust_lr_fn)
                for cls, p in zip((Muon, torch.optim.Muon), params)]
    for seed in range(4):
        for p, stepper in zip(params, steppers):
            p.grad = torch.randn(32, 20, generator=torch.Generator().manual_seed(seed))
            stepper.step()
    ours, theirs = params
    assert (ours - theirs).norm() < 0.03 * (ours - start).norm()


def test_step_takes_a_closure_as_torchs_optimizers_do():
    module = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 2))
    for optimizer in (Muon([module[0].weight], 1e-3), build_optimizer('muon', module, 1e-3)):
        def closure():
            optimizer.zero_grad()
            loss = module(torch.ones(3, 4)).square().mean()
            loss.backward()
            return loss
        before = closure()
        assert optimizer.step(closure) == before and closure() != before


def test_match_rms_adamw_gives_the_update_about_the_size_of_an_adamw_step():
    """An exactly semi-orthogonal update scaled by 0.2 sqrt(max(rows, cols)) has RMS 0.2 per entry. Five
    iterations leave the singular values near 1, not at it: 0.15 to 0.2 for a Gaussian random matrix of these
    shapes (thin matrices fall outside: 0.14 for a 1 x N one, up to 0.22 for a few rows), and much less for a
    gradient of low rank."""
    for rows, cols in ((64, 64), (128, 32), (16, 256)):
        scale = optimizers._muon_scale('match_rms_adamw', (rows, cols))
        q, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((max(rows, cols), min(rows, cols))))
        exact = (q if rows >= cols else q.T) * scale
        assert np.isclose(np.sqrt((exact ** 2).mean()), 0.2)
        full = orthogonalize(torch.randn(rows, cols, dtype=torch.float64, generator=torch.Generator().manual_seed(3)))
        assert 0.15 < float((full * scale).pow(2).mean().sqrt()) < 0.2
    rank_one = orthogonalize(torch.outer(torch.randn(256, dtype=torch.float64), torch.randn(32, dtype=torch.float64)))
    assert float((rank_one * optimizers._muon_scale('match_rms_adamw', (256, 32))).pow(2).mean().sqrt()) < 0.05


def test_muon_takes_2d_parameters_only():
    with pytest.raises(ValueError, match=r'Muon takes 2-D parameters, got one of shape \(4, 4, 3\)'):
        Muon([torch.nn.Parameter(torch.zeros(4, 4, 3))], 1e-3)
    optimizer = Muon([torch.nn.Parameter(torch.zeros(4, 4))], 1e-3)
    with pytest.raises(ValueError, match=r'Muon takes 2-D parameters, got one of shape \(4,\)'):
        optimizer.add_param_group({'params': [torch.nn.Parameter(torch.zeros(4))]})


def test_muon_leaves_a_parameter_without_gradient_alone():
    """As torch.optim.Muon: no decay and no momentum for it. The reference code steps it with a zero gradient."""
    with_grad, without = (torch.nn.Parameter(torch.ones(3, 4)) for _ in range(2))
    optimizer = Muon([with_grad, without], 0.1, weight_decay=0.5)
    with_grad.grad = torch.ones(3, 4)
    optimizer.step()
    assert torch.equal(without, torch.ones(3, 4)) and without.grad is None and without not in optimizer.state
    assert not torch.equal(with_grad, torch.ones(3, 4))


@pytest.mark.parametrize('setting, value, message', [
    ('lr_scale', 0, 'lr_scale must be a number > 0, got 0'), ('lr_scale', float('inf'), 'lr_scale must be a number'),
    ('ns_steps', 0, 'ns_steps must be an integer from 1 to 99, got 0'),
    ('ns_steps', 2.9, 'ns_steps must be an integer'),
    ('momentum', 1.0, r'momentum must be in \[0, 1\), got 1.0'), ('momentum', 'high', 'not supported between'),
    ('adjust_lr_fn', 'rms', "adjust_lr_fn must be 'match_rms_adamw' or 'original', got 'rms'"),
])
def test_muon_checks_its_settings_at_start(setting, value, message):
    with pytest.raises(ValueError, match=f"optimizer 'muon' \\({setting}: {re.escape(repr(value))}\\) cannot be "
                                         f"built: .*{message}"):
        build_optimizer({'name': 'muon', setting: value}, network(), 1e-3, 0.01)


# through the builder


@pytest.mark.parametrize('spec', ['muon', MAPPING], ids=['name', 'mapping'])
def test_muon_builds_steps_and_restores(spec):
    assert_builds_steps_and_restores(spec)


def test_mapping_settings_reach_muon_and_the_auxiliary_optimizer():
    muon, aux = build_optimizer(MAPPING, network(), 1e-3, eps=1e-08, betas=[0.5, 0.9], fused=True).optimizers
    assert type(muon) is Muon and type(aux) is torch.optim.AdamW
    group, = muon.param_groups
    assert (group['momentum'], group['nesterov'], group['ns_steps'], group['adjust_lr_fn'], group['lr_scale']) == \
        (0.9, False, 6, 'original', 20.0)
    assert all(tuple(g['betas']) == (0.9, 0.95) and g['fused'] and g['eps'] == 1e-08 for g in aux.param_groups)
    # the algorithm's own settings reach the auxiliary optimizer
    _, aux = build_optimizer('muon', network(), 1e-3, betas=[0.5, 0.9], fused=True).optimizers
    assert all(g['fused'] and tuple(g['betas']) == (0.5, 0.9) for g in aux.param_groups)
    # a key that is present without a value is the default too
    _, aux = build_optimizer({'name': 'muon', 'aux': None}, network(), 1e-3, 0.01).optimizers
    assert type(aux) is torch.optim.AdamW
    # the auxiliary optimizer may be given by its import path
    _, aux = build_optimizer({'name': 'muon', 'aux': 'torch.optim.RMSprop'}, network(), 1e-3, 0.01).optimizers
    assert type(aux) is torch.optim.RMSprop


def test_yaml_numbers_without_a_dot_reach_muon_as_numbers():
    spec = yaml.safe_load("{name: muon, lr_scale: 2e1, momentum: 9e-1, exclude: ['4'], aux: {name: adamw, eps: 1e-6}}")
    assert (spec['lr_scale'], spec['momentum'], spec['aux']['eps']) == ('2e1', '9e-1', '1e-6')
    module = network()
    optimizer = build_optimizer(spec, module, 1e-3, 0.01)
    muon, aux = optimizer.optimizers
    assert (muon.param_groups[0]['lr_scale'], muon.param_groups[0]['momentum']) == (20.0, 0.9)
    assert aux.param_groups[0]['eps'] == 1e-6
    assert group_names(optimizer, module)[0] == ['0.weight', '2.weight']  # the pattern '4' stayed a pattern
    set_gradients(module, 0)
    optimizer.step()
    # a pattern that has the form of such a number is not converted: '1e1' matches no name, 10.0 is no pattern
    spec = yaml.safe_load("{name: muon, exclude: ['1e1']}")
    assert spec['exclude'] == ['1e1']
    assert group_names(build_optimizer(spec, module, 1e-3, 0.01), module)[0] == ['0.weight', '2.weight', '4.weight']


@pytest.mark.parametrize('spec, message', [
    ({'name': 'muon', 'beta': 0.9}, "'muon' has no setting beta; it takes: momentum, nesterov, ns_steps, "
                                    "adjust_lr_fn, lr_scale, exclude, aux"),
    ({'name': 'muon', 'aux': 'lion'}, "unknown optimizer 'lion'"),
    ({'name': 'muon', 'aux': {'name': 'adamw', 'momentum': 0.9}}, "optimizer 'adamw' has no setting momentum"),
    ({'name': 'muon', 'aux': 'muon'}, 'Muon takes 2-D parameters, got one of shape'),
    ({'name': 'muon', 'aux': {}}, "optimizer must be a name or a mapping with 'name', got {}"),
    ({'name': 'muon', 'exclude': ['weight']}, r"'muon' has no weight to update here \(exclude: \['weight'\]\)"),
    ({'name': 'muon', 'exclude': ['(']}, r"exclude \['\('\] must be regular expressions"),
    ({'name': 'muon', 'exclude': 3}, 'exclude 3 must be regular expressions'),
])
def test_unknown_settings_and_bad_patterns_are_refused(spec, message):
    with pytest.raises(ValueError, match=message):
        build_optimizer(spec, network(), 1e-3, 0.01)


def test_muon_takes_the_hidden_layers_the_network_names():
    """hidden_weights, as the MLP builders set it. Without a name in the whole network every 2-D weight is Muon's; an
    exclude replaces the network's choice."""
    module = network()
    assert group_names(build_optimizer('muon', module, 1e-3), module)[0] == ['0.weight', '2.weight', '4.weight']
    module.hidden_weights = ('2.weight', '3.weight')  # 3 is the convolution: named, and not a matrix
    for spec, matrices in (('muon', ['2.weight']), ({'name': 'muon', 'exclude': None}, ['2.weight']),
                           ({'name': 'muon', 'exclude': []}, ['0.weight', '2.weight', '4.weight']),
                           ({'name': 'muon', 'exclude': r'^2\.'}, ['0.weight', '4.weight'])):
        optimizer = build_optimizer(spec, module, 1e-3, 0.01)
        assert group_names(optimizer, module)[0] == matrices, spec
        assert sorted(sum(group_names(optimizer, module), [])) == sorted(n for n, _ in module.named_parameters())
    module.hidden_weights = ()
    with pytest.raises(ValueError, match=r"'muon' has no weight to update here \(exclude: None\)\. Without exclude "
                                         r'it takes the 2-D weights of hidden layers \(in an MLP the layers after '):
        build_optimizer('muon', module, 1e-3)


def test_muon_applies_to_the_matrices_and_the_auxiliary_optimizer_to_the_rest():
    """The 2-D weights follow Muon; an excluded matrix, the convolution weight, the gains and the biases follow
    the auxiliary AdamW exactly; only weight tensors decay."""
    lr, decay = 1e-2, 0.05
    module, reference_module = network(torch.float64), network(torch.float64)
    optimizer = build_optimizer({'name': 'muon', 'exclude': r'^4\.'}, module, lr, decay, eps=1e-08, fused=True)
    muon, aux = optimizer.optimizers
    assert group_names(optimizer, module) == [['0.weight', '2.weight'], ['3.weight', '4.weight'],
                                              ['0.bias', '1.weight', '1.bias', '2.bias', '3.bias', '4.bias']]
    assert [g.get('rule') for g in optimizer.param_groups] == ['muon', None, None]
    assert [g['weight_decay'] for g in optimizer.param_groups] == [decay, decay, 0.0]
    assert [g['param_names'] for g in optimizer.param_groups] == group_names(optimizer, module)
    assert type(muon) is Muon and type(aux) is torch.optim.AdamW
    assert optimizers.describe(optimizer, decay) == (
        'Muon on 2 tensors (112 values), AdamW on 8 tensors (131 values); '
        'weight decay 0.05 on 4 of 10 tensors (200 of 243 values)')

    named = dict(reference_module.named_parameters())
    reference_muon = Muon([named['0.weight'], named['2.weight']], lr, weight_decay=decay)
    reference_aux = torch.optim.AdamW([
        {'params': [named['3.weight'], named['4.weight']], 'weight_decay': decay},
        {'params': [p for name, p in named.items() if name not in ('0.weight', '2.weight', '3.weight', '4.weight')],
         'weight_decay': 0.0}], lr, eps=1e-08, fused=True)
    for seed in range(4):
        set_gradients(module, seed)
        set_gradients(reference_module, seed)
        optimizer.step()
        reference_muon.step()
        reference_aux.step()
    assert all(torch.equal(a, b) for a, b in zip(module.parameters(), reference_module.parameters()))
    assert not torch.equal(module[0].weight, network(torch.float64)[0].weight)


def test_tensors_that_are_not_weights_stay_off_muon_and_fixed_norm_weights_stay_on_it():
    """A 2-D tensor named in no_weight_decay (an ensemble's stacked gains) is not a Muon matrix. A weight named
    in fixed_norm (re-projected after every step) stays on Muon, in a group of its own without decay."""
    class Stacked(torch.nn.Module):
        no_weight_decay = ('gain',)

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4, 4))
            self.members = torch.nn.Parameter(torch.randn(3, 4, 4))
            self.gain = torch.nn.Parameter(torch.ones(3, 4))

    module = torch.nn.Sequential(Stacked(), FixedNorm())
    optimizer = build_optimizer('muon', module, 1e-2, 0.1)
    assert group_names(optimizer, module) == [['0.weight'], ['1.weight'], ['0.members'], ['0.gain']]
    assert [(g.get('rule'), g['weight_decay'], bool(g.get('no_decay'))) for g in optimizer.param_groups] == \
        [('muon', 0.1, False), ('muon', 0.0, True), (None, 0.1, False), (None, 0.0, True)]
    fixed = module[1].weight.detach().clone()
    for p in module.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.step()
    assert torch.equal(module[1].weight, fixed) and optimizers.set_in_groups(optimizer, 'weight_decay', 0.2) == [0.1]
    assert [g['weight_decay'] for g in optimizer.param_groups] == [0.2, 0.0, 0.2, 0.0]


def test_an_optimizer_for_matrices_only_can_be_registered():
    module = network()
    optimizers.register_optimizer('matrix_sgd', torch.optim.SGD, settings=('momentum',), matrices_only=True)
    combined = build_optimizer({'name': 'matrix_sgd', 'aux': 'radam'}, module, 1e-3, 0.01)
    assert [type(member) for member in combined.optimizers] == [torch.optim.SGD, torch.optim.RAdam]
    assert group_names(combined, module) == [['0.weight', '2.weight', '4.weight'], ['3.weight'],
                                             ['0.bias', '1.weight', '1.bias', '2.bias', '3.bias', '4.bias']]
    assert [g['rule'] for g in combined.param_groups] == ['matrix_sgd', 'radam', 'radam']


# the combined optimizer


def test_combined_is_one_optimizer_over_its_members():
    module = network()
    combined = build_optimizer('muon', module, 1e-3, 0.01, fused=True)
    muon, aux = combined.optimizers
    assert type(combined) is Combined and isinstance(combined, torch.optim.Optimizer)
    assert [id(g) for g in combined.param_groups] == [id(g) for g in muon.param_groups + aux.param_groups]
    assert muon.state is combined.state and aux.state is combined.state
    for group in combined.param_groups:  # what the schedulers and set_param do
        group['lr'] = 5e-4
    assert {g['lr'] for g in muon.param_groups + aux.param_groups} == {5e-4}

    set_gradients(module, 0)
    combined.step()
    assert len(combined.state) == 10
    combined.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in module.parameters())

    saved = copy.deepcopy(combined.state_dict())
    assert sorted(saved['state']) == list(range(10)) and len(saved['param_groups']) == 3
    combined.load_state_dict(saved)  # torch's own loader: new group dicts and a new state dict
    assert [id(g) for g in combined.param_groups] == [id(g) for g in muon.param_groups + aux.param_groups]
    assert muon.state is combined.state and aux.state is combined.state
    for group in combined.param_groups:
        group['lr'] = 2e-4
    assert {g['lr'] for g in muon.param_groups + aux.param_groups} == {2e-4}

    clone = copy.deepcopy(combined)
    assert [id(g) for g in clone.param_groups] == [id(g) for o in clone.optimizers for g in o.param_groups]
    assert all(o.state is clone.state for o in clone.optimizers) and clone.state is not combined.state

    with pytest.raises(NotImplementedError, match='takes no param group after it is built'):
        combined.add_param_group({'params': [torch.nn.Parameter(torch.zeros(2, 2))]})


def test_combined_keeps_the_state_a_member_makes_in_its_constructor():
    """torch's Adagrad creates its state when it is built and reads the first entry it is handed on a restore.
    As the auxiliary optimizer it builds, steps, saves, restores and continues exactly."""
    optimizers.register_optimizer('adagrad', torch.optim.Adagrad, settings=('lr_decay', 'eps'))
    spec = {'name': 'muon', 'aux': 'adagrad'}
    module = network()
    optimizer = build_optimizer(spec, module, 1e-2, 0.01)
    muon, aux = optimizer.optimizers
    assert type(aux) is torch.optim.Adagrad
    assert all('sum' in optimizer.state[p] for group in aux.param_groups for p in group['params'])
    assert_builds_steps_and_restores(spec)
    # and after a restore from another rule, where none of the saved state is loaded
    _, saved_optimizer = stepped('adamw')
    notes = load_state(optimizer, copy.deepcopy(saved_optimizer.state_dict()))
    assert sorted(notes) == [
        "the checkpoint's optimizer state of 3 tensors is not loaded: it is adam's, not muon's",
        "the checkpoint's optimizer state of 7 tensors is not loaded: it is adam's, not adagrad's"]
    assert all('sum' in optimizer.state[p] for group in aux.param_groups for p in group['params'])
    set_gradients(module, 0)
    optimizer.step()


# restores from and into other rules


def test_load_state_from_adam_into_muon_and_back():
    """The matrices change their rule: Adam's moments are not a momentum buffer. The tensors of the auxiliary
    AdamW keep theirs."""
    saved_module, saved_optimizer = stepped('adamw')
    module, optimizer = stepped('muon', steps=0)
    notes = load_state(optimizer, copy.deepcopy(saved_optimizer.state_dict()))
    assert notes == ["the checkpoint's optimizer state of 3 tensors is not loaded: it is adam's, not muon's"]
    loaded = state_by_name(module, optimizer)
    assert sorted(loaded) == sorted(['3.weight', '0.bias', '1.weight', '1.bias', '2.bias', '3.bias', '4.bias'])
    assert_same_entries(state_by_name(saved_module, saved_optimizer), loaded, loaded)
    set_gradients(module, 9)
    optimizer.step()

    muon_module, muon_optimizer = stepped('muon')
    module, optimizer = stepped('adamw', steps=0)
    notes = load_state(optimizer, copy.deepcopy(muon_optimizer.state_dict()))
    assert notes == ["the checkpoint's optimizer state of 3 tensors is not loaded: it is muon's, not adam's"]
    assert len(state_by_name(module, optimizer)) == 7
    set_gradients(module, 9)
    optimizer.step()


def test_sgd_steps_when_a_restore_brought_momentum_for_some_of_its_tensors():
    """From Muon with SGD on the rest into SGD: the matrices of Muon start without momentum in the param group where
    the convolution weight has its own. torch's fused SGD takes a buffer for every tensor of a group or for none."""
    spec = {'name': 'sgd', 'momentum': 0.9}
    _, saved_optimizer = stepped({'name': 'muon', 'aux': spec}, fused=True)
    module, optimizer = stepped(spec, steps=0, fused=True)
    assert load_state(optimizer, copy.deepcopy(saved_optimizer.state_dict())) == [
        "the checkpoint's optimizer state of 3 tensors is not loaded: it is muon's, not sgd's"]
    assert sorted(state_by_name(module, optimizer)) == sorted(
        ['3.weight', '0.bias', '1.weight', '1.bias', '2.bias', '3.bias', '4.bias'])
    set_gradients(module, 9)
    optimizer.step()
    assert len(state_by_name(module, optimizer)) == 10
    assert all(torch.isfinite(p).all() for p in module.parameters())


def test_restore_names_a_changed_setting_when_the_first_tensor_was_on_another_rule():
    """The network's first parameter is a matrix. A muon checkpoint holds it in Muon's group and the biases in
    the auxiliary AdamW's; the config's settings are compared with every group a tensor keeps its state from."""
    _, donor = stepped('muon', weight_decay=0.0)
    _, optimizer = stepped({'name': 'adam', 'betas': [0.5, 0.9], 'eps': 1e-6}, weight_decay=0.0, steps=0)
    notes = load_state(optimizer, copy.deepcopy(donor.state_dict()))
    for change in ('betas (0.9, 0.999) -> (0.5, 0.9)', 'eps 1e-08 -> 1e-06', 'decoupled_weight_decay True -> False'):
        assert f"the config changes the checkpoint's {change}" in notes
    # between two muon layouts: the first matrix was excluded, so the checkpoint holds it in AdamW's group
    _, donor = stepped({'name': 'muon', 'exclude': [r'^0\.']})
    _, optimizer = stepped({'name': 'muon', 'momentum': 0.8}, steps=0)
    notes = load_state(optimizer, copy.deepcopy(donor.state_dict()))
    assert "the config changes the checkpoint's momentum 0.95 -> 0.8" in notes


# the gradient scaler and captured updates


def test_gradient_scaler_skips_a_non_finite_step_with_muon():
    """The combined optimizer does not take the scaler's decision on the device: GradScaler.step reads it on
    the host and steps neither part."""
    assert_a_skipped_first_step_leaves_nothing('muon')


def test_captured_update_is_refused_for_muon():
    with pytest.raises(ValueError, match='update_cuda_graph needs actor_optimizer: adam or adamw, and fused'):
        sac.flash_agent(update_cuda_graph=True, actor_optimizer='muon', critic_optimizer='adamw')


# SAC


def test_sac_networks_give_muon_their_hidden_layers():
    """The middle layers of the default network's MLPs, and w1 and w2 of the flash_sac actor's blocks, which stay on
    Muon without decay since they are re-projected. exclude: [] adds the input layers, the heads and the encoder."""
    agent = sac.plain_agent(optimizer='muon')
    assert sac.groups_by_name(agent, 'actor')[:2] == [['trunk.2.weight'], ['trunk.0.weight', 'trunk.4.weight']]
    assert sac.groups_by_name(agent, 'critic')[:2] == [['Q1.2.weight', 'Q2.2.weight'],
                                                       ['Q1.0.weight', 'Q1.4.weight', 'Q2.0.weight', 'Q2.4.weight']]
    agent = sac.flash_agent(actor_optimizer='muon', **sac.DECAY)
    assert sac.groups_by_name(agent, 'actor')[0] == [f'towers.{t}.trunk.blocks.0.{w}.weight' for t in (0, 1)
                                                     for w in ('w1', 'w2')]
    muon, aux = agent.actor_optimizer.optimizers
    assert [(g['rule'], g['weight_decay'], g['no_decay']) for g in muon.param_groups] == [('muon', 0.0, True)]
    agent = sac.flash_agent(actor_optimizer={'name': 'muon', 'exclude': []})
    taken = {name for names in sac.groups_by_name(agent, 'actor')[:2] for name in names}
    assert {f'towers.0.{layer}.weight' for layer in ('trunk.in_proj', 'head.mu', 'encoder.head')} < taken


def test_sac_muon_on_a_network_without_matrices_is_refused():
    """Every weight in the blocks of the flash_sac critic is a (members, out, in) stack."""
    with pytest.raises(ValueError, match="SAC critic: optimizer 'muon' has no weight to update here"):
        sac.flash_agent(optimizer='muon')
    agent = sac.flash_agent(optimizer='muon', critic_optimizer='adamw')
    assert type(agent.actor_optimizer) is Combined and type(agent.critic_optimizer) is torch.optim.AdamW


@pytest.mark.parametrize('network', sorted(sac.AGENTS))
def test_sac_trains_and_restores_with_muon(network, capsys):
    donor = sac.assert_trains_and_restores(sac.AGENTS[network], 'muon', critic_optimizer='adamw')
    default, default_state = sac.trained(sac.AGENTS[network])
    child = sac.AGENTS[network](optimizer='muon', critic_optimizer='adamw', **sac.DECAY)
    capsys.readouterr()
    child.set_full_state_weights(default_state)
    muon, aux = child.actor_optimizer.optimizers
    count = sum(len(group['params']) for group in muon.param_groups)
    assert (f"actor: the checkpoint's optimizer state of {count} tensors is not loaded: it is adam's, not muon's"
            in capsys.readouterr().out)
    assert not any(muon.state.get(p) for group in muon.param_groups for p in group['params'])
    saved, loaded = sac.moments(default, 'actor'), sac.moments(child, 'actor')
    kept = [n for n in saved if loaded[n]]  # the auxiliary AdamW keeps the Adam moments of its tensors
    assert len(kept) == sum(len(group['params']) for group in aux.param_groups) > 0
    assert all(torch.equal(saved[n]['exp_avg'], loaded[n]['exp_avg']) for n in kept)
    assert donor.update_counter > 0


def test_sac_ranks_stay_identical_with_muon():
    """Data-parallel SAC on a 2-process gloo group on CPU: both ranks compute the same orthogonalized updates."""
    r0, r1 = sac.two_ranks('muon', 29790)
    assert r0['groups'] == r1['groups'] and r0['rules'] == r1['rules'] == ['muon', None, None]
    assert r0['updates'] == r1['updates'] > 0 and torch.equal(r0['digest'], r1['digest'])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_sac_fp16_trains_with_muon():
    sac.assert_fp16_trains('muon')


# PPO


def test_ppo_networks_give_muon_their_hidden_layers(tmp_path):
    """The layers of each MLP after the first. The heads, the first layers and a recurrent layer, whose gate matrices
    are stacked in one tensor, go to the auxiliary optimizer."""
    agent = make_cartpole_agent(optimizer='muon', weight_decay=0.01)
    muon, others, rest = group_names(agent.optimizer, agent.model)
    assert muon == ['a2c_network.actor_mlp.2.weight', 'a2c_network.critic_mlp.2.weight']
    assert others == ['a2c_network.actor_mlp.0.weight', 'a2c_network.critic_mlp.0.weight',
                      'a2c_network.value.weight', 'a2c_network.logits.weight']
    assert all(name.endswith('.bias') for name in rest)
    assert optimizers.describe(agent.optimizer, 0.01).startswith(
        'Muon on 2 tensors (2,048 values), AdamW on 10 tensors (483 values); weight decay 0.01 on 6 of 12 tensors')
    # one hidden layer leaves Muon nothing, and the run stops at start
    with pytest.raises(ValueError, match="optimizer 'muon' has no weight to update here"):
        ppo.make_agent(tmp_path, optimizer='muon')
    from tests.test_ppo_masking import make_ppo_agent
    recurrent, _ = make_ppo_agent(rnn=True, optimizer=EVERY_MATRIX, train_dir=str(tmp_path))
    stacks = [name for name in group_names(recurrent.optimizer, recurrent.model)[0] if 'rnn' in name]
    assert stacks == ['a2c_network.rnn.rnn.weight_ih_l0', 'a2c_network.rnn.rnn.weight_hh_l0']


@pytest.mark.parametrize('options, hidden', [
    ({}, ['2.weight', '4.weight']), ({'norm_func_name': 'layer_norm'}, ['3.weight', '6.weight']),
    ({'norm_func_name': 'layer_norm', 'norm_only_first_layer': True}, ['3.weight', '5.weight']),
    ({'d2rl': True}, ['linears.1.weight', 'linears.2.weight']),
], ids=['plain', 'normalized', 'first layer normalized', 'd2rl'])
def test_the_mlp_builders_name_the_layers_after_the_first(options, hidden):
    mlp = NetworkBuilder.BaseNetwork()._build_mlp(6, [8, 8, 8], 'elu', torch.nn.Linear, **options)
    assert group_names(build_optimizer('muon', mlp, 1e-3), mlp)[0] == hidden
    if isinstance(mlp, torch.nn.Sequential):  # with a head of a network's own, as the SAC networks add theirs
        longer = torch.nn.Sequential(*mlp.children(), torch.nn.Linear(8, 2))
        assert group_names(build_optimizer('muon', longer, 1e-3), longer)[0] == hidden
    compiled = torch.compile(mlp)
    for module, prefix in ((compiled, '_orig_mod.'), (torch.nn.Sequential(compiled), '0._orig_mod.')):
        with warnings.catch_warnings():
            warnings.simplefilter('error')  # the wrapper shows the names of the module in it as its own
            optimizer = build_optimizer('muon', module, 1e-3)
        assert group_names(optimizer, module)[0] == [prefix + name for name in hidden]


@pytest.mark.parametrize('d2rl', [False, True])
def test_an_mlp_without_layers_leaves_muon_nothing(d2rl):
    """units: [], as the minigrid configs have it: the heads after it are not hidden layers."""
    network = torch.nn.Sequential(NetworkBuilder.BaseNetwork()._build_mlp(6, [], 'elu', torch.nn.Linear, d2rl=d2rl),
                                  torch.nn.Linear(6, 2))
    with pytest.raises(ValueError, match='has no weight to update here'):
        build_optimizer('muon', network, 1e-3)


@pytest.mark.parametrize('spec', [EVERY_MATRIX, {'name': 'muon', 'exclude': [r'\.(mu|value)\.'],
                                                 'aux': {'name': 'adamw', 'betas': [0.9, 0.95]}}],
                         ids=['every matrix', 'mapping'])
def test_ppo_trains_and_restores_with_muon(tmp_path, spec):
    ppo.assert_trains_and_restores(tmp_path, spec)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_ppo_fp16_trains_with_muon():
    ppo.assert_fp16_trains(EVERY_MATRIX)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs 2 GPUs')
@pytest.mark.parametrize('grad_sync', ['ddp', 'flat_allreduce'])
def test_ppo_two_gpus_stay_identical_with_muon(tmp_path, grad_sync):
    """Each GPU computes the orthogonalized updates itself, and nothing averages them afterwards."""
    ppo.assert_two_gpus_stay_identical(tmp_path, EVERY_MATRIX, grad_sync)


# docs/OPTIMIZERS.md


def test_docs_list_the_settings_of_muon_with_their_defaults():
    text = optimizers_md()
    table = text[text.index('| Setting | Default | Meaning |'):text.index('Limits:')]
    documented = dict([cell.strip('` ') for cell in line.split('|')[1:3]] for line in table.splitlines()
                      if line.startswith('| `'))
    assert list(documented) == list(config_settings('muon'))
    defaults = Muon([torch.nn.Parameter(torch.zeros(2, 2))], 1e-3).defaults
    assert {name: str(defaults[name]).lower() for name in documented if name in defaults} == \
        {name: default for name, default in documented.items() if name in defaults}
    assert (documented['exclude'], documented['aux']) == ('none', 'adamw')
