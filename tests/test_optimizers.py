"""rl_games.algos_torch.optimizers: the registry and the builder (every torch built-in from a name and from a
mapping, the default adam as the algorithms built it, the param group layout, unknown names and settings, YAML
numbers), the marks that keep a tensor from decaying, set_weight_decay and load_state (the config's settings,
other layouts, other rules), a step after one the gradient scaler skipped, and docs/OPTIMIZERS.md against the
registry. Muon and the combined optimizer are in tests/test_muon.py."""
import copy
import os
import re
import types
import warnings

import pytest
import torch
import yaml

from rl_games.algos_torch import optimizers
from rl_games.algos_torch.optimizers import build_optimizer, load_state

BUILTINS = ['adam', 'adamw', 'nadam', 'radam', 'sgd']
MAPPINGS = [
    {'name': 'adam', 'betas': [0.8, 0.95], 'eps': 1e-6},
    {'name': 'adamw', 'betas': [0.8, 0.95], 'fused': False},
    {'name': 'nadam', 'momentum_decay': 0.01, 'decoupled_weight_decay': True},
    {'name': 'radam', 'betas': [0.8, 0.95], 'decoupled_weight_decay': True},
    {'name': 'sgd', 'momentum': 0.9, 'nesterov': True},
]


@pytest.fixture(autouse=True)
def registry():
    """Tests that register an optimizer leave the registry as they found it."""
    before = dict(optimizers.OPTIMIZER_REGISTRY)
    yield
    optimizers.OPTIMIZER_REGISTRY.clear()
    optimizers.OPTIMIZER_REGISTRY.update(before)


class Network(torch.nn.Sequential):
    """Linear, layer norm, linear, a 1x1 convolution, linear: 2-D weights, a 3-D weight, gains and biases."""

    def __init__(self):
        super().__init__(torch.nn.Linear(6, 8), torch.nn.LayerNorm(8), torch.nn.Linear(8, 8),
                         torch.nn.Conv1d(8, 8, 1), torch.nn.Linear(8, 3))

    def forward(self, x):
        x = self[2](self[1](self[0](x)))
        return self[4](self[3](x.unsqueeze(-1)).squeeze(-1))


WEIGHTS = ['0.weight', '2.weight', '3.weight', '4.weight']
REST = ['0.bias', '1.weight', '1.bias', '2.bias', '3.bias', '4.bias']


def network(dtype=torch.float32):
    torch.manual_seed(0)
    return Network().to(dtype)


class FixedNorm(torch.nn.Module):
    """A weight whose rows a projection sets to unit norm after every step, as the flash_sac layers do."""

    fixed_norm = ('weight',)

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(4, 4), dim=-1))


def set_gradients(module, seed):
    generator = torch.Generator().manual_seed(seed)
    for p in module.parameters():
        p.grad = torch.randn(p.shape, generator=generator, dtype=p.dtype)


def group_names(optimizer, module):
    names = {id(p): name for name, p in module.named_parameters()}
    return [[names[id(p)] for p in group['params']] for group in optimizer.param_groups]


def values(module):
    return [p.detach().clone() for p in module.parameters()]


def assert_same_state_dicts(a, b):
    """The same param groups and the same per-parameter state, whatever the order of the entries."""
    assert repr(a['param_groups']) == repr(b['param_groups'])
    assert sorted(a['state']) == sorted(b['state'])
    assert all(repr(a['state'][i]) == repr(b['state'][i]) for i in a['state'])


def assert_builds_steps_and_restores(spec):
    """The optimizer steps, and a second one that loads its saved state goes on exactly as the first."""
    first, second = network(), network()
    optimizer = build_optimizer(spec, first, 1e-2, 0.01, fused=True)
    assert isinstance(optimizer, torch.optim.Optimizer)
    start = values(first)
    for seed in range(3):
        set_gradients(first, seed)
        optimizer.step()
    assert all(not torch.equal(a, b) for a, b in zip(start, first.parameters()))
    assert all(torch.isfinite(p).all() for p in first.parameters())

    saved = copy.deepcopy(optimizer.state_dict())
    second.load_state_dict(first.state_dict())
    restored = build_optimizer(spec, second, 1e-2, 0.01, fused=True)
    assert load_state(restored, saved) == []
    assert_same_state_dicts(restored.state_dict(), optimizer.state_dict())
    for seed in range(3, 6):
        for module, opt in ((first, optimizer), (second, restored)):
            set_gradients(module, seed)
            opt.step()
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))


def assert_a_skipped_first_step_leaves_nothing(spec):
    """The gradient scaler's scale starts at 65,536, so the first steps are often skipped: the next step must be the
    first one of a fresh optimizer. A CPU scaler stands in for fp16 on CUDA."""
    module, fresh = network(), network()
    optimizer, reference = (build_optimizer(spec, m, 1e-2, 0.01, fused=True) for m in (module, fresh))
    scaler = torch.amp.GradScaler('cpu', init_scale=4.0)
    scaler.scale(torch.ones(()))  # creates the scale tensor
    for poisoned in (True, False):
        set_gradients(module, 0)
        for p in module.parameters():
            p.grad.mul_(scaler.get_scale())
        if poisoned:
            module[0].weight.grad[0, 0] = float('inf')
        scaler.step(optimizer)
        scaler.update()
    assert scaler.get_scale() == 2.0
    set_gradients(fresh, 0)
    reference.step()
    assert all(torch.equal(p, q) for p, q in zip(module.parameters(), fresh.parameters()))


# the registry and the builder


@pytest.mark.parametrize('spec', BUILTINS + MAPPINGS, ids=lambda spec: spec if isinstance(spec, str) else 'mapping')
def test_builtin_builds_steps_and_restores(spec):
    assert_builds_steps_and_restores(spec)


def test_mapping_settings_reach_the_optimizer():
    module = network()
    groups = build_optimizer(MAPPINGS[0], module, 1e-3).param_groups
    assert tuple(groups[0]['betas']) == (0.8, 0.95) and groups[0]['eps'] == 1e-6
    sgd = build_optimizer(MAPPINGS[4], module, 1e-3)
    assert all(group['momentum'] == 0.9 and group['nesterov'] for group in sgd.param_groups)
    # any mapping will do, not only a dict
    proxy = build_optimizer(types.MappingProxyType(MAPPINGS[4]), module, 1e-3)
    assert type(proxy) is torch.optim.SGD and proxy.param_groups[0]['momentum'] == 0.9


@pytest.mark.parametrize('spec, message', [
    ('lion', "unknown optimizer 'lion'; registered: "),
    ({'name': 'adamw', 'momentum': 0.9}, "'adamw' has no setting momentum; it takes: betas, eps, fused"),
    ({'name': 'sgd', 'betas': [0.9, 0.99], 'eps': 1e-8}, "'sgd' has no setting betas, eps; it takes: momentum"),
    ({'name': 'adam', 'weight_decay': 0.01}, "no setting weight_decay.*weight decay have their own config keys"),
    ({'momentum': 0.9}, "optimizer must be a name or a mapping with 'name'"),
    (['adam'], "optimizer must be a name or a mapping with 'name'"),
])
def test_unknown_names_and_settings_are_refused(spec, message):
    with pytest.raises(ValueError, match=message):
        build_optimizer(spec, network(), 1e-3, 0.01)


def test_yaml_numbers_without_a_dot_are_numbers():
    """PyYAML reads 1e-6 as a string; the shipped configs write numbers that way."""
    assert [optimizers.number(v) for v in ('1e-6', '2e1', '1.0e6', '-3E-2', ' 5e-1 ')] == [1e-6, 20.0, 1e6, -0.03, 0.5]
    assert [optimizers.number(v) for v in ('adamw', '0', '1e', 0, 0.5, None, True)] == ['adamw', '0', '1e', 0, 0.5,
                                                                                         None, True]
    assert optimizers.number(['9e-1', 0.95]) == [0.9, 0.95] and type(optimizers.number(0)) is int
    module = network()
    for text, key, value in (('{name: adamw, eps: 1e-6}', 'eps', 1e-6),
                             ('{name: sgd, momentum: 9e-1}', 'momentum', 0.9),
                             ('{name: nadam, momentum_decay: 4e-3}', 'momentum_decay', 0.004),
                             ('{name: adamw, betas: [9e-1, 0.95]}', 'betas', (0.9, 0.95))):
        spec = yaml.safe_load(text)
        assert any(isinstance(v, str) or isinstance(v, list) and isinstance(v[0], str) for v in spec.values() if
                   v != spec['name'])
        optimizer = build_optimizer(spec, module, 1e-3, 0.01)
        got = optimizer.param_groups[0][key]
        assert (tuple(got) if key == 'betas' else got) == value
        set_gradients(module, 0)
        optimizer.step()


@pytest.mark.parametrize('spec, message', [
    ({'name': 'adamw', 'eps': 'tiny'}, r"optimizer 'adamw' \(eps: 'tiny'\) cannot be built: "),
    ({'name': 'adam', 'betas': [1.5, 0.9]}, r"optimizer 'adam' \(betas: \[1.5, 0.9\]\) cannot be built: Invalid beta"),
    ({'name': 'sgd', 'momentum': -1.0}, r"optimizer 'sgd' \(momentum: -1.0\) cannot be built: Invalid momentum"),
    ({'name': 'adamw', 'betas': [0.9]}, r"optimizer 'adamw' \(betas: \[0.9\]\) cannot be built: "),
])
def test_a_construction_error_names_the_optimizer_and_its_settings(spec, message):
    for weight_decay in (0.0, 0.01):
        with pytest.raises(ValueError, match=message):
            build_optimizer(spec, network(), 1e-3, weight_decay)


@pytest.mark.parametrize('weight_decay', [-0.01, float('nan'), 'much', [0.01], None])
def test_weight_decay_must_be_a_number_from_zero(weight_decay):
    for spec in ('adamw', None):
        with pytest.raises(ValueError, match='weight decay must be a number >= 0'):
            build_optimizer(spec, network(), 1e-3, weight_decay)


def test_split_layout_names_and_marks_the_groups():
    """torch keeps the names of a group built from (name, tensor) pairs, in the group and in its state dict."""
    module = network()
    for spec, rule in (('adamw', None), ('nadam', 'nadam'), ('radam', 'radam'), ('sgd', 'sgd')):
        optimizer = build_optimizer(spec, module, 1e-3, 0.01)
        decay, no_decay = optimizer.param_groups
        assert group_names(optimizer, module) == [WEIGHTS, REST] == [decay['param_names'], no_decay['param_names']]
        assert [g['param_names'] for g in optimizer.state_dict()['param_groups']] == [WEIGHTS, REST]
        assert (decay['weight_decay'], no_decay['weight_decay']) == (0.01, 0.0)
        assert 'no_decay' not in decay and no_decay['no_decay'] is True
        assert decay.get('rule') == no_decay.get('rule') == rule
    # the default adam: split when a decay is asked for without decay_all, else one unnamed group
    optimizer = build_optimizer('adam', module, 1e-3, 0.01)
    assert group_names(optimizer, module) == [WEIGHTS, REST] and 'rule' not in optimizer.param_groups[0]
    for optimizer in (build_optimizer('adam', module, 1e-3), build_optimizer('adam', module, 1e-3, 0.01, True)):
        group, = optimizer.param_groups
        assert not {'param_names', 'no_decay', 'rule'} & set(group)
    # every other optimizer is split without a decay too, so a decay written later finds its groups
    assert [g['weight_decay'] for g in build_optimizer('adamw', module, 1e-3).param_groups] == [0.0, 0.0]


def test_hints_reach_the_optimizers_that_take_them():
    """The algorithm's own settings (eps, betas, fused): dropped where an optimizer has none, under the config's."""
    module = network()
    hints = {'eps': 1e-08, 'betas': [0.5, 0.9], 'fused': True}
    adamw = build_optimizer('adamw', module, 1e-3, **hints)
    assert all(g['fused'] and tuple(g['betas']) == (0.5, 0.9) for g in adamw.param_groups)
    nadam = build_optimizer('nadam', module, 1e-3, **hints)
    assert all(tuple(g['betas']) == (0.5, 0.9) and g['eps'] == 1e-08 and 'fused' not in g for g in nadam.param_groups)
    assert all(not g['fused'] and 'betas' not in g for g in build_optimizer('sgd', module, 1e-3, **hints).param_groups)
    override = build_optimizer({'name': 'adamw', 'betas': [0.8, 0.95], 'fused': False}, module, 1e-3, **hints)
    assert all(tuple(g['betas']) == (0.8, 0.95) and not g['fused'] for g in override.param_groups)


def test_register_optimizer():
    module = network()
    optimizers.register_optimizer('rmsprop', torch.optim.RMSprop, settings=('alpha', 'momentum'))
    optimizer = build_optimizer({'name': 'rmsprop', 'alpha': 0.9}, module, 1e-3, 0.01, eps=1e-8, fused=True)
    assert type(optimizer) is torch.optim.RMSprop
    groups = [(g['alpha'], g['weight_decay'], g['rule']) for g in optimizer.param_groups]
    assert groups == [(0.9, 0.01, 'rmsprop'), (0.9, 0.0, 'rmsprop')]
    with pytest.raises(ValueError, match="'rmsprop' has no setting beta; it takes: alpha, momentum"):
        build_optimizer({'name': 'rmsprop', 'beta': 0.9}, module, 1e-3)
    with pytest.raises(ValueError, match='registered: adam, adamw, .*rmsprop, sgd'):
        build_optimizer('lion', module, 1e-3)
    # without a settings list every config setting goes to the factory, and the algorithm's own do not
    optimizers.register_optimizer('adagrad', torch.optim.Adagrad)
    adagrad = build_optimizer({'name': 'adagrad', 'lr_decay': 0.1}, module, 1e-3, betas=[0.5, 0.9], fused=True)
    group, = adagrad.param_groups[:1]
    assert group['lr_decay'] == 0.1 and not group.get('fused') and 'betas' not in group
    # a second registration under a name replaces the first
    optimizers.register_optimizer('rmsprop', torch.optim.SGD, settings=('momentum',))
    assert type(build_optimizer('rmsprop', module, 1e-3)) is torch.optim.SGD


def test_an_optimizer_by_its_import_path():
    """Any optimizer class without a registration, as `stop_fn` names a function: 'package.module.Class' or
    'package.module:Class'."""
    module = network()
    for path in ('torch.optim.RMSprop', 'torch.optim:RMSprop'):
        optimizer = build_optimizer({'name': path, 'alpha': 0.9}, module, 1e-3, 0.01, eps=1e-6, fused=True)
        assert type(optimizer) is torch.optim.RMSprop and group_names(optimizer, module) == [WEIGHTS, REST]
        # the config's settings reach it, the algorithm's own (here eps) do not
        assert [(g['alpha'], g['eps'], g['weight_decay'], g['rule']) for g in optimizer.param_groups] == \
            [(0.9, 1e-8, 0.01, 'torch.optim.rmsprop'), (0.9, 1e-8, 0.0, 'torch.optim.rmsprop')]
    assert type(build_optimizer('torch.optim.Adamax', module, 1e-3)) is torch.optim.Adamax
    assert not optimizers.is_default('torch.optim.Adam')
    assert_builds_steps_and_restores({'name': 'torch.optim.RMSprop', 'momentum': 0.9})
    # amsgrad is a setting of torch's Adam that the built-in adam does not list
    assert_builds_steps_and_restores({'name': 'torch.optim.Adam', 'amsgrad': True, 'fused': True})
    # a registered name with a dot goes before an import
    optimizers.register_optimizer('My.SGD', torch.optim.SGD, settings=('momentum',))
    assert type(build_optimizer('My.SGD', module, 1e-3)) is torch.optim.SGD


@pytest.mark.parametrize('spec, message', [
    ('torch.optim.RMSprob', "optimizer 'torch.optim.RMSprob' cannot be imported: module 'torch.optim' has no attribute"),
    ('no_such_package.Lion', "optimizer 'no_such_package.Lion' cannot be imported: No module named 'no_such_package'"),
    (':Lion', "optimizer ':Lion' cannot be imported: Empty module name"),
    ({'name': 'torch.optim.RMSprop', 'alhpa': 0.9}, r"optimizer 'torch.optim.RMSprop' \(alhpa: 0.9\) cannot be built: "),
    ({'name': 'torch.optim.RMSprop', 'weight_decay': 0.1}, 'takes no lr or weight_decay here. .* their own config keys'),
    ('torch.optim.LBFGS', "optimizer 'torch.optim.LBFGS' .no settings. cannot be built: LBFGS doesn't support per-"),
])
def test_an_import_path_that_does_not_work_stops_at_start(spec, message):
    with pytest.raises(ValueError, match=message):
        build_optimizer(spec, network(), 1e-3, 0.01)


def test_a_registered_name_is_not_case_sensitive():
    """The config's name is lowercased, so a name and a rule registered with capitals are too."""
    module = network()
    optimizers.register_optimizer('RMSprop', torch.optim.RMSprop, settings=('alpha', 'momentum'))
    for spec in ('RMSprop', 'rmsprop', {'name': 'RMSprop'}):
        optimizer = build_optimizer(spec, module, 1e-3)
        assert type(optimizer) is torch.optim.RMSprop and optimizer.param_groups[0]['rule'] == 'rmsprop'
    optimizers.register_optimizer('Adam_Weights', torch.optim.Adam, settings=('betas', 'eps', 'fused'), rule='Adam')
    default = build_optimizer(None, module, 1e-3, 0.01, decay_all=True, eps=1e-08, fused=True)
    set_gradients(module, 0)
    default.step()
    optimizer = build_optimizer('adam_weights', module, 1e-3, 0.01, eps=1e-08, fused=True)
    assert load_state(optimizer, copy.deepcopy(default.state_dict())) == [] and len(optimizer.state) == 10


def test_a_weight_decay_on_an_optimizer_without_one_warns():
    """torch.optim.Rprop has no weight decay: the group key is kept and never read."""
    optimizers.register_optimizer('rprop', torch.optim.Rprop, settings=())
    with pytest.warns(UserWarning, match='Rprop has no weight_decay setting: the weight decay 0.01 is'):
        build_optimizer('rprop', network(), 1e-3, 0.01)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        build_optimizer('rprop', network(), 1e-3, 0.0)
        for spec in BUILTINS:
            build_optimizer(spec, network(), 1e-3, 0.01)


# the marks: no_weight_decay and fixed_norm


def test_no_weight_decay_takes_names_of_the_layers_own_parameters():
    class Stacked(torch.nn.Module):
        def __init__(self, names):
            super().__init__()
            self.no_weight_decay = names
            self.weight = torch.nn.Parameter(torch.zeros(3, 4, 4))
            self.gain = torch.nn.Parameter(torch.ones(3, 4))

    def split(names):
        decay, rest = optimizers.split_decay(torch.nn.Sequential(Stacked(names)))
        return [name for name, _ in decay], [name for name, _ in rest]

    for names in (('gain',), ['gain'], {'gain'}, lambda: {'gain'}):
        assert split(names) == (['0.weight'], ['0.gain'])
    for names in ('gain', True, 3):  # a string would be read letter by letter
        with pytest.raises(ValueError, match="no_weight_decay of Stacked '0' must be a tuple of parameter names"):
            split(names)
    # a layer of one's own may use the name for something else: a submodule, a tensor, a method with an argument
    for names in (torch.nn.LayerNorm(4), torch.tensor(1.0), torch.ones(2), lambda x: {'gain'}, [3]):
        with pytest.raises(ValueError, match="no_weight_decay of Stacked '0' must be a tuple of parameter names"):
            split(names)
    with pytest.warns(UserWarning, match=r"no_weight_decay of Stacked '0' names no parameter of it: \['gian'\]"):
        assert split(('gian',)) == (['0.weight', '0.gain'], [])
    with pytest.warns(UserWarning, match='names no parameter of it'):  # a method may name what a variant lacks
        assert split(lambda: {'gain', 'absent'}) == (['0.weight'], ['0.gain'])


@pytest.mark.parametrize('spec', BUILTINS + [{'name': 'nadam', 'decoupled_weight_decay': True}])
def test_a_fixed_norm_tensor_does_not_decay_under_any_optimizer(spec):
    """A weight that a projection sets back to its norm after every step: a decay coefficient must not move it.
    Without a loss gradient it stays where it is, while a free weight shrinks."""
    torch.manual_seed(0)
    module = torch.nn.Sequential(FixedNorm(), torch.nn.Linear(4, 4))
    optimizer = build_optimizer(spec, module, 1e-2, 0.1, fused=True)
    assert group_names(optimizer, module) == [['1.weight'], ['0.weight', '1.bias']]
    assert [(g['weight_decay'], bool(g.get('no_decay'))) for g in optimizer.param_groups] == [(0.1, False), (0.0, True)]
    fixed, free = module[0].weight.detach().clone(), module[1].weight.detach().clone()
    for _ in range(20):
        for p in module.parameters():
            p.grad = torch.zeros_like(p)
        optimizer.step()
    assert torch.equal(module[0].weight, fixed)
    assert module[1].weight.norm() < free.norm()


def test_set_weight_decay_keeps_the_marked_groups_at_zero():
    module = network()
    optimizer = build_optimizer('adamw', module, 1e-3, 0.01)
    assert optimizers.set_weight_decay(optimizer, 0.05) == [0.01]
    assert [g['weight_decay'] for g in optimizer.param_groups] == [0.05, 0.0]
    assert optimizers.set_weight_decay(optimizer, 0.05) == []
    legacy = build_optimizer(None, module, 1e-3, 0, decay_all=True)
    assert optimizers.set_weight_decay(legacy, 0.0) == [] and type(legacy.param_groups[0]['weight_decay']) is int
    assert optimizers.set_weight_decay(legacy, 0.01) == [0] and legacy.param_groups[0]['weight_decay'] == 0.01


# load_state


def stepped(spec, weight_decay=0.01, steps=3, module=None, **kwargs):
    module = module or network()
    optimizer = build_optimizer(spec, module, 1e-2, weight_decay, **kwargs)
    for seed in range(steps):
        set_gradients(module, seed)
        optimizer.step()
    return module, optimizer


def state_by_name(module, optimizer):
    return {name: optimizer.state[p] for name, p in module.named_parameters() if p in optimizer.state}


def assert_same_entries(saved, loaded, names):
    for name in names:
        assert saved[name].keys() == loaded[name].keys() and saved[name], name
        for key, value in saved[name].items():
            assert torch.equal(torch.as_tensor(value), torch.as_tensor(loaded[name][key])), (name, key)


@pytest.mark.parametrize('saved_layout, layout', [
    (dict(spec=None, weight_decay=1e-4, decay_all=True), dict(spec='adamw', weight_decay=0.01)),
    (dict(spec='adamw', weight_decay=0.01), dict(spec=None, weight_decay=1e-4, decay_all=True)),
    (dict(spec=None, weight_decay=0.0), dict(spec='adam', weight_decay=0.01)),
])
def test_load_state_into_another_layout_keeps_every_parameters_state(saved_layout, layout):
    """One unnamed group, matched by position in module order, into the named split, and back by name."""
    saved_module, saved_optimizer = stepped(**saved_layout)
    module, optimizer = stepped(steps=0, **layout)
    notes = load_state(optimizer, copy.deepcopy(saved_optimizer.state_dict()))
    assert [note for note in notes if 'not loaded' in note] == []
    loaded = state_by_name(module, optimizer)
    assert sorted(loaded) == sorted(WEIGHTS + REST)
    assert_same_entries(state_by_name(saved_module, saved_optimizer), loaded, loaded)
    set_gradients(module, 9)
    optimizer.step()  # the loaded state is one the optimizer can step with


def test_load_state_keeps_the_settings_of_the_config_and_the_lr_of_the_checkpoint():
    _, saved_optimizer = stepped({'name': 'adamw', 'betas': [0.9, 0.999]}, weight_decay=0.01)
    for group in saved_optimizer.param_groups:
        group['lr'] = 5e-4
    module = network()
    optimizer = build_optimizer({'name': 'adamw', 'betas': [0.8, 0.95], 'eps': 1e-6}, module, 1e-2, 0.03)
    notes = load_state(optimizer, copy.deepcopy(saved_optimizer.state_dict()))
    # one line per setting that is not the checkpoint's
    assert notes == ["the config changes the checkpoint's betas (0.9, 0.999) -> (0.8, 0.95)",
                     "the config changes the checkpoint's eps 1e-08 -> 1e-06"]
    decay, rest = optimizer.param_groups
    assert tuple(decay['betas']) == tuple(rest['betas']) == (0.8, 0.95) and decay['eps'] == rest['eps'] == 1e-6
    assert decay['lr'] == rest['lr'] == 5e-4
    # the weight decay of a group that decays is the checkpoint's until the algorithm writes its own
    assert (decay['weight_decay'], rest['weight_decay'], rest['no_decay']) == (0.01, 0.0, True)
    assert optimizers.set_weight_decay(optimizer, 0.03) == [0.01]
    # the same config: nothing to report
    same = build_optimizer({'name': 'adamw', 'betas': [0.9, 0.999]}, network(), 1e-2, 0.01)
    assert load_state(same, copy.deepcopy(saved_optimizer.state_dict())) == []


def test_load_state_of_a_checkpoint_from_before_fused_names_the_change():
    """Releases up to 1.6.1 built Adam without fused: the group setting is None in their checkpoints, False in
    one written under torch 1.13, and absent in one written under torch 1.12 or earlier."""
    _, saved_optimizer = stepped(None, weight_decay=0.0, decay_all=True, eps=1e-08, fused=True)
    for written in (None, False, 'no key'):
        saved = copy.deepcopy(saved_optimizer.state_dict())
        saved['param_groups'][0]['fused'] = written
        if written == 'no key':
            del saved['param_groups'][0]['fused']
        optimizer = build_optimizer(None, network(), 1e-2, 0.0, decay_all=True, eps=1e-08, fused=True)
        old = None if written == 'no key' else written
        assert load_state(optimizer, saved) == [f"the config changes the checkpoint's fused {old} -> True"]
        assert optimizer.param_groups[0]['fused'] is True


def test_a_learning_rate_saved_as_a_tensor_is_loaded_as_a_number():
    """update_cuda_graph keeps each group's rate in a tensor on its GPU, and the checkpoint has it so. A run without
    a captured update goes on with a number: a step that reads it on the host would wait for the GPU each time."""
    _, saved_optimizer = stepped('adamw')
    saved = copy.deepcopy(saved_optimizer.state_dict())
    for group in saved['param_groups']:
        group['lr'] = torch.tensor(3e-4)
    for spec in ('adamw', 'radam', 'sgd'):
        optimizer = build_optimizer(spec, network(), 1e-2, 0.01)
        load_state(optimizer, saved)
        assert all(type(group['lr']) is float for group in optimizer.param_groups)
        assert optimizer.param_groups[0]['lr'] == pytest.approx(3e-4)


def test_load_state_does_not_load_the_state_of_another_rule():
    saved_module, saved_optimizer = stepped('adamw')
    module = network()
    optimizer = build_optimizer({'name': 'sgd', 'momentum': 0.9}, module, 1e-2, 0.01)
    notes = load_state(optimizer, copy.deepcopy(saved_optimizer.state_dict()))
    assert notes == ["the checkpoint's optimizer state of 10 tensors (rule adam) is not loaded into SGD: they start "
                     "without it"]
    assert state_by_name(module, optimizer) == {}
    set_gradients(module, 0)
    optimizer.step()


def test_state_made_in_a_constructor_survives_a_restore_that_loads_none():
    """torch's Adagrad creates its state when it is built. A restore from another rule must leave that state in
    place: without it the first step fails on torch 2.7."""
    optimizers.register_optimizer('adagrad', torch.optim.Adagrad, settings=('lr_decay', 'eps'))
    _, saved_optimizer = stepped('adamw')
    module = network()
    optimizer = build_optimizer('adagrad', module, 1e-2, 0.01)
    notes = load_state(optimizer, copy.deepcopy(saved_optimizer.state_dict()))
    assert notes == ["the checkpoint's optimizer state of 10 tensors (rule adam) is not loaded into Adagrad: they "
                     "start without it"]
    assert all('sum' in optimizer.state[p] for p in module.parameters())
    set_gradients(module, 0)
    optimizer.step()


def test_a_restore_from_another_rule_into_an_optimizer_that_has_stepped_drops_its_own_state():
    """An in-process PBT transfer loads another member's state into an optimizer that has trained. Where the
    saved state is another rule's, the tensors start without state, as the note says: not with the moments this
    optimizer made before the transfer. Adagrad starts again from the state its constructor made."""
    _, saved_optimizer = stepped({'name': 'sgd', 'momentum': 0.9})
    module, optimizer = stepped('adamw', steps=2)
    assert len(state_by_name(module, optimizer)) == 10
    notes = load_state(optimizer, copy.deepcopy(saved_optimizer.state_dict()))
    assert notes == ["the checkpoint's optimizer state of 10 tensors (rule sgd) is not loaded into AdamW: they start "
                     "without it"]
    assert state_by_name(module, optimizer) == {}
    set_gradients(module, 0)
    optimizer.step()

    optimizers.register_optimizer('adagrad', torch.optim.Adagrad, settings=('lr_decay', 'eps'))
    _, saved_optimizer = stepped('adamw')
    module, optimizer = stepped('adagrad', steps=2)
    assert all(float(optimizer.state[p]['step']) == 2 and optimizer.state[p]['sum'].any() for p in module.parameters())
    for _ in range(2):  # the second restore must find the constructor's state untouched by the step between
        load_state(optimizer, copy.deepcopy(saved_optimizer.state_dict()))
        assert all(float(optimizer.state[p]['step']) == 0 and not optimizer.state[p]['sum'].any()
                   for p in module.parameters())
        set_gradients(module, 0)
        optimizer.step()


def test_a_registered_optimizer_with_state_of_other_shapes_restores():
    """Adafactor keeps (rows, 1) and (1, cols) factors per matrix: the shape check is for the built-in rules."""
    optimizers.register_optimizer('adafactor', torch.optim.Adafactor, settings=('beta2_decay', 'd'))
    saved_module, saved_optimizer = stepped('adafactor', steps=2)
    module = network()
    module.load_state_dict(saved_module.state_dict())
    optimizer = build_optimizer('adafactor', module, 1e-2, 0.01)
    assert load_state(optimizer, copy.deepcopy(saved_optimizer.state_dict())) == []
    for m, opt in ((saved_module, saved_optimizer), (module, optimizer)):
        set_gradients(m, 5)
        opt.step()
    assert all(torch.equal(a, b) for a, b in zip(saved_module.parameters(), module.parameters()))


def test_load_state_refuses_a_state_that_does_not_fit():
    module = network()
    optimizer = build_optimizer('adamw', module, 1e-3, 0.01)

    def state_of(other, spec=None):
        donor = build_optimizer(spec, other, 1e-3, 0.01 if spec else 0.0)
        set_gradients(other, 0)
        donor.step()
        return donor.state_dict()

    with pytest.raises(ValueError, match=r'param groups of \[2\] tensors without names; this network has 10 parameter '
                                         r'tensors, in groups of \[4, 6\]'):
        load_state(optimizer, state_of(torch.nn.Linear(4, 4)))
    with pytest.raises(ValueError, match=r"names other parameters than this network has: \['0.bias', '0.weight', "):
        load_state(optimizer, state_of(torch.nn.Linear(4, 4), 'adamw'))
    wider = torch.nn.Sequential(torch.nn.Linear(6, 9), torch.nn.LayerNorm(9), torch.nn.Linear(9, 9),
                                torch.nn.Conv1d(9, 9, 1), torch.nn.Linear(9, 3))
    for spec in (None, 'adamw'):
        with pytest.raises(ValueError, match='does not fit this network: a tensor of shape'):
            load_state(optimizer, state_of(wider, spec))
    mixed = state_of(network(), 'adamw')
    del mixed['param_groups'][1]['param_names']
    with pytest.raises(ValueError, match='names the parameters of some param groups only'):
        load_state(optimizer, mixed)


@pytest.mark.parametrize('factory', [torch.optim.Adam, torch.optim.Adagrad])
def test_a_fused_registered_optimizer_refuses_state_of_another_shape(factory):
    """torch's fused steps do not check the shape of the state (one of another shape corrupts memory), so
    load_state does, whatever name the optimizer is registered under."""
    optimizers.register_optimizer('own_name', factory, settings=('fused',))
    wider = torch.nn.Sequential(torch.nn.Linear(6, 9), torch.nn.Linear(9, 3))
    saved = build_optimizer('own_name', wider, 1e-3, 0.01, fused=True)
    set_gradients(wider, 0)
    saved.step()
    optimizer = build_optimizer('own_name', torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.Linear(8, 3)),
                                1e-3, 0.01, fused=True)
    assert all(group['fused'] for group in optimizer.param_groups)
    with pytest.raises(ValueError, match='does not fit this network: a tensor of shape'):
        load_state(optimizer, saved.state_dict())


def test_load_state_of_an_optimizer_built_elsewhere_is_torchs():
    module = network()
    optimizer = torch.optim.Adam(module.parameters(), 1e-3, weight_decay=0.01)
    saved = torch.optim.Adam(network().parameters(), 5e-4, betas=(0.8, 0.9), weight_decay=0.05).state_dict()
    assert load_state(optimizer, saved) == []
    group, = optimizer.param_groups
    assert (group['lr'], group['betas'], group['weight_decay']) == (5e-4, (0.8, 0.9), 0.05)


# the gradient scaler


@pytest.fixture
def nan_in_uninitialized_memory():
    """torch then fills the memory of torch.empty_like with nan instead of leaving what was there."""
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(before)


@pytest.mark.parametrize('spec', BUILTINS + [{'name': 'sgd', 'momentum': 0.9}], ids=str)
def test_the_step_after_a_skipped_first_step_is_a_first_step(spec, nan_in_uninitialized_memory):
    """torch's fused SGD would fail here: it keeps momentum buffers that it only allocated."""
    assert_a_skipped_first_step_leaves_nothing(spec)


# docs/OPTIMIZERS.md

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs')


def optimizers_md():
    with open(os.path.join(DOCS, 'OPTIMIZERS.md')) as f:
        return f.read()


def config_settings(name):
    """The settings the config may give the optimizer ``name``."""
    entry = optimizers.OPTIMIZER_REGISTRY[name]
    return entry.settings + (('exclude', 'aux') if entry.matrices_only else ())


def test_docs_list_every_builtin_with_its_settings():
    text = optimizers_md()
    table = text[text.index('## Built in'):text.index('## Param groups')]
    rows = {cells[0].strip('` '): cells[2] for cells in
            (line.strip('|').split('|') for line in table.splitlines() if line.startswith('| `'))}
    assert sorted(rows) == sorted(optimizers.OPTIMIZER_REGISTRY)
    for name in optimizers.OPTIMIZER_REGISTRY:
        assert re.findall(r'`(\w+)`', rows[name]) == list(config_settings(name)), name


def test_docs_examples_build():
    text = optimizers_md()
    for block in re.findall(r'```python\n(.*?)```', text, re.S):  # the registration examples
        exec(block, {})
    blocks = re.findall(r'```yaml\n(.*?)```', text, re.S)
    assert len(blocks) >= 4
    for block in blocks:
        config = yaml.safe_load(block)['config']
        spec = config['optimizer']
        if isinstance(spec, dict):  # exclude patterns name the layers of rl_games' networks, not of this one
            spec = {key: value for key, value in spec.items() if key != 'exclude'}
        optimizer = build_optimizer(spec, network(), 1e-3, optimizers.number(config.get('weight_decay', 0.0)),
                                    decay_all=True)
        assert isinstance(optimizer, torch.optim.Optimizer)


def test_docs_links_resolve():
    text = optimizers_md()
    for path, anchor in re.findall(r'\]\(([^)#]+\.md)(#[^)]*)?\)', text):
        with open(os.path.join(DOCS, path)) as f:
            other = f.read()
        if anchor:
            headings = [re.sub(r'[^a-z0-9 -]', '', h.lower()).replace(' ', '-') for h in
                        re.findall(r'^#+ (.*)$', other, re.M)]
            assert anchor[1:] in headings, (path, anchor)
    with open(os.path.join(DOCS, 'CONFIG_PARAMS.md')) as f:
        assert 'OPTIMIZERS.md' in f.read()
