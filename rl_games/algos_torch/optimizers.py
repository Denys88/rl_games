"""Optimizers by name: a registry of factories and the one builder every algorithm calls. The config forms, the
settings, which tensors decay and what a restore keeps are in docs/OPTIMIZERS.md.

Muon is written for this package after Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker
Newhouse and Jeremy Bernstein, "Muon: An optimizer for hidden layers in neural networks",
https://kellerjordan.github.io/posts/muon/, the reference code https://github.com/KellerJordan/Muon (MIT licence,
Copyright (c) 2024 Keller Jordan) and ``torch.optim.Muon``. That class is not used because torch has it only from 2.9,
and because it iterates in bfloat16 on every device (see orthogonalize).
"""
import copy
import importlib
import inspect
import math
import numbers
import re
import warnings
from collections import namedtuple
from collections.abc import Mapping

import torch

# for scripts outside this package; the other functions serve the algorithms
__all__ = ['register_optimizer', 'build_optimizer', 'load_state', 'set_in_groups', 'Muon']

OPTIMIZER_REGISTRY = {}
_Entry = namedtuple('_Entry', 'factory settings rule matrices_only')

# settings of an optimizer for matrices only, read by the builder
_MATRIX_SETTINGS = ('exclude', 'aux')


def register_optimizer(name, factory, settings=None, rule=None, matrices_only=False):
    """Register ``factory(params, lr, **settings) -> torch.optim.Optimizer`` under ``name``.

    ``params`` is what torch optimizers take: a list of tensors, or of param groups whose ``params`` are
    (name, tensor) pairs, with ``weight_decay`` and for some the ``no_decay`` mark (a torch optimizer keeps keys
    it does not know). ``settings``: the names the factory accepts from the config, checked at start, and from
    the algorithm (eps, betas, fused, where listed); None passes every config setting on unchecked and nothing
    else. ``rule``: the name of the update rule whose per-parameter state the optimizer keeps, when that is
    another registered optimizer's (``adamw`` keeps ``adam``'s): a checkpoint's state is loaded only into the
    same rule. ``matrices_only``: the optimizer takes 2-D tensors only, as Muon does; the builder gives it the
    hidden layers and builds the auxiliary optimizer of the ``aux`` setting for the rest.
    """
    # the config's name is lowercased (_parse), so the registered name and the rule are too
    OPTIMIZER_REGISTRY[name.lower()] = _Entry(factory, None if settings is None else tuple(settings),
                                              (rule or name).lower(), matrices_only)


# PyYAML reads a float as a string when its mantissa has no dot or its exponent no sign: 1e-6, 2e1, 1.0e6
_YAML_FLOAT = re.compile(r'[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+$')


def number(value):
    """``value`` with the floats PyYAML left as strings converted, also inside a list; anything else as it is."""
    if isinstance(value, str) and _YAML_FLOAT.match(value.strip()):
        return float(value)
    if isinstance(value, (list, tuple)):
        return type(value)(number(item) for item in value)
    return value


def _parse(spec):
    """(name, settings) of a config value: None (the default), a name, or a mapping with ``name``. A registered name
    comes back in lower case, any other as it is written."""
    if spec is None or isinstance(spec, str):
        spec = {'name': 'adam' if spec is None else spec}
    if not isinstance(spec, Mapping) or 'name' not in spec:
        raise ValueError(f"optimizer must be a name or a mapping with 'name', got {spec!r}")
    # exclude holds patterns and aux a spec of its own, parsed where it is used
    settings = {key: value if key in _MATRIX_SETTINGS else number(value) for key, value in spec.items()
                if key != 'name'}
    name = str(spec['name'])
    return name.lower() if name.lower() in OPTIMIZER_REGISTRY else name, settings


def is_default(spec):
    """True for the config values that build the default optimizer: none, or ``adam`` without settings."""
    name, settings = _parse(spec)
    return name == 'adam' and not settings


def _imported(path):
    """The entry of a class given by its import path, 'package.module.Class' or 'package.module:Class': it takes the
    config's settings unchecked and none of the algorithm's, and its state is loaded into the same class only."""
    module, _, name = path.replace(':', '.').rpartition('.')
    try:
        factory = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError, ValueError) as error:  # ValueError: no module before the class
        raise ValueError(f'optimizer {path!r} cannot be imported: {error}') from error
    return _Entry(factory, None, f'{module}.{name}'.lower(), False)


def _entry(name, settings):
    entry = OPTIMIZER_REGISTRY.get(name)
    if entry is None and ('.' in name or ':' in name):
        entry = _imported(name)
    if entry is None:
        raise ValueError(f"unknown optimizer {name!r}; registered: {', '.join(sorted(OPTIMIZER_REGISTRY))}. Any other "
                         f"class goes by its import path, for example torch.optim.RMSprop")
    if entry.settings is not None:
        allowed = entry.settings + (_MATRIX_SETTINGS if entry.matrices_only else ())
        unknown = sorted(set(settings) - set(allowed))
        if unknown:
            raise ValueError(f"optimizer {name!r} has no setting {', '.join(unknown)}; it takes: "
                             f"{', '.join(allowed)}. Learning rate and weight decay have their own config keys")
    elif {'lr', 'weight_decay'} & set(settings):  # the groups carry weight_decay: one given here would do nothing
        raise ValueError(f"optimizer {name!r} takes no lr or weight_decay here. Learning rate and weight decay have "
                         f"their own config keys")
    return entry


def _marked(module, attribute):
    """The parameters that submodules name in ``attribute``, by their names in ``module``. The attribute is a tuple of
    names of the submodule's own parameters, or a method that returns them (as timm's models have for
    ``no_weight_decay``)."""
    marked = set()
    for prefix, submodule in module.named_modules():
        # a module of torch.compile passes on the attributes of the one it wraps, which is among these modules too
        names = () if hasattr(submodule, '_orig_mod') else getattr(submodule, attribute, ())
        names = set(names() if callable(names) else names)
        own = dict(submodule.named_parameters(remove_duplicate=False)) if names else {}
        if not names <= own.keys():
            warnings.warn(f'{attribute} of {type(submodule).__name__} {prefix!r} names no parameter of it: '
                          f'{sorted(names - own.keys())}')
        marked.update(id(own[name]) for name in names & own.keys())
    # a tensor that modules share is listed here once, under its first name, whichever of them names it
    return {name for name, param in module.named_parameters() if id(param) in marked}


def _matrices(named, module, exclude):
    """The 2-D weights of ``named`` that an optimizer for matrices updates. Without ``exclude`` these are the hidden
    layers, which submodules name in ``hidden_weights`` (every one where no module has it): input layers and
    heads belong on the auxiliary optimizer. With it, every one whose name matches none of the patterns."""
    matrices = [(name, param) for name, param in named if param.ndim == 2]
    if exclude is None:
        if not any(hasattr(submodule, 'hidden_weights') for submodule in module.modules()):
            return matrices
        hidden = _marked(module, 'hidden_weights')
        return [(name, param) for name, param in matrices if name in hidden]
    try:
        patterns = [re.compile(pattern) for pattern in ([exclude] if isinstance(exclude, str) else exclude)]
    except (re.error, TypeError) as error:
        raise ValueError(f'exclude {exclude!r} must be regular expressions: {error}') from None
    return [(name, param) for name, param in matrices if not any(pattern.search(name) for pattern in patterns)]


def _construct(name, settings, params, lr, hints, **extra):
    """The optimizer ``name`` over ``params``, with its ``rule`` written into the param groups."""
    entry = _entry(name, settings)
    kwargs = {key: value for key, value in hints.items() if key in (entry.settings or ())}
    try:
        optimizer = entry.factory(params, lr, **{**kwargs, **settings, **extra})
    except (TypeError, ValueError, IndexError) as error:  # IndexError: betas with one value
        given = ', '.join(f'{key}: {value!r}' for key, value in {**kwargs, **settings}.items()) or 'no settings'
        raise ValueError(f'optimizer {name!r} ({given}) cannot be built: {error}') from error
    if entry.rule != 'adam':
        for group in optimizer.param_groups:
            group.setdefault('rule', entry.rule)
    # the group values that stay the config's on a restore: what the constructors take (AdamW gives Adam's its
    # decoupled_weight_decay). Any other is a value that the optimizer keeps itself, such as a step count
    optimizer._config_keys = {*settings, *(key for cls in type(optimizer).__mro__[:-1]
                                           for key in inspect.signature(cls).parameters)}
    return optimizer


def build_optimizer(spec, module, lr, weight_decay=0.0, adam_decays_all=False, **hints):
    """The optimizer the config asks for over ``module``'s parameters: one torch.optim.Optimizer.

    ``spec``: the config's ``optimizer`` value. ``module``: a network, or for the default ``adam`` also a list of
    (name, tensor) pairs. ``hints``: the settings the algorithm itself uses (eps, betas, fused); each reaches the
    optimizers that list it in their settings, and the config's settings override them. ``adam_decays_all``: under
    the default ``adam`` every parameter decays in one group, as PPO has always built it.

    A parameter that a submodule names in ``fixed_norm`` (its norm is set again by a projection after every
    step) does not decay, except with ``adam_decays_all``, and stays on the optimizer it would have had.
    """
    name, settings = _parse(spec)
    entry = _entry(name, settings)
    if not isinstance(weight_decay, numbers.Real) or not weight_decay >= 0:  # not >=: nan too
        raise ValueError(f'weight decay must be a number >= 0, got {weight_decay!r}')
    module = getattr(module, '_orig_mod', module)  # of torch.compile: a checkpoint holds the model's own names
    named = list(module.named_parameters() if isinstance(module, torch.nn.Module) else module)
    if name == 'adam' and (adam_decays_all or weight_decay == 0):
        extra = {'weight_decay': weight_decay} if adam_decays_all else {}
        optimizer = _construct(name, settings, [p for _, p in named], lr, hints, **extra)
    else:
        # weights have two or more dimensions; so do the gains and biases an ensemble stacks, named in no_weight_decay
        exempt = _marked(module, 'no_weight_decay')
        weights = [(n, p) for n, p in named if p.ndim >= 2 and n not in exempt]
        decaying = {n for n, _ in weights} - _marked(module, 'fixed_norm')
        name_of = {id(p): n for n, p in named}

        def member(name, settings, pairs):
            groups = [{'params': [pair for pair in pairs if pair[0] in decaying], 'weight_decay': weight_decay},
                      {'params': [pair for pair in pairs if pair[0] not in decaying], 'weight_decay': 0.0,
                       'no_decay': True}]
            built = _construct(name, settings, [group for group in groups if group['params']], lr, hints)
            for group in built.param_groups:  # a factory may hand its class the tensors without their names
                group.setdefault('param_names', [name_of[id(p)] for p in group['params']])
            if 'weight_decay' in built.defaults:  # torch's own (0.01 in AdamW) would go to a group that is added later
                built.defaults['weight_decay'] = weight_decay
            elif weight_decay > 0:  # Rprop: it would keep the key unread
                raise ValueError(f'optimizer {name!r} takes no weight decay, the config sets {weight_decay:g}')
            return built

        if entry.matrices_only:
            exclude, aux = settings.pop('exclude', None), settings.pop('aux', None)
            matrices = _matrices(weights, module, exclude)
            if not matrices:
                raise ValueError(f'optimizer {name!r} has no weight to update here (exclude: {exclude}). Without '
                                 f'exclude it takes the 2-D weights of hidden layers (in an MLP the layers after the '
                                 f'first), with exclude: [] every 2-D weight. A network without any needs '
                                 f'another optimizer (SAC: critic_optimizer: adamw)')
            taken = {n for n, _ in matrices}
            rest = [pair for pair in named if pair[0] not in taken]
            members = [member(name, settings, matrices)]
            if rest:
                members.append(member(*_parse('adamw' if aux is None else aux), rest))
            optimizer = Combined(members) if rest else members[0]
        else:
            optimizer = member(name, settings, named)
    optimizer._named_parameters = named
    # what the constructor made (Adagrad's sums): the start of a tensor whose saved state a restore does not load
    optimizer._built_state = {id(p): copy.deepcopy(entry) for p, entry in optimizer.state.items()}
    return optimizer


def set_in_groups(optimizer, key, value, built_only=False):
    """Write the algorithm's 'lr' or 'weight_decay' to the param groups; a group marked ``no_decay`` keeps its decay
    of 0. ``built_only``: leave out the groups that did not come from build_optimizer, which a subclass of an agent
    adds. Returns the values it replaced."""
    replaced, built = [], {id(param) for _, param in getattr(optimizer, '_named_parameters', ())} if built_only else ()
    for group in optimizer.param_groups:
        old = group.get(key)  # an optimizer built elsewhere may have no weight_decay (Rprop, LBFGS)
        if old == value or key == 'weight_decay' and group.get('no_decay'):
            continue
        if built_only and not built.issuperset(map(id, group['params'])):
            continue
        group[key] = value
        # a captured update saves its rate in 32 bits: that is no change of the config
        if old is not None and float(old) not in replaced and not math.isclose(float(old), value, rel_tol=1e-6):
            replaced.append(float(old))
    return replaced


def describe(optimizer, weight_decay):
    """'AdamW, weight decay 0.01 on 4 of 10 tensors (9,216 of 9,638 values)' for the start-up line; a combined
    optimizer names each member with its tensors first. ``weight_decay`` is the config's: on a network where no
    tensor takes it the line says '0.01 on 0 of 12 tensors'."""
    def count(groups):
        params = [p for group in groups for p in group['params']]
        return len(params), sum(p.numel() for p in params)

    def part(member):
        tensors, values = count(member.param_groups)
        return f"{type(member).__name__} on {tensors} tensor{'' if tensors == 1 else 's'} ({values:,} values)"

    combined = isinstance(optimizer, Combined)
    kind = ', '.join(map(part, optimizer.optimizers)) + ';' if combined else type(optimizer).__name__ + ','
    tensors, values = count(optimizer.param_groups)
    decayed, decayed_values = count(g for g in optimizer.param_groups if g.get('weight_decay', 0) > 0)
    return (f'{kind} weight decay {weight_decay:g} on {decayed} of {tensors} tensors '
            f'({decayed_values:,} of {values:,} values)')


def check_captured_update(optimizer, key='optimizer'):
    """Refuse an optimizer whose step cannot run inside a captured CUDA graph (SAC's update_cuda_graph). A replay runs
    no host code, and of the built-in optimizers only the fused Adam and AdamW read the learning rate and the gradient
    scaler's skip decision on the device: another would keep the values of the captured step."""
    if type(optimizer) not in (torch.optim.Adam, torch.optim.AdamW) or not all(
            group.get('fused') for group in optimizer.param_groups):
        raise ValueError(f'update_cuda_graph needs {key}: adam or adamw, and fused. Turn update_cuda_graph off for '
                         f'another optimizer')


# param group keys that are not settings of the optimizer
_NOT_SETTINGS = {'params', 'param_names', 'lr', 'weight_decay', 'no_decay', 'rule', 'capturable'}


def load_state(optimizer, saved):
    """Load a saved optimizer state dict into an optimizer of build_optimizer; returns notes for the log.

    torch's load_state_dict needs the saved param groups to match the optimizer's and takes every setting from them.
    Here the settings stay the config's, and a parameter finds its state by name. A state without names comes from the
    default ``adam``: one group in module order, or the same groups as in this optimizer, where that is one too. The
    learning rate and the weight decay become the checkpoint's, for the algorithm to continue or replace, and so do
    values an optimizer keeps itself. State of another update rule (Adam's moments for a Muon matrix) is not loaded.
    The shapes are not checked: load the network first, which refuses other shapes.
    """
    named = getattr(optimizer, '_named_parameters', None)
    if named is None:  # not built here: torch's own rule
        optimizer.load_state_dict(saved)
        return []
    saved_groups, params = saved['param_groups'], [p for group in optimizer.param_groups for p in group['params']]
    places = [(i, group) for group in saved_groups for i in group['params']]
    names, param_of = [name for group in saved_groups for name in group.get('param_names', ())], dict(named)
    for group in optimizer.param_groups:  # one may have been added since the build
        param_of.update(zip(group.get('param_names', ()), group['params']))
    if names:
        order = [param_of.get(name) for name in names]
    elif 'param_names' not in optimizer.param_groups[0] and (
            [len(group['params']) for group in saved_groups] == [len(g['params']) for g in optimizer.param_groups]):
        order = params
    else:  # in more than one group nothing says which tensor a state belongs to
        order = [param for _, param in named] if len(saved_groups) == 1 else []
    if len(order) != len(places) or sorted(map(id, order)) != sorted(map(id, params)):
        why = (f'names in one of them only: {sorted(set(names) ^ set(param_of))[:6]}' if names else
               'it holds no parameter names, and its param groups are not those of this optimizer')
        raise ValueError(f"the checkpoint's optimizer state holds {len(places)} tensors in {len(saved_groups)} param "
                         f"groups and does not fit this network's {len(params)} parameters: {why}")
    place = dict(zip(map(id, order), places))
    own = optimizer.state_dict()  # with the config's settings
    members = optimizer.optimizers if isinstance(optimizer, Combined) else [optimizer]
    config_keys = [member._config_keys for member in members for _ in member.param_groups]
    notes, dropped, rest = {}, {}, iter(params)
    rules, own_rules = ({group.get('rule', 'adam') for group in g} for g in (saved_groups, own['param_groups']))
    # a class may keep a value for all tensors under a key of its own (MADGRAD's step count)
    state = {key: value for key, value in saved['state'].items() if isinstance(key, str) and rules == own_rules}
    for group, from_config in zip(own['param_groups'], config_keys):
        rule = group.get('rule', 'adam')
        sources = {}  # the saved groups that hold these tensors
        for own_id, param in zip(group['params'], rest):
            saved_id, source = place[id(param)]
            sources[id(source)] = source
            entry, saved_rule = saved['state'].get(saved_id), source.get('rule', 'adam')
            if entry is not None and saved_rule != rule:
                dropped[saved_rule, rule] = dropped.get((saved_rule, rule), 0) + 1
                entry = None
            if entry is None:
                entry = copy.deepcopy(optimizer._built_state.get(id(param)))
            if entry:
                state[own_id] = entry
        sources = list(sources.values())
        for source in sources:
            for key, value in source.items():
                if key in _NOT_SETTINGS or source.get('rule', 'adam') != rule:
                    continue
                if key not in from_config:
                    group[key] = value
                    continue
                # as tuples: torch 2.7 keeps betas as the list it is given
                old, new = (tuple(v) if isinstance(v, list) else v for v in (value, group.get(key, value)))
                if old != new:
                    notes[f"the config changes the checkpoint's {key} {old} -> {new}"] = None
        if sources:  # a group added to the default adam may hold no tensor
            # a captured update (update_cuda_graph) saves its rate as a tensor on the saving GPU
            group['lr'] = float(sources[0]['lr'])
            if not group.get('no_decay'):
                group['weight_decay'] = next((s['weight_decay'] for s in sources if not s.get('no_decay')), 0.0)
    optimizer.load_state_dict({'state': state, 'param_groups': own['param_groups']})
    return [*notes, *(f"the checkpoint's optimizer state of {count} tensors is not loaded: it is {old}'s, not {new}'s"
                      for (old, new), count in dropped.items())]


class Combined(torch.optim.Optimizer):
    """Several optimizers over disjoint parameters as one optimizer object.

    ``param_groups`` lists the members' groups in order, as the same dicts, so a learning rate written to a group
    reaches its member; the per-parameter state is one dict shared with the members. state_dict, load_state_dict,
    zero_grad and GradScaler.step then work as for any optimizer. step() steps every member.
    """

    def __init__(self, optimizers):
        self.optimizers = list(optimizers)
        super().__init__([group for optimizer in self.optimizers for group in optimizer.param_groups], {})
        for optimizer in self.optimizers:
            self.state.update(optimizer.state)  # some optimizers create their state in the constructor (Adagrad)
            optimizer.state = self.state

    def __getstate__(self):
        return {**super().__getstate__(), 'optimizers': self.optimizers}

    def __setstate__(self, state):
        super().__setstate__(state)
        rest = list(self.param_groups)
        for optimizer in self.optimizers:
            # load_state_dict installs new group dicts and a new state dict: hand each member its own groups and
            # its own entries (Adagrad's __setstate__ reads the first entry it is given), then share the dict again
            groups = [rest.pop(0) for _ in optimizer.param_groups]
            own = {p: self.state[p] for group in groups for p in group['params'] if p in self.state}
            optimizer.__setstate__({'state': own, 'param_groups': groups})
            optimizer.state = self.state

    def add_param_group(self, param_group):
        if len(self.param_groups) == sum(len(optimizer.param_groups) for optimizer in self.optimizers):
            raise NotImplementedError('a combined optimizer takes no param group after it is built')
        super().add_param_group(param_group)

    def step(self, closure=None):
        loss = None if closure is None else torch.enable_grad()(closure)()
        for optimizer in self.optimizers:
            optimizer.step()
        return loss


def orthogonalize(matrix, steps=5, eps=1e-7):
    """An approximation of the nearest semi-orthogonal matrix, U V^T for the SVD U S V^T of ``matrix``.

    Newton-Schulz iteration: after the division by the Frobenius norm the singular values are in [0, 1], and each step
    maps a singular value x to a x + b x^3 + c x^5. The write-up chose the coefficients for the largest slope at zero
    whose iterates stay near 1 (it names [0.7, 1.3]) instead of converging to it. Five steps send every singular value
    above 0.002 of the Frobenius norm into [0.68, 1.21]; smaller ones get part of the way (0.001 to 0.47).

    On a GPU with bfloat16 it runs in that, as the reference code and torch.optim.Muon do. Elsewhere it keeps the
    matrix's dtype: in bfloat16 a CPU without instructions for it takes 5 times (64 x 64) to 80 times (512 x 512) as
    long.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    tall = matrix.shape[0] > matrix.shape[1]
    x = matrix.T if tall else matrix  # the Gram matrix below is the smaller of the two
    # a caller may step inside an autocast region: these products stay out of it
    with torch.autocast(matrix.device.type, enabled=False):
        x = x / (x.norm() + eps)
        if x.device.type == 'cuda' and torch.cuda.is_bf16_supported(including_emulation=False):
            x = x.bfloat16()
        else:
            # the row of a unit that gets no gradient any more shrinks at every step until its products are subnormal,
            # which an Intel CPU computes many times slower. An entry under 1e-12 is far below the rounding of a weight
            x = x.masked_fill(x.abs() < 1e-12, 0.0)
        for _ in range(steps):
            gram = x @ x.T
            x = torch.addmm(x, torch.addmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return (x.T if tall else x).to(matrix.dtype)


def _muon_scale(adjust_lr_fn, shape):
    rows, cols = shape
    if adjust_lr_fn == 'original':  # the reference code: unit spectral norm, more for tall matrices
        return math.sqrt(max(1.0, rows / cols))
    return 0.2 * math.sqrt(max(rows, cols))  # match_rms_adamw: an exactly semi-orthogonal update has RMS 0.2 lr


class Muon(torch.optim.Optimizer):
    """Muon for 2-D parameters: momentum whose update is orthogonalized before it is applied.

    For a matrix W with gradient G: M <- momentum M + (1 - momentum) G; the update is
    (1 - momentum) G + momentum M with ``nesterov``, else M; O = orthogonalize(update, ns_steps);
    W <- W (1 - lr weight_decay) - lr scale O, with lr = the group's ``lr`` times ``lr_scale`` and ``scale`` from
    ``adjust_lr_fn`` (_muon_scale). The settings are explained in docs/OPTIMIZERS.md.
    """

    def __init__(self, params, lr, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0,
                 adjust_lr_fn='match_rms_adamw', lr_scale=1.0):
        if adjust_lr_fn not in ('match_rms_adamw', 'original'):
            raise ValueError(f"adjust_lr_fn must be 'match_rms_adamw' or 'original', got {adjust_lr_fn!r}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f'momentum must be in [0, 1), got {momentum!r}')
        if ns_steps not in range(1, 100):
            raise ValueError(f'ns_steps must be an integer from 1 to 99, got {ns_steps!r}')
        if not 0.0 < lr_scale < math.inf:
            raise ValueError(f'lr_scale must be a number > 0, got {lr_scale!r}')
        super().__init__(params, {'lr': lr, 'momentum': momentum, 'nesterov': nesterov, 'ns_steps': int(ns_steps),
                                  'weight_decay': weight_decay, 'adjust_lr_fn': adjust_lr_fn, 'lr_scale': lr_scale})

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        for p in self.param_groups[-1]['params']:
            if p.ndim != 2:
                raise ValueError(f'Muon takes 2-D parameters, got one of shape {tuple(p.shape)}')

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else torch.enable_grad()(closure)()
        for group in self.param_groups:
            lr = float(group['lr']) * group['lr_scale']
            momentum = group['momentum']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(p)
                buffer = state['momentum_buffer']
                buffer.lerp_(p.grad, 1 - momentum)
                update = p.grad.lerp(buffer, momentum) if group['nesterov'] else buffer
                update = orthogonalize(update, group['ns_steps'])
                p.mul_(1 - lr * group['weight_decay'])
                p.add_(update, alpha=-lr * _muon_scale(group['adjust_lr_fn'], p.shape))
        return loss


# every optimizer but the default adam is built over param groups that carry their own weight_decay, so
# torch's defaults for it (0.01 in AdamW) never apply
register_optimizer('adam', torch.optim.Adam, settings=('betas', 'eps', 'fused'))
register_optimizer('adamw', torch.optim.AdamW, settings=('betas', 'eps', 'fused'), rule='adam')
register_optimizer('nadam', torch.optim.NAdam, settings=('betas', 'eps', 'momentum_decay', 'decoupled_weight_decay'))
register_optimizer('radam', torch.optim.RAdam, settings=('betas', 'eps', 'decoupled_weight_decay'))
# never fused: when the gradient scaler skips the first step, torch's fused SGD keeps momentum buffers it allocated
# and never wrote, and the next step reads them (https://github.com/pytorch/pytorch/issues/201615)
register_optimizer('sgd', torch.optim.SGD, settings=('momentum', 'dampening', 'nesterov'))
register_optimizer('muon', Muon, settings=('momentum', 'nesterov', 'ns_steps', 'adjust_lr_fn', 'lr_scale'),
                   matrices_only=True)
