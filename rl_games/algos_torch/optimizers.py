"""Optimizers by name: a registry of factories and the one builder every algorithm calls. The config forms, the
settings, which tensors decay and what a restore keeps are in docs/OPTIMIZERS.md.

Muon is written for this package after Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker
Newhouse and Jeremy Bernstein, "Muon: An optimizer for hidden layers in neural networks",
https://kellerjordan.github.io/posts/muon/, the reference code https://github.com/KellerJordan/Muon (MIT licence,
Copyright (c) 2024 Keller Jordan) and ``torch.optim.Muon``, which torch has from 2.9 (rl_games supports 2.7).
"""
import copy
import importlib
import math
import re
import warnings
from collections.abc import Mapping

import torch


class _Entry:
    def __init__(self, factory, settings, rule, matrices_only):
        self.factory, self.settings, self.rule, self.matrices_only = factory, settings, rule, matrices_only


# for scripts outside this package; the other functions serve the algorithms
__all__ = ['register_optimizer', 'build_optimizer', 'load_state', 'set_weight_decay', 'Muon']

OPTIMIZER_REGISTRY = {}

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
    same rule. ``matrices_only``: the optimizer takes 2-D tensors only, as Muon does; the builder gives it those
    and builds the auxiliary optimizer of the ``aux`` setting for the rest.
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


def _is_path(name):
    return '.' in name or ':' in name


def _parse(spec):
    """(name, settings) of a config value: None (the default), a name, or a mapping with ``name``. A name comes back
    in lower case, an import path as it is written."""
    if spec is None:
        return 'adam', {}
    if isinstance(spec, str):
        return spec if _is_path(spec) else spec.lower(), {}
    if not isinstance(spec, Mapping) or 'name' not in spec:
        raise ValueError(f"optimizer must be a name or a mapping with 'name', got {spec!r}")
    # exclude holds patterns and aux a spec of its own, parsed where it is used
    settings = {key: value if key in _MATRIX_SETTINGS else number(value) for key, value in spec.items()
                if key != 'name'}
    return _parse(str(spec['name']))[0], settings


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
    entry = OPTIMIZER_REGISTRY.get(name.lower())
    if entry is None and _is_path(name):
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
    elif {'lr', 'weight_decay'} & set(settings):  # the param groups carry both: a value given here would do nothing
        raise ValueError(f"optimizer {name!r} takes no lr or weight_decay here. Learning rate and weight decay have "
                         f"their own config keys")
    return entry


def _marked(module, attribute):
    """The parameters that submodules name in the class attribute ``attribute`` (a tuple of names of their own
    parameters, or a method that returns them), as names relative to ``module``."""
    marked = set()
    for prefix, submodule in module.named_modules():
        value = getattr(submodule, attribute, ())
        where = f'{type(submodule).__name__}' + (f' {prefix!r}' if prefix else '')
        try:
            names = value() if callable(value) and not isinstance(value, torch.nn.Module) else value
            names = None if isinstance(names, str) else list(names)
        except TypeError:  # the layer uses the name for something else: a flag, a submodule, a method with arguments
            names = None
        if names is None or not all(isinstance(name, str) for name in names):
            got = repr(value) if isinstance(value, (str, bool, int, float, type(None))) else type(value).__name__
            raise ValueError(f'{attribute} of {where} must be a tuple of parameter names, got {got}')
        own = dict(submodule.named_parameters())
        unknown = sorted(name for name in names if name not in own)
        if unknown:
            warnings.warn(f'{attribute} of {where} names no parameter of it: {unknown}')
        marked.update(f'{prefix}.{name}' if prefix else name for name in names)
    return marked


def split_decay(module):
    """(decay, rest): the module's named parameters that take weight decay and those that do not, each in
    module.named_parameters() order.

    Tensors with two or more dimensions decay (linear and convolution weights, embeddings); biases and
    normalization gains do not. A submodule names in ``no_weight_decay`` those of its own parameters that have
    two dimensions without being weights: an ensemble stacks its members' gains and biases as (members, dim).
    """
    exempt = _marked(module, 'no_weight_decay')
    decay, rest = [], []
    for name, param in module.named_parameters():
        (decay if param.ndim >= 2 and name not in exempt else rest).append((name, param))
    return decay, rest


def _groups(named, decaying, weight_decay):
    """Param groups over ``named`` (name, tensor) pairs: those named in ``decaying``, then the rest with weight
    decay 0 and the ``no_decay`` mark; a side without tensors gets no group."""
    groups = [{'params': [pair for pair in named if pair[0] in decaying], 'weight_decay': weight_decay},
              {'params': [pair for pair in named if pair[0] not in decaying], 'weight_decay': 0.0, 'no_decay': True}]
    return [group for group in groups if group['params']]


def _construct(name, settings, params, lr, hints, **extra):
    """The optimizer ``name`` over ``params``, with its ``rule`` written into the param groups."""
    entry = _entry(name, settings)
    kwargs = {key: value for key, value in hints.items() if key in (entry.settings or ())}
    try:
        optimizer = entry.factory(params, lr, **{**kwargs, **settings, **extra})
    except (TypeError, ValueError, IndexError) as error:  # IndexError: betas with one value
        given = ', '.join(f'{key}: {value!r}' for key, value in settings.items()) or 'no settings'
        raise ValueError(f'optimizer {name!r} ({given}) cannot be built: {error}') from error
    if entry.rule != 'adam':
        for group in optimizer.param_groups:
            group.setdefault('rule', entry.rule)
    return optimizer


def build_optimizer(spec, module, lr, weight_decay=0.0, decay_all=False, **hints):
    """The optimizer the config asks for over ``module``'s parameters: one torch.optim.Optimizer.

    ``spec``: the config's ``optimizer`` value. ``hints``: the settings the algorithm itself uses (eps, betas,
    fused); each reaches the optimizers that list it in their settings, and the config's settings override them.
    ``decay_all``: under the default ``adam`` every parameter decays in one group, as PPO has always built it.

    A parameter that a submodule names in ``fixed_norm`` (its norm is set again by a projection after every
    step) does not decay under any optimizer, and stays on the optimizer it would have had.
    """
    name, settings = _parse(spec)
    entry = _entry(name, settings)
    if not isinstance(weight_decay, (int, float)) or not weight_decay >= 0:  # not >=: nan too
        raise ValueError(f'weight decay must be a number >= 0, got {weight_decay!r}')
    named = list(module.named_parameters())
    if name == 'adam' and (decay_all or weight_decay == 0):
        extra = {'weight_decay': weight_decay} if decay_all else {}
        optimizer = _construct(name, settings, [p for _, p in named], lr, hints, **extra)
    else:
        decay, _ = split_decay(module)
        decaying = {n for n, _ in decay} - _marked(module, 'fixed_norm')
        members, own = [], named
        if entry.matrices_only:
            settings = dict(settings)
            exclude = settings.pop('exclude', None) or ()
            try:
                patterns = [re.compile(pattern) for pattern in ([exclude] if isinstance(exclude, str) else exclude)]
            except (re.error, TypeError) as error:
                raise ValueError(f'optimizer {name!r}: exclude {exclude!r} must be regular expressions: {error}')
            aux = settings.pop('aux', None)  # a key that is present without a value is the default too
            try:
                aux_name, aux_settings = _parse('adamw' if aux is None else aux)
                aux_entry = _entry(aux_name, aux_settings)
            except ValueError as error:  # the messages of the optimizer itself: say they are about aux
                raise ValueError(f'optimizer {name!r}: aux: {error}') from None
            if aux_entry.matrices_only:
                raise ValueError(f"optimizer {name!r}: aux must be an optimizer for every tensor, got {aux_name!r}")
            matrices = [(n, p) for n, p in decay if p.ndim == 2 and not any(r.search(n) for r in patterns)]
            if not matrices:
                raise ValueError(f"optimizer {name!r}: the network has no 2-D parameter left for it (exclude: "
                                 f"{[r.pattern for r in patterns]})")
            taken = {n for n, _ in matrices}
            members.append(_construct(name, settings, _groups(matrices, decaying, weight_decay), lr, hints))
            own = [pair for pair in named if pair[0] not in taken]
            name, settings = aux_name, aux_settings
        if own:
            members.append(_construct(name, settings, _groups(own, decaying, weight_decay), lr, hints))
        optimizer = members[0] if len(members) == 1 else Combined(members)
        for member in members:  # a torch optimizer keeps the group key and never reads it (Rprop)
            if weight_decay > 0 and 'weight_decay' not in member.defaults:
                warnings.warn(f'{type(member).__name__} has no weight_decay setting: the weight decay '
                              f'{weight_decay:g} is written to its param groups and not applied')
    optimizer._named_parameters = named
    # the state the constructor made (torch's Adagrad makes one): load_state puts it back where it drops a saved
    # state by rule, in place of what training has made of it since
    optimizer._built_state = {id(p): copy.deepcopy(entry) for p, entry in optimizer.state.items()}
    return optimizer


def set_weight_decay(optimizer, weight_decay):
    """Write the weight decay to every param group that decays; a group marked ``no_decay`` stays at 0.
    Returns the values it replaced."""
    replaced = []
    for group in optimizer.param_groups:
        current = group.get('weight_decay')  # an optimizer built elsewhere may have no such key (Rprop, LBFGS)
        if group.get('no_decay') or current == weight_decay:
            continue
        if current is not None and current not in replaced:
            replaced.append(current)
        group['weight_decay'] = weight_decay
    return replaced


def _members(optimizer):
    return getattr(optimizer, 'optimizers', None) or [optimizer]


def describe(optimizer, weight_decay):
    """'AdamW, weight decay 0.01 on 4 of 10 tensors (9,216 of 9,638 values)' for the start-up line; a combined
    optimizer names each member with its tensors first. ``weight_decay`` is the config's: on a network where no
    tensor takes it the line says '0.01 on 0 of 12 tensors'."""
    def count(params):
        return f"{len(params)} tensor{'' if len(params) == 1 else 's'} ({sum(p.numel() for p in params):,} values)"

    groups = optimizer.param_groups
    members = _members(optimizer)
    if len(members) > 1:
        kind = ', '.join(f"{type(m).__name__} on {count([p for g in m.param_groups for p in g['params']])}"
                         for m in members) + ';'
    else:
        kind = f'{type(optimizer).__name__},'
    decayed = [p for group in groups if group.get('weight_decay', 0) > 0 for p in group['params']]
    every = [p for group in groups for p in group['params']]
    return (f'{kind} weight decay {weight_decay:g} on {len(decayed)} of {len(every)} tensors '
            f'({sum(p.numel() for p in decayed):,} of {sum(p.numel() for p in every):,} values)')


def check_captured_update(optimizer, key='optimizer'):
    """Refuse an optimizer whose step cannot run inside a captured CUDA graph (SAC's update_cuda_graph).

    A captured update is replayed without its host code. torch's fused Adam and AdamW read the learning rate and
    the gradient scaler's skip decision on the device. Every other optimizer here either reads one of them on the
    host (GradScaler.step does so for an optimizer without ``_step_supports_amp_scaling``), which a replay would
    freeze at the captured value, or is not checked inside a capture.
    """
    adam = type(optimizer) in (torch.optim.Adam, torch.optim.AdamW)
    if not adam or not all(group.get('fused') for group in optimizer.param_groups):
        got = ' + '.join(type(member).__name__ for member in _members(optimizer))
        raise ValueError(
            f"update_cuda_graph needs {key}: adam or adamw (torch's fused implementation), got "
            f"{got}{' with fused off' if adam else ''}: a captured update is replayed "
            f"without its host code, and only the fused Adam and AdamW read the learning rate and the gradient "
            f"scaler's skip decision on the device. Turn update_cuda_graph off for this optimizer")


# group keys that are not the config's settings: a restore reports a change of any other key
_NOT_SETTINGS = ('params', 'param_names', 'lr', 'weight_decay', 'no_decay', 'rule', 'capturable')

# rules whose per-parameter state tensors have the parameter's shape: a restore checks it
_SHAPED_RULES = ('adam', 'nadam', 'radam', 'sgd', 'muon')


def load_state(optimizer, saved):
    """Load a saved optimizer state dict into an optimizer of build_optimizer; returns notes for the log.

    torch's load_state_dict takes every param group setting from the saved state and needs the saved groups to
    match the optimizer's. Here the settings stay the optimizer's own (the config's), except the learning rate
    and the weight decay of the groups that decay: those are the checkpoint's, for the algorithm to continue or
    replace. A setting that differs from the checkpoint's gets a note. The per-parameter state is matched by
    parameter name, or by position for a state without names (one group in module order, as the default layout
    saves it, or the optimizer's own layout), so a state saved under another layout loads. State saved by
    another rule (Adam's moments for a Muon matrix) is not loaded: that parameter starts with what the optimizer's
    constructor made for it, if anything, and a note says so.
    """
    named = getattr(optimizer, '_named_parameters', None)
    if named is None:  # not built here: torch's own rule
        optimizer.load_state_dict(saved)
        return []
    groups, saved_groups = optimizer.param_groups, saved['param_groups']
    sizes = [len(group['params']) for group in saved_groups]
    saved_ids = [i for group in saved_groups for i in group['params']]
    group_of = {i: group for group in saved_groups for i in group['params']}
    if all('param_names' in group for group in saved_groups):
        names = [name for group in saved_groups for name in group['param_names']]
        if sorted(names) != sorted(name for name, _ in named):
            raise ValueError("the checkpoint's optimizer state names other parameters than this network has: "
                             f"{sorted(set(names) ^ {name for name, _ in named})[:6]}")
        params = dict(named)
        saved_id = {id(params[name]): i for name, i in zip(names, saved_ids)}
    elif any('param_names' in group for group in saved_groups):
        raise ValueError("the checkpoint's optimizer state names the parameters of some param groups only")
    elif sizes == [len(group['params']) for group in groups]:
        saved_id = {id(p): i for p, i in zip((p for group in groups for p in group['params']), saved_ids)}
    elif len(sizes) == 1 and sizes[0] == len(named):
        saved_id = {id(p): i for (_, p), i in zip(named, saved_ids)}
    else:
        raise ValueError(f"the checkpoint's optimizer state has param groups of {sizes} tensors without names; "
                         f"this network has {len(named)} parameter tensors, in groups of "
                         f"{[len(group['params']) for group in groups]}")

    owner = {id(group): type(member).__name__ for member in _members(optimizer) for group in member.param_groups}
    state, new_groups, dropped, changed, index = {}, [], {}, [], 0
    for group in groups:
        rule = group.get('rule', 'adam')
        source, decay_source = saved_groups[0], None
        sources = []  # every saved group that gives this group a tensor: the first tensor may come from another rule
        ids = []
        for position, param in enumerate(group['params']):
            i = saved_id[id(param)]
            if position == 0:
                source = group_of[i]
            if not any(group_of[i] is seen for seen in sources):
                sources.append(group_of[i])
            if decay_source is None and not group_of[i].get('no_decay'):
                decay_source = group_of[i]  # the first tensor may be a bias, saved in a group that does not decay
            entry = saved['state'].get(i)
            saved_rule = group_of[i].get('rule', 'adam')
            if entry is not None and saved_rule != rule:
                key = (saved_rule, owner[id(group)])
                dropped[key] = dropped.get(key, 0) + 1
                # what the optimizer's constructor made, if anything: not the state of an optimizer that has stepped
                entry = copy.deepcopy(optimizer._built_state.get(id(param))) or None
            elif entry is not None and (rule in _SHAPED_RULES or group.get('fused')):
                # torch's fused steps read the state without a shape check, and a state of another shape
                # corrupts memory there: it must not reach one, whatever name the optimizer is registered under
                for value in entry.values():
                    if torch.is_tensor(value) and value.ndim > 0 and value.shape != param.shape:
                        raise ValueError(f"the checkpoint's optimizer state does not fit this network: a tensor of "
                                         f"shape {tuple(value.shape)} for a parameter of shape {tuple(param.shape)}")
            if entry is not None:
                state[index] = entry
            ids.append(index)
            index += 1
        own = {key: copy.deepcopy(value) for key, value in group.items() if key != 'params'}
        for candidate in sources:
            if candidate.get('rule', 'adam') != rule:
                continue
            for key, value in own.items():
                # a torch without the fused option (1.12 and earlier) saved no such key: that run was not fused
                old = candidate.get(key, None if key == 'fused' else value)
                if key not in _NOT_SETTINGS and _plain(old) != _plain(value):
                    note = f"the config changes the checkpoint's {key} {_plain(old)} -> {_plain(value)}"
                    if note not in changed:
                        changed.append(note)
        # a captured update (update_cuda_graph) saves its rate as a tensor on the saving GPU
        own['lr'] = float(source['lr']) if torch.is_tensor(source['lr']) else copy.deepcopy(source['lr'])
        if not group.get('no_decay'):
            own['weight_decay'] = (source if decay_source is None else decay_source)['weight_decay']
        new_groups.append({**own, 'params': ids})
    optimizer.load_state_dict({'state': state, 'param_groups': new_groups})
    return changed + [
        f"the checkpoint's optimizer state of {count} tensor{'s' if count > 1 else ''} (rule {old}) is not loaded "
        f"into {new}: {'they start' if count > 1 else 'it starts'} without it"
        for (old, new), count in dropped.items()]


def _plain(value):
    """A group setting in a form that compares across torch versions: 2.7 keeps betas as the list it is given."""
    return tuple(value) if isinstance(value, list) else value


class Combined(torch.optim.Optimizer):
    """Several optimizers over disjoint parameters as one optimizer object.

    ``param_groups`` lists the members' groups in order, as the same dicts, so a learning rate written to a group
    reaches its member; the per-parameter state is one dict shared with the members. state_dict, load_state_dict,
    zero_grad and GradScaler.step then work as for any optimizer. step() steps every member.
    """

    def __init__(self, optimizers):
        self.optimizers = list(optimizers)
        self._sizes = [len(optimizer.param_groups) for optimizer in self.optimizers]
        super().__init__([group for optimizer in self.optimizers for group in optimizer.param_groups], {})
        for optimizer in self.optimizers:
            self.state.update(optimizer.state)  # some optimizers create their state in the constructor (Adagrad)
            optimizer.state = self.state

    def __getstate__(self):
        return {**super().__getstate__(), 'optimizers': self.optimizers, '_sizes': self._sizes}

    def __setstate__(self, state):
        super().__setstate__(state)
        start = 0
        for optimizer, size in zip(self.optimizers, self._sizes):
            # load_state_dict installs new group dicts and a new state dict: hand each member its own groups and
            # its own entries (Adagrad's __setstate__ reads the first entry it is given), then share the dict again
            groups = self.param_groups[start:start + size]
            own = {p: self.state[p] for group in groups for p in group['params'] if p in self.state}
            optimizer.__setstate__({'state': own, 'param_groups': groups})
            optimizer.state = self.state
            start += size

    def add_param_group(self, param_group):
        if len(self.param_groups) == sum(self._sizes):
            raise NotImplementedError('add the param group to the member optimizer that should update it')
        super().add_param_group(param_group)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for optimizer in self.optimizers:
            optimizer.step()
        return loss


_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def orthogonalize(matrix, steps=5, eps=1e-7):
    """An approximation of the nearest semi-orthogonal matrix, U V^T for the SVD U S V^T of ``matrix``.

    Newton-Schulz iteration in the matrix's own dtype: after the division by the Frobenius norm the singular
    values are in [0, 1], and each step maps a singular value x to a x + b x^3 + c x^5. The write-up chose the
    coefficients for the largest slope at zero whose iterates stay near 1 (it names [0.7, 1.3]) instead of
    converging to it. Five steps send every singular value above 0.002 of the Frobenius norm into [0.68, 1.21];
    smaller ones get part of the way (0.001 to 0.47).
    """
    a, b, c = _NS_COEFFICIENTS
    tall = matrix.shape[0] > matrix.shape[1]
    x = matrix.T if tall else matrix  # the Gram matrix below is the smaller of the two
    # the central value network steps inside the autocast region of its forward pass: these products stay out of it
    with torch.autocast(matrix.device.type, enabled=False):
        x = x / (x.norm() + eps)
        # the row of a unit that gets no gradient any more shrinks at every step until its products are subnormal, which
        # an Intel CPU computes many times slower. An entry under 1e-12 is far below the rounding of a 32-bit weight
        x = x.masked_fill(x.abs() < 1e-12, 0.0)
        for _ in range(steps):
            gram = x @ x.T
            x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.T if tall else x


def _muon_scale(adjust_lr_fn, shape):
    rows, cols = shape
    if adjust_lr_fn == 'original':  # the reference code: unit spectral norm, more for tall matrices
        return math.sqrt(max(1.0, rows / cols))
    return 0.2 * math.sqrt(max(rows, cols))  # match_rms_adamw: an exactly semi-orthogonal update has RMS 0.2 lr


class Muon(torch.optim.Optimizer):
    """Muon for 2-D parameters: momentum whose update is orthogonalized before it is applied.

    For a matrix W with gradient G: M <- momentum M + (1 - momentum) G; the update is
    (1 - momentum) G + momentum M with ``nesterov``, else M; O = orthogonalize(update, ns_steps);
    W <- W (1 - lr weight_decay) - lr scale O, with lr = the group's ``lr`` times ``lr_scale``.

    ``adjust_lr_fn`` sets ``scale`` from the shape (rows, cols). ``match_rms_adamw`` (default here):
    0.2 sqrt(max(rows, cols)), the rule of "Muon is Scalable for LLM Training" (arXiv 2502.16982) under the
    name torch.optim.Muon gives it. It makes the update about the size of an AdamW step (RMS 0.2 lr for an
    exactly semi-orthogonal update), so one learning rate and one schedule serve the matrices and the auxiliary
    optimizer. ``original``: sqrt(max(1, rows / cols)), the reference code's, with the learning rate in units of
    the update's spectral norm (the reference uses 0.02 there; raise ``lr_scale`` to get it from an Adam rate).
    """

    def __init__(self, params, lr, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0,
                 adjust_lr_fn='match_rms_adamw', lr_scale=1.0):
        if adjust_lr_fn not in ('match_rms_adamw', 'original'):
            raise ValueError(f"muon adjust_lr_fn must be 'match_rms_adamw' or 'original', got {adjust_lr_fn!r}")
        if isinstance(momentum, (str, bool)) or not 0.0 <= momentum < 1.0:
            raise ValueError(f'muon momentum must be a number in [0, 1), got {momentum!r}')
        if not isinstance(nesterov, bool):
            raise ValueError(f'muon nesterov must be true or false, got {nesterov!r}')
        if (isinstance(ns_steps, (str, bool)) or not math.isfinite(ns_steps) or int(ns_steps) != ns_steps
                or ns_steps < 1):
            raise ValueError(f'muon ns_steps must be an integer >= 1, got {ns_steps!r}')
        if isinstance(lr_scale, (str, bool)) or not 0 < lr_scale < math.inf:
            raise ValueError(f'muon lr_scale must be a number > 0, got {lr_scale!r}')
        defaults = {'lr': lr, 'momentum': float(momentum), 'nesterov': nesterov, 'ns_steps': int(ns_steps),
                    'weight_decay': weight_decay, 'adjust_lr_fn': adjust_lr_fn, 'lr_scale': float(lr_scale)}
        super().__init__(params, defaults)

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        for p in self.param_groups[-1]['params']:
            if p.ndim != 2:
                del self.param_groups[-1]  # a refused group must not stay: step() would run over it
                raise ValueError(f'Muon takes 2-D parameters, got one of shape {tuple(p.shape)}')

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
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
