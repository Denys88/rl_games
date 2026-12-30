"""`skills_actor`: a task policy on top of skills trained with ASE (`ase_continuous`, see docs/AMP.md).

The skills are a plain actor that reads the robot's own sensors and a latent skill vector `z` and knows no task.
This network puts a head before it that reads the whole observation (sensors and task) and names the skill:

    z      = unit(high_out(high_mlp(normalise(obs))))                the head, new
             with `team_units`: unit(head + team_out(team_mlp(normalise(obs)))), a second network beside the head,
             and action = mu(actor_mlp(...) + team_last(team_mlp(normalise(obs)))): its other output, added to
             what the skills' last hidden layer gives
    action = mu(actor_mlp(normalise_as_the_skills_were([obs[:proprio_dim], z])))    the skills, from the checkpoint

The action is still the joints' targets and the whole of it is trained by PPO as one network: the skills are a
start, not a frozen layer. `actor_mlp`, `mu` and `sigma` are the skills' and carry their names, so that the AMP
agent's `controller_lr_scale` (a smaller step for the pretrained actor) and `controller_hold_epochs` (none at
first) apply to them and not to the head.

`network.mlp.activation` (relu or elu) is the activation of all of it: the skills, the head and the team network. A
network with elu says so in its checkpoints (the empty buffer `elu`), so that a frozen opponent plays it as it was
trained and a run of one does not load into a network of the other.

Settings, `network.skills`:
  proprio_dim   the first numbers of the observation are the robot's own sensors: what the skills read
  latent_dim    the size of the skill vector
  high_units    the head's hidden layers
  checkpoint    a checkpoint of the skills run; `network.mlp` must describe its actor. None: nothing is loaded,
                for a network that a saved run of this network is then loaded into
  act           joints (default): the action is the joints' targets, as above. skill: the action is the unit skill
                vector `z` itself, with noise of `skill_sigma` on it, and the env plays the skills under it (its
                `skills` setting). The head then explores and is credited in the skills' space; noise on the joints
                reaches it only through the skills' slope, which in a 2v2 match was a random walk. The weights
                and their names are the same in both, so a run of one loads into the other; with `skill` the
                skills' own weights get no gradient here.
  team_units    hidden layers of a second network on top of the skills, beside the head, with two outputs. It
                reads the same normalised observation as the head. One output (`team_out`) is added to the head's
                before the skill is made a unit vector; the other (`team_last`, as wide as the skills' last hidden
                layer) is added to what that layer gives, and the skills' output layer makes the joint targets
                of the sum: a way to a movement that no skill vector names. Both start at zero, so the network
                plays as it did without it, and it runs every step as the head does. For a game the head was
                not trained in (2v2 on a head from the solo drills): the head and the skills can then be given
                a small step (the AMP agent's `head_lr_scale`, `controller_lr_scale`) while this one takes the
                whole of it. `add_team` puts it into a saved run. Not with `act: skill` (the env plays the
                skills there). Default: none
  team_norm     `rms`: an RMS norm (with a learnable gain that starts at 1) on the team network's last hidden
                features, before its two outputs read them. Without it those features shrank from rms 0.18 to 0.07
                in the first 100 epochs of a 2v2 run; with it the same learning rate moves the outputs several
                times faster, so take a smaller step. Needs `team_units`. Default: none
  joints        with `act: skill`: how many joint targets the skills give (the env's action is the skill then)
  skill_sigma   with `act: skill`: the noise on the skill vector (a unit vector of `latent_dim` numbers, so the
                noise turns it by about skill_sigma * sqrt(latent_dim) radians)
  hold_norm     true: the head's normaliser stays as it was loaded. For a saved run that goes on in another game: the
                statistics otherwise follow the new game whatever the learning rate, and the weights then read
                every changed input at another scale than they were trained with

It normalises its two inputs itself (the head's with running statistics of its own, the skills' with the
statistics of the skills run, which do not move), so the config needs `normalize_input: False`. The value head
reads what the skills read (the robot's own sensors and the skill, no task): use it with `central_value_config`.
Its loss trains the value head only, never the head that names the skill.
"""

import math

import torch
from torch import nn

from rl_games.algos_torch.network_builder import A2CBuilder
from rl_games.algos_torch.running_mean_std import RunningMeanStd
from rl_games.algos_torch.torch_ext import _strip_compile_prefix

SETTINGS = ('proprio_dim', 'latent_dim', 'high_units', 'checkpoint', 'act', 'joints', 'skill_sigma', 'team_units', 'team_norm', 'hold_norm')
ACTS = ('joints', 'skill')
TEAM_NORMS = ('rms',)
ACTIVATIONS = {'relu': nn.ReLU, 'elu': nn.ELU}
EPSILON = 1e-5          # RunningMeanStd's


def _hidden(before, units, activation):
    layers = []
    for width in units:
        layers += [nn.Linear(before, int(width)), ACTIVATIONS[activation]()]
        before = int(width)
    return nn.Sequential(*layers), before


def _team_layers(obs_dim, units, latent, features, norm=None, activation='relu'):
    """The team network: its hidden layers, its output for the skill vector, its output for the skills' last
    hidden layer (`features` wide), and the norm of its last hidden features that both outputs read (None without
    `norm`); both outputs start at zero."""
    if norm is not None and norm not in TEAM_NORMS:
        raise ValueError(f'skills_actor team_norm is one of {list(TEAM_NORMS)}; got {norm!r}')
    layers, before = _hidden(obs_dim, units, activation)
    out, last = nn.Linear(before, latent), nn.Linear(before, features)
    for layer in (out, last):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
    return layers, out, last, (nn.RMSNorm(before, eps=1e-6) if norm else None)


def add_team(checkpoint, out, units, seed=0, norm=None):
    """The run saved in `checkpoint` (network `skills_actor` without a team network) with a team network of hidden
    layers `units` (and the norm `norm`, the setting `team_norm`) put in, written to `out`: its two outputs are zero,
    so the policy plays as before; the optimiser's state is kept and knows the new tensors (they come last among
    the network's). Returns how many tensors were added."""
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    prefix = next((p for p in ('_orig_mod.', '') if f'{p}a2c_network.high_out.weight' in state['model']), None)
    if prefix is None:
        raise ValueError(f'{checkpoint} is not a checkpoint of the network skills_actor: it has no head that names a skill')
    if f'{prefix}a2c_network.team_out.weight' in state['model']:
        raise ValueError(f'{checkpoint} already has a team network')
    obs_dim = int(state['model'][f'{prefix}a2c_network.high_norm.running_mean'].shape[0])
    latent = int(state['model'][f'{prefix}a2c_network.high_out.weight'].shape[0])
    generator = torch.random.get_rng_state()
    torch.manual_seed(seed)
    mlp, named, last, normed = _team_layers(obs_dim, units, latent,
                                            int(state['model'][f'{prefix}a2c_network.mu.weight'].shape[1]), norm)
    torch.random.set_rng_state(generator)
    new = {**{f'team_mlp.{key}': value for key, value in mlp.state_dict().items()},
           **{f'team_out.{key}': value for key, value in named.state_dict().items()},
           **{f'team_last.{key}': value for key, value in last.state_dict().items()},
           **({f'team_norm.{key}': value for key, value in normed.state_dict().items()} if normed is not None else {})}
    state['model'] = {**state['model'], **{f'{prefix}a2c_network.{key}': value for key, value in new.items()}}
    if 'optimizer' in state:
        groups = state['optimizer']['param_groups']
        if len(groups) != 1:
            raise ValueError(f'{checkpoint}: its optimiser has {len(groups)} groups of weights; add_team knows one')
        known = len(groups[0]['params'])
        groups[0]['params'] = list(groups[0]['params']) + list(range(known, known + len(new)))
    torch.save(state, out)
    return len(new)


class SkillsBuilder(A2CBuilder):

    def load(self, params):
        skills = dict(params.get('skills') or {})
        unknown = sorted(set(skills) - set(SETTINGS))
        if unknown:
            raise ValueError(f'unknown skills_actor settings {unknown}; known: {sorted(SETTINGS)}')
        for name in ('proprio_dim', 'latent_dim', 'high_units'):
            if not skills.get(name):
                raise ValueError(f'skills_actor needs network.skills.{name}')
        if 'rnn' in params or 'cnn' in params:
            raise NotImplementedError('skills_actor is a plain MLP actor: no rnn, no cnn')
        super().load(params)

    def build(self, name, **kwargs):
        return SkillsBuilder.Network(self.params, **kwargs)

    class Network(A2CBuilder.Network):

        def __init__(self, params, **kwargs):
            skills = params['skills']
            activation = params['mlp']['activation']
            if activation not in ACTIVATIONS:
                raise ValueError(f'skills_actor: mlp.activation is relu or elu; got {activation}')
            proprio, latent = int(skills['proprio_dim']), int(skills['latent_dim'])
            obs_dim = int(kwargs['input_shape'][0])
            if kwargs.pop('normalize_input', False):
                raise ValueError('skills_actor normalises its inputs itself: set normalize_input: False in the config')
            if not 0 < proprio <= obs_dim:
                raise ValueError(f'skills_actor: proprio_dim is {proprio}, the observation has {obs_dim} numbers')
            kwargs = {key: value for key, value in kwargs.items() if key in ('actions_num', 'value_size', 'num_seqs')}
            self.act = skills.get('act') or 'joints'
            if self.act not in ACTS:
                raise ValueError(f'skills_actor: act is joints or skill; got {self.act}')
            self.skill_logstd = None
            if self.act == 'skill':
                if not skills.get('joints'):
                    raise ValueError('skills_actor with act: skill needs network.skills.joints (how many joint targets the skills give)')
                if int(kwargs['actions_num']) != latent:
                    raise ValueError(f"skills_actor with act: skill: the env plays the skills (its `skills` setting) and takes a skill of "
                                     f"latent_dim {latent} numbers as the action; its action has {kwargs['actions_num']}")
                sigma = float(skills.get('skill_sigma') or 0.0)
                if not sigma > 0.0:
                    raise ValueError(f"skills_actor with act: skill: skill_sigma is more than 0; got {skills.get('skill_sigma')}")
                self.skill_logstd = math.log(sigma)
                if skills.get('team_units'):
                    raise ValueError('skills_actor with act: skill has no team_units: the env plays the skills, so there is '
                                     'nowhere to add the team network\'s output for their last layer')
                kwargs['actions_num'] = int(skills['joints'])
            super().__init__(params, input_shape=(proprio + latent,), **kwargs)          # the skills: actor_mlp, mu, sigma
            self.proprio_dim, self.latent_dim = proprio, latent
            self.high_norm = RunningMeanStd((obs_dim,))
            self.hold_norm = bool(skills.get('hold_norm'))
            self.high_mlp, before = _hidden(obs_dim, skills['high_units'], activation)
            self.high_out = nn.Linear(before, latent)
            if skills.get('team_units'):            # registered last: `add_team` appends its tensors to a saved run's
                self.team_mlp, self.team_out, self.team_last, norm = _team_layers(
                    obs_dim, skills['team_units'], latent, self.mu.in_features, skills.get('team_norm'), activation)
                if norm is not None:
                    self.team_norm = norm
            elif skills.get('team_norm'):
                raise ValueError('skills_actor team_norm norms the team network\'s features: it needs team_units')
            if activation == 'elu':
                self.register_buffer('elu', torch.empty(0))         # says to `FrozenActor` what this network is
            self.register_buffer('low_mean', torch.zeros(proprio + latent))
            self.register_buffer('low_var', torch.ones(proprio + latent))
            if skills.get('checkpoint'):
                self._load_skills(skills['checkpoint'])

        def train(self, mode=True):
            super().train(mode)
            if self.hold_norm:
                self.high_norm.eval()
            return self

        def _load_skills(self, path):
            model = _strip_compile_prefix(torch.load(path, map_location='cpu', weights_only=False)['model'])
            mean = model['running_mean_std.running_mean']
            if mean.shape[0] != self.low_mean.shape[0]:
                raise ValueError(f'{path} reads {mean.shape[0]} observation numbers; proprio_dim + latent_dim is '
                                 f'{self.proprio_dim} + {self.latent_dim}')
            own = self.state_dict()
            saved = {key[len('a2c_network.'):]: value for key, value in model.items() if key.startswith('a2c_network.')}
            wrong = sorted(key for key, value in saved.items() if key not in own or own[key].shape != value.shape)
            if wrong:
                raise ValueError(f'{path} holds another actor than network.mlp describes: {wrong[:4]}')
            self.load_state_dict(saved, strict=False)
            self.low_mean.copy_(mean.float())
            self.low_var.copy_(model['running_mean_std.running_var'].float())

        def skill(self, obs):
            """The skill vector the head names for these observations: a unit vector."""
            return self._named(obs)[0]

        def _named(self, obs):
            """The skill vector, and what the team network adds at the skills' last hidden layer (None without one)."""
            x = self.high_norm(obs)
            named, last = self.high_out(self.high_mlp(x)), None
            if hasattr(self, 'team_out'):
                team = self.team_mlp(x)
                if hasattr(self, 'team_norm'):
                    team = self.team_norm(team)
                named, last = named + self.team_out(team), self.team_last(team)
            return nn.functional.normalize(named, dim=-1), last

        def _low_input(self, obs, z):
            x = torch.cat([obs[:, :self.proprio_dim], z], dim=-1)
            return ((x - self.low_mean) / (self.low_var + EPSILON).sqrt()).clamp(-5.0, 5.0)

        def act_under(self, obs, z, last=None):
            """The skills' mean action for these observations under the skill vectors `z`; `last` is added to what
            their last hidden layer gives (the team network's other output)."""
            if last is None:
                return super().forward({'obs': self._low_input(obs, z)})[0]
            return self.mu_act(self.mu(self.actor_mlp(self._low_input(obs, z)) + last))

        def forward(self, obs_dict):
            obs = obs_dict['obs']
            z, last = self._named(obs)
            out = super().forward({**obs_dict, 'obs': self._low_input(obs, z)})
            # The value is taken under the same skill but with the way back to the head cut: or the value loss
            # (it stays on beside a central value, `use_experimental_cv`) teaches the head to name skills that
            # explain the value, which undid the 2v2 runs from the drills controller within 100 epochs. It does
            # not see what the team network adds at the last layer either.
            value = super().forward({**obs_dict, 'obs': self._low_input(obs, z.detach())})[2]
            if self.skill_logstd is not None:                   # the action is the skill; the env plays the skills under it
                return (z, torch.full_like(z, self.skill_logstd), value, *out[3:])
            mu = out[0] if last is None else self.act_under(obs, z, last)
            return (mu, out[1], value, *out[3:])

