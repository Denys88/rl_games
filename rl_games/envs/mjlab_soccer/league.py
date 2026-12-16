"""The away team of G1 soccer in a league run: frozen actors read from checkpoints of the training policy.

Every scene meets one kind of opponent for the whole run, `types[scene % len(types)]`:
  start   the checkpoint the run started from (the controller);
  latest  the newest checkpoint in the run's directory;
  old     another one of them, drawn anew at every refresh;
  rival   the newest checkpoint of another run: the rival scenes are dealt in turn to the directories `rivals`.
While a directory holds nothing, `latest`, `old` and `rival` play `start`. Pure torch: no simulator is imported here.
"""

import glob
import os

import torch

from rl_games.algos_torch.torch_ext import _strip_compile_prefix

TYPES = ('start', 'latest', 'old', 'rival')
DEFAULT_TYPES = ('latest', 'latest', 'old', 'start')


def _normed(x, mean, var):
    """rl_games' input normalisation, as a trained policy applies it."""
    return ((x - mean) / (var + 1e-5).sqrt()).clamp(-5.0, 5.0)


def _linear(x, layer):
    weight, bias = layer
    return x @ weight.T + bias


def _checkpoints(directory):
    """The checkpoints of a directory, oldest first."""
    return sorted(glob.glob(os.path.join(directory, '*.pth')), key=os.path.getmtime)


class FrozenActor:
    """The actor of an rl_games checkpoint (input normalisation, `actor_mlp`, `mu`) for inference. It plays the
    mean action, clamped to [-1, 1]. `width` is how many observation numbers it reads: of a wider observation it
    reads the first ones, so a controller trained alone plays 2v2 without seeing the other players. The
    checkpoint does not say what the activation is: it is `activation` (the configs of G1 soccer use relu).

    A checkpoint of the network `skills_actor` (a head that names a skill, then the skills' actor over the robot's
    own sensors and that skill, each with its own normalisation; see algos_torch/skills_network.py) is played too."""

    def __init__(self, path, device, activation='relu'):
        self.path, self.mtime = path, os.path.getmtime(path)       # read before the load: a file rewritten meanwhile reads as stale
        model = _strip_compile_prefix(torch.load(path, map_location='cpu', weights_only=False)['model'])
        take = lambda key: model[key].float().to(device)
        linear = lambda name: (take(f'a2c_network.{name}.weight'), take(f'a2c_network.{name}.bias'))       # (weight, bias)

        def stack(name):
            layers, i = [], 0
            while f'a2c_network.{name}.{i}.weight' in model:
                layers.append(linear(f'{name}.{i}'))
                i += 2
            return layers

        self.layers, self.mu = stack('actor_mlp'), linear('mu')
        self.activation = getattr(torch.nn.functional, activation)
        self.head = None                                        # skills_actor's head: {'mlp': hidden layers, 'out': layer}
        if 'a2c_network.high_out.weight' in model:
            self.mean, self.var = take('a2c_network.high_norm.running_mean'), take('a2c_network.high_norm.running_var')
            self.head = {'mlp': stack('high_mlp'), 'out': linear('high_out')}
            self.team = None                                    # `team_units`: a second network beside the head
            if 'a2c_network.team_out.weight' in model:
                self.team = {'mlp': stack('team_mlp'), 'out': linear('team_out'), 'last': linear('team_last'),
                             'gain': take('a2c_network.team_norm.weight') if 'a2c_network.team_norm.weight' in model else None}
            self.low_mean, self.low_var = take('a2c_network.low_mean'), take('a2c_network.low_var')
            self.latent = int(self.head['out'][0].shape[0])
            self.proprio = int(self.low_mean.shape[0]) - self.latent
        else:
            self.mean, self.var = take('running_mean_std.running_mean'), take('running_mean_std.running_var')
        self.width = int(self.mean.shape[0])

    @torch.no_grad()
    def skill(self, obs):
        """The skill vector the checkpoint's head names for these observations: a unit vector (`skills_actor` only)."""
        if self.head is None:
            raise ValueError(f'{self.path} is not a checkpoint of the network skills_actor: it has no head that names a skill')
        return self._named(obs)[0]

    def _named(self, obs):
        """The skill vector, and what the checkpoint's team network adds at the skills' last hidden layer (None
        without one)."""
        x = _normed(obs[:, :self.width], self.mean, self.var)

        def hidden(layers, x):
            for layer in layers:
                x = torch.relu(_linear(x, layer))               # the head is relu whatever the skills are
            return x

        z, last = _linear(hidden(self.head['mlp'], x), self.head['out']), None
        if self.team is not None:
            team = hidden(self.team['mlp'], x)
            if self.team['gain'] is not None:                   # `team_norm: rms`, as torch.nn.RMSNorm with eps 1e-6
                team = team * torch.rsqrt(team.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.team['gain']
            weight, bias = self.team['out']
            z, last = z + team @ weight.T + bias, _linear(team, self.team['last'])      # summed in this order
        return torch.nn.functional.normalize(z, dim=-1), last

    @torch.no_grad()
    def act_under(self, obs, z, last=None):
        """The skills' action for these observations under the skill vectors `z` (made unit vectors here), whoever
        named them: a policy that acts in the skills' space is played through this (`skills_actor` only). `last`
        is added to what the skills' last hidden layer gives."""
        if self.head is None:
            raise ValueError(f'{self.path} is not a checkpoint of the network skills_actor: it has no skills to play under a skill vector')
        x = torch.cat([obs[:, :self.proprio], torch.nn.functional.normalize(z, dim=-1)], dim=-1)
        return self._actor(_normed(x, self.low_mean, self.low_var), last)

    def _actor(self, x, last=None):
        for layer in self.layers:
            x = self.activation(_linear(x, layer))
        if last is not None:
            x = x + last
        return _linear(x, self.mu).clamp(-1.0, 1.0)

    @torch.no_grad()
    def act(self, obs):
        if self.head is not None:
            return self.act_under(obs, *self._named(obs))
        return self._actor(_normed(obs[:, :self.width], self.mean, self.var))


class League:
    def __init__(self, scenes, device, start, types=DEFAULT_TYPES, ckpt_dir=None, refresh=2000, seed=0, obs_dim=None,
                 activation='relu', rivals=None):
        self.types = tuple(types)
        unknown = sorted(set(self.types) - set(TYPES))
        if unknown or not self.types:
            raise ValueError(f'unknown league types {unknown}; known: {TYPES}')
        if not start:
            raise ValueError('the league needs `start`: the checkpoint its opponents play until the run has saved its own')
        self.rivals = [str(path) for path in (rivals or ())]
        if bool(self.rivals) != ('rival' in self.types):
            raise ValueError(f'`rivals` (the other runs\' checkpoint directories) and the type rival go together; '
                             f'got rivals {self.rivals} with types {list(self.types)}')
        self.device, self.ckpt_dir, self.refresh, self.obs_dim, self.activation = device, ckpt_dir, int(refresh), obs_dim, activation
        self.rng = torch.Generator().manual_seed(int(seed))
        assign = torch.arange(scenes, device=device) % len(self.types)
        self.rows = {kind: torch.cat([(assign == i).nonzero().squeeze(1) for i, name in enumerate(self.types) if name == kind])
                     for kind in set(self.types)}
        if self.rivals:                                             # the rival scenes in turn, one directory each
            rows = self.rows.pop('rival').sort().values
            for i in range(len(self.rivals)):
                self.rows['rival', i] = rows[i::len(self.rivals)]
        self._assign = assign
        self.nets = dict.fromkeys(TYPES[:3])
        self.nets.update({('rival', i): None for i in range(len(self.rivals))})
        self.nets['start'] = self._read(start)
        self._calls, self._said = 0, set()

    def kinds(self):
        """What every scene meets, by scene."""
        return [self.types[i] for i in self._assign.tolist()]

    def _read(self, path):
        net = FrozenActor(path, self.device, self.activation)
        if self.obs_dim is not None and net.width > self.obs_dim:
            raise ValueError(f'{path} reads {net.width} observation numbers, wider than this env\'s {self.obs_dim}')
        return net

    def _load(self, path, held):
        """`held` if it is that file as it is now; else the file's actor, or `held` when it does not load (a
        checkpoint that is being written), said once a file."""
        if held is not None and (held.path, held.mtime) == (path, os.path.getmtime(path)):
            return held
        try:
            return self._read(path)
        except Exception as error:
            if path not in self._said:
                self._said.add(path)
                print(f'league: {path} did not load ({type(error).__name__}: {error}); the opponents stay as they were', flush=True)
            return held

    def refresh_now(self):
        for i, directory in enumerate(self.rivals):
            theirs = _checkpoints(directory)
            if theirs:
                self.nets['rival', i] = self._load(theirs[-1], self.nets['rival', i])
        paths = _checkpoints(self.ckpt_dir) if self.ckpt_dir else []
        if not paths:
            return
        self.nets['latest'] = self._load(paths[-1], self.nets['latest'])
        if len(paths) > 1:
            pick = paths[int(torch.randint(len(paths) - 1, (1,), generator=self.rng))]
            self.nets['old'] = self._load(pick, self.nets['old'])

    def actions(self, obs):
        """`obs` (scenes, P, obs_dim), the away players' observations -> their actions (scenes, P, 29)."""
        if self._calls % self.refresh == 0:
            self.refresh_now()
        self._calls += 1
        scenes, players = obs.shape[:2]
        out = None
        for kind, rows in self.rows.items():
            if not len(rows):                                       # fewer scenes than types, or than rival runs
                continue
            net = self.nets[kind] or (None if isinstance(kind, tuple) else self.nets['latest']) or self.nets['start']
            played = net.act(obs[rows].reshape(-1, obs.shape[-1])).reshape(len(rows), players, -1)
            if out is None:
                out = torch.zeros(scenes, players, played.shape[-1], device=obs.device)
            out[rows] = played
        return out
