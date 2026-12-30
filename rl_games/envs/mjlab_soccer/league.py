"""The away team of G1 soccer in a league run: frozen actors read from checkpoints of the training policy.

Every scene meets one kind of opponent for the whole run, `types[scene % len(types)]`:
  start   the checkpoint the run started from (the controller);
  latest  the newest checkpoint in the run's directory;
  old     another one of them, drawn anew at every refresh, for each `old` in `types` its own (different ones while
          there are enough);
  rival   the newest checkpoint of another run: the rival scenes are dealt in turn to the directories `rivals`.
While a directory holds nothing, `latest`, `old` and `rival` play `start`. Pure torch: no simulator is imported here.

The goals for and against are booked to the checkpoint that played (`count`), and fade by `keep` at every refresh: a score
is of the learner as it was. With `priority` p above 0 an `old` version is drawn with the chance (share of the goals it
takes) ** p, so the learner meets those it loses to more often; 0 draws them alike.
"""

import glob
import os
import re

import torch

from rl_games.algos_torch.torch_ext import _strip_compile_prefix

TYPES = ('start', 'latest', 'old', 'rival')
DEFAULT_TYPES = ('latest', 'latest', 'old', 'start')
PRIOR = 100.0       # goals at the average share every version is given before it is ranked: few goals say little


def _normed(x, mean, var):
    """rl_games' input normalisation, as a trained policy applies it."""
    return ((x - mean) / (var + 1e-5).sqrt()).clamp(-5.0, 5.0)


def _linear(x, layer):
    weight, bias = layer
    return x @ weight.T + bias


def _checkpoints(directory):
    """The checkpoints of a directory, oldest first."""
    return sorted(glob.glob(os.path.join(directory, '*.pth')), key=os.path.getmtime)


def _epoch(path):
    """The epoch in a checkpoint's name (`last_<run>_ep_<epoch>_rew_...`), -1 without one."""
    found = re.search(r'_ep_?(\d+)', os.path.basename(path))
    return int(found.group(1)) if found else -1


class FrozenActor:
    """The actor of an rl_games checkpoint (input normalisation, `actor_mlp`, `mu`) for inference. It plays the
    mean action, clamped to [-1, 1]. `width` is how many observation numbers it reads: of a wider observation it
    reads the first ones, so a controller trained alone plays 2v2 without seeing the other players. The
    activation is elu when the checkpoint says so (`skills_actor` does), else `activation`.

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
        self.activation = getattr(torch.nn.functional, 'elu' if 'a2c_network.elu' in model else activation)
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
                x = self.activation(_linear(x, layer))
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
                 activation='relu', rivals=None, priority=0.0, keep=0.95):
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
        self.priority, self.keep = float(priority), float(keep)
        if self.priority < 0:
            raise ValueError(f'priority must be 0 (all older versions alike) or more, got {priority}')
        if not 0 < self.keep <= 1:
            raise ValueError(f'keep is the part of a score left after a refresh, above 0 and at most 1, got {keep}')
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
        olds = [i for i, name in enumerate(self.types) if name == 'old']
        if olds:                                                    # every `old` of the types has an opponent of its own
            del self.rows['old']
            for k, i in enumerate(olds):
                self.rows['old', k] = (assign == i).nonzero().squeeze(1)
        self.nets = dict.fromkeys(('start', 'latest'))
        self.nets.update({('old', k): None for k in range(len(olds))})
        self.nets.update({('rival', i): None for i in range(len(self.rivals))})
        self.nets['start'] = self._read(start)
        self._calls, self._said = 0, set()
        self._booked = {}                                           # path: [goals for, goals against]
        self._open = torch.zeros(scenes, 2, device=device)          # the goals of every scene since they were last booked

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

    def playing(self, kind):
        """The actor that plays the scenes `rows[kind]` now."""
        return self.nets[kind] or (None if kind[0] == 'rival' else self.nets['latest']) or self.nets['start']

    def count(self, goals):
        """`goals` (scenes, 2) of the last step: by the learner's team, by the league's."""
        self._open += goals

    def book(self, path, ours, theirs):
        score = self._booked.setdefault(path, [0.0, 0.0])
        score[0] += ours
        score[1] += theirs

    def _settle(self):
        """Book the open goals to those who played them: before any opponent changes."""
        kinds = [kind for kind, rows in self.rows.items() if len(rows)]
        sums = torch.stack([self._open[self.rows[kind]].sum(dim=0) for kind in kinds]).tolist()
        for kind, (ours, theirs) in zip(kinds, sums):
            if ours or theirs:
                self.book(self.playing(kind).path, ours, theirs)
        self._open.zero_()

    def scores(self):
        """{path: (goals for, goals against)}, the older ones faded."""
        self._settle()
        return {path: tuple(score) for path, score in self._booked.items()}

    def score_line(self):
        """The learner's share of the goals against every opponent it met, the oldest first."""
        said = []
        for path, (ours, theirs) in sorted(self.scores().items(), key=lambda item: _epoch(item[0])):
            if ours + theirs:
                name = 'start' if path == self.nets['start'].path else f'ep {_epoch(path)}' if _epoch(path) >= 0 else os.path.basename(path)
                said.append(f'{name} {100 * ours / (ours + theirs):.0f}% of {ours + theirs:.0f}')
        return 'league, our share of the goals against: ' + (', '.join(said) or 'nobody yet')

    def _draw(self, paths, count):
        """`count` of `paths`, different ones, by the league's `priority`."""
        booked = [self._booked.get(path, (0.0, 0.0)) for path in paths]
        total = sum(ours + theirs for ours, theirs in booked)
        average = sum(theirs for _, theirs in booked) / total if total else 0.5
        share = torch.tensor([(theirs + PRIOR * average) / (ours + theirs + PRIOR) for ours, theirs in booked], dtype=torch.float64)
        return torch.multinomial(share.clamp_min(1e-3) ** self.priority, count, generator=self.rng).tolist()

    def refresh_now(self):
        self._settle()
        self._booked = {path: [self.keep * goals for goals in score] for path, score in self._booked.items()}
        for i, directory in enumerate(self.rivals):
            theirs = _checkpoints(directory)
            if theirs:
                self.nets['rival', i] = self._load(theirs[-1], self.nets['rival', i])
        paths = _checkpoints(self.ckpt_dir) if self.ckpt_dir else []
        if not paths:
            return
        self.nets['latest'] = self._load(paths[-1], self.nets['latest'])
        if len(paths) > 1:
            olds = [kind for kind in self.nets if kind[0] == 'old']
            order = self._draw(paths[:-1], min(len(olds), len(paths) - 1)) if olds else []
            for k, kind in enumerate(olds):
                self.nets[kind] = self._load(paths[order[k % len(order)]], self.nets[kind])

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
            played = self.playing(kind).act(obs[rows].reshape(-1, obs.shape[-1])).reshape(len(rows), players, -1)
            if out is None:
                out = torch.zeros(scenes, players, played.shape[-1], device=obs.device)
            out[rows] = played
        return out
