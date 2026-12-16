"""Several learners on one G1 soccer simulator.

The simulator runs with `opponent: self` (every player of every scene is an actor), and a `Population` deals the
learners onto the players: every scene has each learner on one of its players, at random, and a scene that
restarts is dealt again. So a learner plays beside every other learner and against every other learner, and no
player of the simulator is a frozen checkpoint. A learner is an ordinary rl_games agent in a thread of its own;
its env is a `View`: one actor a scene, the player it was dealt there. The learners are built one after another
(torch's script compiler does not take four at once) and train side by side. A step of a view waits until every learner
has acted, then the thread that runs `Population.serve` (the one that built the simulator) steps the simulator
once. A learner's checkpoints are ordinary ones (a team of two copies of it is measured as any other).

    python -m rl_games.envs.mjlab_soccer_tools population --configs A.yaml B.yaml C.yaml D.yaml --checkpoint START.pth

The configs are ordinary soccer configs with `opponent: self` that agree on `env_config` and `num_actors`
(a learner's actors: the scenes); the simulator's seed is the first config's.
"""
import threading
from copy import deepcopy

import torch

POPULATIONS = {}                # name -> Population: how a learner's env finds the simulator it shares


class Population:
    def __init__(self, env, learners, seed=0, names=None, report=0):
        if env.players != learners:
            raise ValueError(f'a population has a learner for every player of a scene: {env.players} players, {learners} learners')
        self.env, self.learners = env, int(learners)
        self.names = list(names) if names else [chr(ord('a') + k) for k in range(self.learners)]
        self.report = int(report)
        self.rng = torch.Generator().manual_seed(int(seed) + 4409)
        self._goals = torch.zeros(2, self.learners, dtype=torch.float64)       # scored, conceded
        self._obs = env.reset()
        self._device = self._obs['obs'].device
        self.rows = torch.arange(env.num_envs, device=self._device)
        self.slot = self._deal(env.num_envs)                    # (scenes, learners): the player a learner has in a scene
        self._steps = 0
        self._turn = threading.Condition()
        self._env_lock = threading.Lock()                       # the simulator's own random numbers, one caller at a time
        self._actions, self._results, self._stopped = [None] * self.learners, [None] * self.learners, None
        self._ready = [False] * self.learners                   # a learner is built and has asked for its first observation

    def _deal(self, scenes):
        return torch.rand(scenes, self.learners, generator=self.rng).argsort(dim=1).to(self._device)

    def _pick(self, values, slot, k):
        """Learner k's rows of a tensor with a row for every player of every scene."""
        return values.reshape(self.env.num_envs, self.env.players, *values.shape[1:])[self.rows, slot[:, k]].clone()

    def view(self, k):
        if not 0 <= int(k) < self.learners:
            raise ValueError(f'learner {k}: the population has learners 0 to {self.learners - 1}')
        return View(self, int(k))

    def observation(self, k):
        return {key: self._pick(value, self.slot, k) for key, value in self._obs.items()}

    # --- one step of the simulator ------------------------------------------------------------------------------

    @torch.no_grad()
    def round(self, actions):
        """One step: `actions[k]` are learner k's, a row a scene. Returns every learner's (obs, reward, dones, infos)."""
        n, p = self.env.num_envs, self.env.players
        first = torch.as_tensor(actions[0], device=self._device)
        joined = torch.zeros(n, p, *first.shape[1:], dtype=first.dtype, device=self._device)
        for k, action in enumerate(actions):
            joined[self.rows, self.slot[:, k]] = torch.as_tensor(action, device=self._device, dtype=first.dtype)
        obs, reward, dones, infos = self.env.step(joined.reshape(n * p, *first.shape[1:]))
        played = self.slot
        restarted = dones.reshape(n, p)[:, 0].bool()
        self._count(infos.get('goals'), played)
        if restarted.any():                     # the ended match pays who played it; the new one has new teams
            self.slot = played.clone()
            self.slot[restarted] = self._deal(int(restarted.sum()))
        self._obs = obs
        self._steps += 1
        if self.report > 0 and self._steps % self.report == 0:
            print(self.report_line(self.names, *self.pop_goals()), flush=True)
        results = []
        for k in range(self.learners):
            mine = {key: self._pick(value, played, k) for key, value in infos.items() if key != 'goals'}
            results.append((self.observation(k), self._pick(reward, played, k), self._pick(dones, played, k), mine))
        return results

    def _count(self, goals, slot):
        if goals is None:
            return
        goals = goals.detach().double()                         # (scenes, 2): by the home team, by the away team
        away = (slot >= self.env.team_size).long()              # (scenes, learners): the team a learner is in
        scored, conceded = goals.gather(1, away), goals.gather(1, 1 - away)
        self._goals += torch.stack([scored.sum(dim=0), conceded.sum(dim=0)]).cpu()

    def pop_goals(self):
        """Goals every learner's teams scored and conceded since the last call."""
        scored, conceded = (row.round().long().tolist() for row in self._goals)
        self._goals.zero_()
        return scored, conceded

    def report_line(self, names, scored, conceded):
        share = lambda s, c: f'{100 * s / (s + c):.1f}%' if s + c else 'no goals'
        parts = ', '.join(f'{name} {share(s, c)} ({s}:{c})' for name, s, c in zip(names, scored, conceded))
        return f'population at step {self._steps}: goal share with every ally against every pair: {parts}'

    # --- the learners' threads ----------------------------------------------------------------------------------

    def act(self, k, actions):
        """Learner k's step: waits for the others, returns its part of the simulator's step."""
        with self._turn:
            if self._stopped:
                raise RuntimeError(f'the population stopped: {self._stopped}')
            self._actions[k] = actions
            self._turn.notify_all()
            self._turn.wait_for(lambda: self._results[k] is not None or self._stopped)
            if self._results[k] is None:
                raise RuntimeError(f'the population stopped: {self._stopped}')
            result, self._results[k] = self._results[k], None
        return result

    def serve(self):
        """Steps the simulator whenever every learner has acted, until `stop`. Run it in the thread that built the env."""
        while True:
            with self._turn:
                self._turn.wait_for(lambda: self._stopped or all(action is not None for action in self._actions))
                if self._stopped:
                    return
                actions, self._actions = self._actions, [None] * self.learners
            try:
                with self._env_lock:
                    results = self.round(actions)
            except BaseException as error:
                self.stop(f'the simulator failed: {error!r}')
                raise
            with self._turn:
                self._results = results
                self._turn.notify_all()

    def ready(self, k):
        with self._turn:
            self._ready[k] = True
            self._turn.notify_all()

    def wait_ready(self, k, timeout=None):
        """True once learner k has asked for its first observation, or the population has stopped."""
        with self._turn:
            return bool(self._turn.wait_for(lambda: self._ready[k] or self._stopped, timeout))

    def stop(self, reason):
        with self._turn:
            self._stopped = self._stopped or str(reason)
            self._turn.notify_all()

    @property
    def stopped(self):
        return self._stopped

    @property
    def steps(self):
        return self._steps

    def locked(self, call, *args):
        with self._env_lock:
            return call(*args)


class View:
    """A learner's env: one actor a scene, the player the population dealt it there."""

    def __init__(self, population, learner):
        self.population, self.learner = population, learner
        self.num_actors = population.env.num_envs

    def get_number_of_agents(self):
        return 1

    def get_env_info(self):
        return self.population.env.get_env_info()

    def reset(self):
        self.population.ready(self.learner)
        return self.population.observation(self.learner)

    def step(self, actions):
        return self.population.act(self.learner, actions)

    def fetch_disc_obs_demo(self, n):
        return self.population.locked(self.population.env.fetch_disc_obs_demo, n)

    def get_env_state(self):
        return self.population.env.get_env_state()

    def set_env_state(self, env_state):
        self.population.locked(self.population.env.set_env_state, env_state)

    def set_train_info(self, env_frames, *args, **kwargs):
        pass

    def has_action_masks(self):
        return False


def shared_env(config_name, num_actors, population=None, learner=0, **unused):
    """rl_games' env `mjlab_soccer_shared`: learner number `learner` of the population registered under this name."""
    if population not in POPULATIONS:
        raise ValueError(f'no population {population!r}: mjlab_soccer_shared is the env of a learner started by '
                         '`mjlab_soccer_tools population`')
    shared = POPULATIONS[population]
    if int(num_actors) != shared.env.num_envs:
        raise ValueError(f'a learner has one actor a scene: {shared.env.num_envs} scenes, num_actors {num_actors}')
    return shared.view(learner)


def settings(configs):
    """(env_config, scenes, names) of the one simulator the learners of these configs (each a config's `params`) share."""
    first = configs[0]['config']
    env_config = dict(first.get('env_config') or {})
    names = [params['config'].get('full_experiment_name') or params['config']['name'] for params in configs]
    if env_config.get('opponent', 'self') != 'self':
        raise ValueError(f"a population's configs have opponent: self (every player is a learner's); got {env_config.get('opponent')!r}")
    for params, name in zip(configs, names):
        if dict(params['config'].get('env_config') or {}) != env_config:
            raise ValueError(f"the learners share one simulator, so the same env_config: {name}'s differs from {names[0]}'s")
        if params['config']['num_actors'] != first['num_actors']:
            raise ValueError(f"the learners have one actor a scene, so the same num_actors: {name} has "
                             f"{params['config']['num_actors']}, {names[0]} {first['num_actors']}")
    players = max(1, 2 * int(env_config.get('team_size', 0)))
    if len(configs) != players:
        raise ValueError(f'a population has a learner for every player of a scene: {players} players, {len(configs)} configs')
    if len(set(names)) != len(names):
        raise ValueError(f'the learners write to their own folders, so their names differ; got {names}')
    return env_config, int(first['num_actors']), names


def learner_params(params, population, learner):
    """A config's `params` with the shared env in place of its own simulator."""
    params = deepcopy(params)
    params['config']['env_name'] = 'mjlab_soccer_shared'
    params['config']['env_config'] = {'population': population, 'learner': int(learner)}
    return params
