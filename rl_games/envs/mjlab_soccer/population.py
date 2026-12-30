"""Several learners on one G1 soccer simulator.

The simulator runs with `opponent: self` (every player of every scene is an actor), and a `Population` deals the
learners onto the players: every scene has each learner on one of its players, at random, and a scene that
restarts is dealt again. So a learner plays beside every other learner and against every other learner, and no
player of the simulator is a frozen checkpoint. Fewer learners than players share the players evenly: two
learners have a whole team each, at either end (two networks that only meet as opponents); any other number has
its players dealt at random, so a learner also plays beside and against itself. When the env has goalkeepers' seats
(`spawn.goalie: both`, or `orders` with a `keeper`), the first two learners are the goalkeepers, at either end, and the others share the field.
A learner is an ordinary rl_games
agent in a thread of its own; its env is a `View`: its players of every scene, scene by scene, as its actors.
The learners are built one after another
(torch's script compiler does not take four at once). A step of a view waits until every learner
has acted, then the thread that runs `Population.serve` (the one that built the simulator) steps the simulator
once. The learners get the step's results in turn (`in_turn`): the first works until it has acted again (its
update too, when its rollout ends), then the second, so one learner's thread uses the GPU at a time. Six threads
issuing their small GPU calls at once took 66 ms of a 109 ms round at 1,024 scenes of 3v3; in turn a learner
collects 1.7 times the steps a second. A learner's checkpoints are ordinary ones (a team of two copies of it is measured as any other).

    python -m rl_games.envs.mjlab_soccer_tools population --configs A.yaml B.yaml C.yaml D.yaml --checkpoint START.pth

The configs are ordinary soccer configs with `opponent: self` that agree on `env_config` and `num_actors`
(a learner's actors: the scenes times its players in a scene); the simulator's seed is the first config's.
"""
import threading

import torch

from rl_games.common.held_noise import hold_noise
from rl_games.common.ivecenv import IVecEnv


class Population:
    def __init__(self, env, learners, seed=0, names=None, report=0, in_turn=True):
        if int(learners) < 1 or env.players % int(learners):
            raise ValueError(f'the learners of a population share the players of a scene evenly: {env.players} players, {learners} learners')
        self.env, self.learners = env, int(learners)
        self.per = env.players // self.learners                # a learner's players in a scene
        self.teams = self.learners == 2 and self.per > 1        # two learners: a whole team each
        self.keepers = tuple(getattr(env, 'keepers', ()))       # the goalkeepers' seats: the first learners play these
        if self.keepers and self.per > 1:
            raise ValueError(f'goalkeepers have learners of their own, so every player has one: {env.players} players, {learners} learners')
        self.names = list(names) if names else [chr(ord('a') + k) for k in range(self.learners)]
        self.report = int(report)
        self.in_turn = bool(in_turn)                            # the learners work between two steps one at a time
        self.rng = torch.Generator().manual_seed(int(seed) + 4409)
        self._obs = env.reset()
        self._device = self._obs['obs'].device
        self._goals = torch.zeros(2, self.learners, dtype=torch.float64, device=self._device)      # scored, conceded
        self.rows = torch.arange(env.num_envs, device=self._device)
        self.slot = self._deal(env.num_envs)                    # (scenes, players): learner k's players are columns k * per to (k + 1) * per
        self._steps = 0
        self._turn = threading.Condition()
        self._env_lock = threading.Lock()                       # the simulator's own random numbers, one caller at a time
        self._actions, self._results, self._stopped = [None] * self.learners, [None] * self.learners, None
        self._held = None                                       # in turn: the step's results the learners have not been given yet
        self._ready = [False] * self.learners                   # a learner is built and has asked for its first observation

    def _deal(self, scenes):
        if self.teams:
            away = torch.rand(scenes, 1, generator=self.rng) < 0.5                  # the first learner plays away
            return (torch.arange(self.env.players) + away * self.per).remainder(self.env.players).to(self._device)
        kinds = [seats for seats in (self.keepers, [seat for seat in range(self.env.players) if seat not in self.keepers]) if seats]
        dealt = [torch.tensor(seats)[torch.rand(scenes, len(seats), generator=self.rng).argsort(dim=1)] for seats in kinds]
        return torch.cat(dealt, dim=1).to(self._device)

    def _mine(self, slot, k):
        """(scenes, per): learner k's players."""
        return slot[:, k * self.per:(k + 1) * self.per]

    def _pick(self, values, slot, k):
        """Learner k's rows of a tensor with a row for every player of every scene: scene by scene, its players."""
        mine = values.reshape(self.env.num_envs, self.env.players, *values.shape[1:])[self.rows[:, None], self._mine(slot, k)]
        return mine.reshape(self.env.num_envs * self.per, *values.shape[1:])

    def view(self, k):
        if not 0 <= int(k) < self.learners:
            raise ValueError(f'learner {k}: the population has learners 0 to {self.learners - 1}')
        return View(self, int(k))

    def observation(self, k):
        return {key: self._pick(value, self.slot, k) for key, value in self._obs.items()}

    # --- one step of the simulator ------------------------------------------------------------------------------

    @torch.no_grad()
    def round(self, actions):
        """One step: `actions[k]` are learner k's, a row for each of its players, scene by scene. Returns every
        learner's (obs, reward, dones, infos)."""
        n, p = self.env.num_envs, self.env.players
        first = torch.as_tensor(actions[0], device=self._device)
        joined = torch.zeros(n, p, *first.shape[1:], dtype=first.dtype, device=self._device)
        for k, action in enumerate(actions):
            action = torch.as_tensor(action, device=self._device, dtype=first.dtype)
            joined[self.rows[:, None], self._mine(self.slot, k)] = action.reshape(n, self.per, *first.shape[1:])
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
        away = (slot >= self.env.team_size).long()              # (scenes, players): the team of the player in that column
        scored, conceded = goals.gather(1, away), goals.gather(1, 1 - away)
        mean = lambda count: count.reshape(-1, self.learners, self.per).mean(dim=2).sum(dim=0)    # a goal counts once a team, not once a player
        self._goals += torch.stack([mean(scored), mean(conceded)])

    def pop_goals(self):
        """Goals every learner's teams scored and conceded since the last call."""
        scored, conceded = (row.round().long().tolist() for row in self._goals)
        self._goals.zero_()
        return scored, conceded

    def report_line(self, names, scored, conceded):
        share = lambda s, c: f'{100 * s / (s + c):.1f}%' if s + c else 'no goals'
        parts = ', '.join(f'{name} {share(s, c)} ({s}:{c})' for name, s, c in zip(names, scored, conceded))
        how = 'with every ally against every pair' if self.per == 1 else "of its team" if self.teams else "of its players' teams"
        return f'population at step {self._steps}: goal share {how}: {parts}'

    # --- the learners' threads ----------------------------------------------------------------------------------

    def act(self, k, actions):
        """Learner k's step: waits for the others, returns its part of the simulator's step."""
        with self._turn:
            if self._stopped:
                raise RuntimeError(f'the population stopped: {self._stopped}')
            self._actions[k] = actions
            if self._held is not None and k + 1 < self.learners:    # in turn: this learner has acted, the next one goes on
                self._results[k + 1] = self._held[k + 1]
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
                if self.in_turn:                # the first learner goes on; each one that has acted lets the next go on
                    self._held, self._results[0] = results, results[0]
                else:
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


def take_turns(agent, lock):
    """The agent's updates take turns with those of every other agent given the same lock: it takes the lock when its
    rollout (`play_steps`) ends and gives it back when `train_epoch` returns, or fails. The rollouts are not held:
    a learner's step waits for every other learner's anyway. Six learners updating at once keep six updates'
    working memory on the GPU together (27 GB for six G1 3v3 learners with a mirror loss)."""
    play_steps, train_epoch, mine = agent.play_steps, agent.train_epoch, threading.local()

    def play(*args, **kwargs):
        result = play_steps(*args, **kwargs)
        lock.acquire()
        mine.held = True
        return result

    def epoch(*args, **kwargs):
        try:
            return train_epoch(*args, **kwargs)
        finally:
            if getattr(mine, 'held', False):
                mine.held = False
                lock.release()

    agent.play_steps, agent.train_epoch = play, epoch
    return agent


def learner(agent, config, lock):
    """An agent as one of a population: `noise_hold: STEPS` in its config holds its noise (`hold_noise`)."""
    if config.get('noise_hold'):
        hold_noise(agent, config['noise_hold'])
    return take_turns(agent, lock)


class View(IVecEnv):
    """A learner's env: its players of every scene as its actors, scene by scene, as the population dealt them.
    A learner's agent gets it as its config's `vec_env` (with `env_info`), in place of a simulator of its own."""

    def __init__(self, population, learner):
        self.population, self.learner = population, learner
        self.num_actors = population.env.num_envs * population.per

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


def players_of(env_config):
    """The players of a scene of this game."""
    return max(1, 2 * int(env_config.get('team_size', 0)))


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
            raise ValueError(f"the learners have the same players in every scene, so the same num_actors: {name} has "
                             f"{params['config']['num_actors']}, {names[0]} {first['num_actors']}")
    players = players_of(env_config)
    if players % len(configs):
        raise ValueError(f'the learners of a population share the players of a scene evenly: {players} players, {len(configs)} configs')
    per = players // len(configs)
    if int(first['num_actors']) % per:
        raise ValueError(f"a learner has {per} players a scene, so num_actors is a multiple of it; got {first['num_actors']}")
    if len(set(names)) != len(names):
        raise ValueError(f'the learners write to their own folders, so their names differ; got {names}')
    return env_config, int(first['num_actors']) // per, names

