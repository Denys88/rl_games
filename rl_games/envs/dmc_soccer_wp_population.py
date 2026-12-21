"""A population of PPO learners in one batch of the Warp-kernel soccer env (dmc_soccer_wp), on one GPU.

The env is built once with `population`: every learner is a team, the learners play each other (and themselves,
and frozen snapshots of the population) in one batch, and all four players of a match between two learners
give training data. Each learner is a plain rl_games agent (`a2c_continuous`) whose env is a `TeamView`: its
team's rows of the shared env, as views of the kernels' memory. The agents run rl_games' own `train()`, one
thread each. A thread writes its actions into its slice of the env's action array and waits; when every
agent has, the main thread steps the env once and lets them go on. At the end of every epoch the agents wait
again, and the main thread does what concerns the population: the frozen teams' snapshots, the log, and PBT.

PBT here is rl_games' own rule and mutation functions (`select_dexpbt`, `mutate`, `clamp_to_bounds`), applied
in the process: a replaced member takes a copy of the donor's weights, optimizer and normalizers and goes on
in its own rows. A member's fitness is its goal difference per game against the other learners, counted by
the env over the last epochs before the iteration.

    python -m rl_games.envs.dmc_soccer_wp_population \\
        --cfg rl_games/configs/dm_control/boxhead_soccer_2v2_wp.yaml --run-dir runs/population \\
        --learners 8 --cross 448 --own 448 --frozen 2 --versus 512

Every learner then has 16,384 rows (36,864 matches in all): 77% of them against the other learners, 11%
against itself, 12% against snapshots. docs/DMC_SOCCER_WP.md has the design and what was measured.
"""

import argparse
import copy
import glob
import json
import os
import random
import threading
import time
import types

import torch

from rl_games.common.algo_observer import DefaultAlgoObserver
from rl_games.common.ivecenv import IVecEnv
from rl_games.common.pbt.mutation import clamp_to_bounds, mutate
from rl_games.common.pbt.pbt_utils import select_dexpbt
from rl_games.envs.dmc_soccer_warp import LazyArray, TorchFrozenPolicy

# what PBT changes: the value, rl_games' mutation function for it, and its bounds
EVOLVED = {'gamma': ('mutate_discount', (0.98, 0.999)), 'kl_threshold': ('mutate_float', (0.004, 0.016)),
           'vel_ball_w': ('mutate_float', (0.05, 2.0)), 'vel_player_w': ('mutate_float', (0.02, 1.0)),
           'time_w': ('mutate_float', (0.005, 0.2))}
WEIGHT_COLUMN = {'vel_ball_w': 2, 'vel_player_w': 3, 'time_w': 4}       # columns of SoccerWp.weights
AGENT_KEYS = ('gamma', 'kl_threshold')
# the DexPBT rule's settings. PbtCfg's defaults, except: the worst quarter can be replaced, a replacement needs
# a lead of 0.2 goals per game, and a mutation changes a value by a factor of at most 1.5. interval and window
# are in epochs.
RULE = dict(replace_fraction_worst=0.25, replace_fraction_best=0.3, replace_threshold_frac_std=0.5,
            replace_threshold_absolute=0.2, replace_threshold_frac_absolute=0.05, mutation_rate=0.25,
            change_range=(1.1, 1.5), initial_mutation=True, interval=100, window=10)
WEAK_RANDOM = 0.3       # the league's random_weak: what a frozen team plays until the population has a snapshot


def population_pairs(learners, frozen, cross, own, versus):
    """The blocks of matches of a population, as SoccerWp's `population.pairs`: every learner at home to every
    other learner in `cross` matches, against itself in `own`, and against every frozen team in `versus`, half
    of them at home. Teams 0..learners-1 learn, the frozen ones follow."""
    pairs = [[i, j, cross] for i in range(learners) for j in range(learners) if i != j]
    pairs += [[i, i, own] for i in range(learners)]
    for i in range(learners):
        for f in range(learners, learners + frozen):
            pairs += [[i, f, versus - versus // 2], [f, i, versus // 2]]
    return [pair for pair in pairs if pair[2] > 0]


class Stopped(RuntimeError):
    """Raised in a member that waits when the population has stopped for another reason."""


class Conductor:
    """Where the members' threads meet the main thread. A member hands in ('step': its actions are written;
    'epoch': its epoch is over) and waits. When every member has handed in, the main thread does the work
    (`conduct`) and releases them. The members run in step, so they always hand in the same thing."""

    def __init__(self, members):
        self.members, self.alive, self.arrived, self.turn, self.kind, self.error = members, members, 0, 0, None, None
        self.cv = threading.Condition()

    def hand_in(self, kind):
        with self.cv:
            if self.error is None and self.arrived and self.kind != kind:
                self.error = RuntimeError(f'the members are out of step: one is at {kind!r}, another at {self.kind!r}')
                self.cv.notify_all()
            if self.error is not None:
                raise Stopped('the population has stopped')
            self.kind, turn = kind, self.turn
            self.arrived += 1
            self.cv.notify_all()
            while self.turn == turn and self.error is None:
                self.cv.wait()
            if self.error is not None:
                raise Stopped('the population has stopped')

    def leave(self, error=None):
        """A member's thread ends, with the error that ended it if there was one."""
        with self.cv:
            self.alive -= 1
            if error is not None and not isinstance(error, Stopped) and self.error is None:
                self.error = error
            self.cv.notify_all()

    def fail(self, error):
        with self.cv:
            if self.error is None:
                self.error = error
            self.cv.notify_all()

    def wait_all(self):
        """Main thread: wait until every member has handed in and return what; None when all have left."""
        with self.cv:
            while self.error is None and self.alive > 0 and self.arrived < self.alive:
                self.cv.wait()
            if self.error is None and 0 < self.alive < self.members:
                self.error = RuntimeError(f'{self.members - self.alive} of {self.members} members ended while the '
                                          f'others go on: the members are out of step')
                self.cv.notify_all()
            if self.error is not None:
                raise self.error
            return None if self.alive == 0 else self.kind

    def release(self):
        with self.cv:
            self.arrived = 0
            self.turn += 1
            self.cv.notify_all()


def conduct(conductor, on_step, on_epoch=None):
    """The main thread's loop: every time all members have handed in, step the env or close the epoch.
    Returns the number of steps when the members have all ended; an error of a member, or of the work
    itself, stops every member and is raised here."""
    rounds = 0
    while True:
        kind = conductor.wait_all()
        if kind is None:
            return rounds
        try:
            if kind == 'step':
                on_step()
                rounds += 1
            elif on_epoch is not None:
                on_epoch()
        except BaseException as error:
            conductor.fail(error)
            raise
        conductor.release()


class TeamView(IVecEnv):
    """One team's rows of the shared env, as the env of one rl_games agent. What it returns are views of the
    kernels' memory; they change when the env is stepped, which happens only while every agent waits."""

    def __init__(self, env, team, conductor):
        lo, hi = env.team_rows[team]
        self.env, self.team, self.rows, self.conductor = env, team, hi - lo, conductor
        self.obs, self.reward, self.done, self.actions = env.obs[lo:hi], env.reward[lo:hi], env.done_rows[lo:hi], env.actions[lo:hi]
        self.infos = {key: LazyArray(value.tensor[lo:hi]) if isinstance(value, LazyArray) else value[lo:hi]
                      for key, value in env.infos.items()}

    def reset(self):
        return self.obs                          # the population resets the env once, before the agents start

    def step(self, actions):
        self.actions.copy_(torch.as_tensor(actions, device=self.env.device).reshape(self.actions.shape))
        self.conductor.hand_in('step')
        return self.obs, self.reward, self.done, self.infos

    def get_number_of_agents(self):
        return 1

    def get_env_info(self):
        return self.env.get_env_info()

    def set_train_info(self, env_frames, *args, **kwargs):
        pass

    def get_env_state(self):
        return None

    def set_env_state(self, env_state):
        pass


class MemberObserver(DefaultAlgoObserver):
    """rl_games' default observer, and the member's stop at the end of every epoch."""

    def __init__(self, conductor):
        super().__init__()
        self.conductor = conductor

    def after_print_stats(self, frame, epoch_num, total_time):
        super().after_print_stats(frame, epoch_num, total_time)
        self.conductor.hand_in('epoch')


def build_agent(params, env, train_dir, name, seed, rows, observer):
    """A plain rl_games agent on an env that exists already: rl_games builds none of its own. Its files go to
    <train_dir>/<name>/{nn,summaries}."""
    from rl_games.torch_runner import Runner
    params = copy.deepcopy(params)
    params['params']['seed'] = seed
    params['params']['config'].update(num_actors=rows, train_dir=train_dir, full_experiment_name=name)
    runner = Runner(algo_observer=observer)
    runner.load(params)
    runner.params['config']['env_info'] = env.get_env_info()
    runner.params['config']['vec_env'] = env
    return runner.algo_factory.create(runner.algo_name, base_name='run', params=runner.params)


class Population:
    """`learners` rl_games agents on one SoccerWp env, with `frozen` teams that play snapshots of them.
    Needs CUDA and mujoco_warp, as the env does.

    params: an rl_games yaml as a dict; its env_config is the game (the opponent and league keys are replaced),
    the rest is every learner's recipe. pbt: None, or a dict over RULE (interval and window in epochs).
    """

    def __init__(self, params, run_dir, learners, cross, own=0, frozen=0, versus=0, seed=7, device='cuda:0', pbt=None,
                 frozen_refresh=2, log_every=10, out=print):
        from rl_games.envs.dmc_soccer_wp import SoccerWp          # here: the env needs warp, the rest of this file does not
        config = params['params']['config']
        self.run_dir, self.learners, self.frozen_teams, self.cross, self.seed = run_dir, learners, frozen, cross, seed
        self.frozen_refresh, self.log_every, self.out = frozen_refresh, log_every, out
        os.makedirs(run_dir, exist_ok=True)
        pairs = population_pairs(learners, frozen, cross, own, versus)
        env_config = {k: v for k, v in config['env_config'].items() if not k.startswith('league_')}
        env_config.update(opponent='self', seed=seed, device=device, population={'teams': learners + frozen, 'pairs': pairs})
        self.env_config = env_config
        players = 2 * int(env_config.get('team_size', 2))
        self.matches = sum(count for _, _, count in pairs)
        self.env = SoccerWp('population', self.matches * players, **env_config)
        self.rows = [hi - lo for lo, hi in self.env.team_rows]
        self.horizon = int(config['horizon_length'])
        self.conductor = Conductor(learners)
        self.views = [TeamView(self.env, i, self.conductor) for i in range(learners)]
        if out is not print:
            params = copy.deepcopy(params)
            params['params']['config']['print_stats'] = False
        self.agents = [build_agent(params, self.views[i], run_dir, f'member{i}', self.member_seed(i), self.rows[i],
                                   MemberObserver(self.conductor)) for i in range(learners)]
        start = {'gamma': float(config['gamma']), 'kl_threshold': float(config['kl_threshold'])}
        start.update({key: float(self.env.weights[0, column]) for key, column in WEIGHT_COLUMN.items()})
        start.update({key: round(value, 6) for key, value in start.items() if key in WEIGHT_COLUMN})
        self.params_of = [dict(start) for _ in range(learners)]
        self.frozen = [None] * frozen
        self._rng = random.Random(seed)
        self._noise = torch.Generator(device=self.env.device)
        self._noise.manual_seed(seed + 99)
        self.epoch, self.rounds, self.iteration, self._window_start = 0, 0, 0, 0
        self.pbt = None
        if pbt is not None and learners > 1:
            self.pbt = dict(RULE, **pbt)
            self.rule = types.SimpleNamespace(force_outcome=None, num_policies=learners, **{
                k: self.pbt[k] for k in ('replace_fraction_worst', 'replace_fraction_best', 'replace_threshold_frac_std',
                                         'replace_threshold_absolute', 'replace_threshold_frac_absolute')})
            if self.pbt['initial_mutation']:
                # as rl_games' PBT starts a population: the agent's values only, not the env's
                for i in range(learners):
                    self.set_params(i, self._mutated(self.params_of[i], AGENT_KEYS, random.Random(f'pbt-init:{seed}:{i}')))

    def member_seed(self, index):
        return self.seed + 1_000_003 * (index + 1)

    # --- the members' values ---------------------------------------------------------------------------------

    def _mutated(self, base, keys=None, rng=None):
        """`base` after rl_games' mutation and bounds; drawn again while nothing changed."""
        mutations = {key: fn for key, (fn, _) in EVOLVED.items() if keys is None or key in keys}
        bounds = {key: tuple(bound) for key, (_, bound) in EVOLVED.items()}
        state = random.getstate()
        if rng is not None:
            random.setstate(rng.getstate())
        try:
            new = dict(base)
            for _ in range(20):
                new = clamp_to_bounds(mutate(base, mutations, self.pbt['mutation_rate'], tuple(self.pbt['change_range'])), bounds)
                if new != base:
                    break
        finally:
            if rng is not None:
                random.setstate(state)
        return new

    def set_params(self, index, params):
        """Give member `index` these values: the agent's own, and its team's shaping weights in the env."""
        agent = self.agents[index]
        for key in AGENT_KEYS:
            agent.set_param(key, params[key])
        for key, column in WEIGHT_COLUMN.items():
            self.env.weights[index, column] = float(params[key])
        self.params_of[index] = dict(params)

    def _load(self, index, state):
        self.agents[index].set_full_state_weights(state, set_epoch=False)

    def transfer(self, recipient, donor):
        """The recipient becomes a copy of the donor: weights, normalizers, optimizer, learning rate, values."""
        self._load(recipient, copy.deepcopy(self.agents[donor].get_full_state_weights()))
        self.set_params(recipient, self.params_of[donor])

    # --- the population's own work, on the main thread while the members wait ----------------------------------

    def fitness(self, steps):
        """Per learner, its goal difference per game against the other learners over the `steps` env steps
        since the tally was zeroed (a game: max_episode_steps)."""
        n = self.learners
        games = 2 * (n - 1) * self.cross * steps / self.env.max_steps
        if games <= 0:
            return [0.0] * n
        table = self.env.results()[:n, :n].double().cpu()
        scored, received = table.sum(1) - table.diagonal(), table.sum(0) - table.diagonal()
        return ((scored - received) / games).tolist()

    def pbt_iteration(self, fitness):
        """rl_games' DexPBT rule for every member on the same ranking, then the transfers and mutations."""
        n = self.learners
        self.iteration += 1
        objectives = dict(enumerate(fitness))
        order = list(range(n))
        self._rng.shuffle(order)
        picks = [select_dexpbt(objectives, i, fitness[i], None, self.rule, order=order) for i in range(n)]
        donors = {source for i, (source, _) in enumerate(picks) if source is not None and source != i}
        states = {d: copy.deepcopy(self.agents[d].get_full_state_weights()) for d in donors}
        values = {d: dict(self.params_of[d]) for d in donors}
        decisions = []
        for i, (source, reason) in enumerate(picks):
            decision = {'member': i, 'source': source, 'reason': reason}
            if source is not None:
                if source != i:
                    self._load(i, states[source])
                new = self._mutated(values[source] if source != i else self.params_of[i])
                self.set_params(i, new)
                decision['params'] = new
            decisions.append(decision)
        frames = int(self.agents[0].frame)
        record = {'iteration': self.iteration, 'epoch': self.epoch, 'frames': frames, 'time': time.time(),
                  'fitness': list(fitness), 'goals': self.env.results().tolist(), 'decisions': decisions,
                  'params': [dict(p) for p in self.params_of]}
        with open(os.path.join(self.run_dir, 'pbt.jsonl'), 'a') as file:
            file.write(json.dumps(record) + '\n')
        changed = ', '.join(f"{d['member']}<-{d['source']}" for d in decisions if d['source'] is not None) or 'none'
        self._say(f'PBT iteration {self.iteration} at epoch {self.epoch}: fitness ' + ' '.join(f'{f:+.3f}' for f in fitness)
                  + f'; changed: {changed}')
        return record

    def refresh_frozen(self):
        """As the league does: the first frozen team plays the newest checkpoint of the population, every
        other one a checkpoint drawn from all of them."""
        files = sorted(glob.glob(os.path.join(self.run_dir, 'member*', 'nn', 'last_*.pth')), key=os.path.getmtime)
        if not files or not self.frozen_teams:
            return
        picks = [files[-1]] + [self._rng.choice(files) for _ in range(self.frozen_teams - 1)]
        for slot, path in enumerate(picks):
            if self.frozen[slot] is None or self.frozen[slot].path != path:
                self.frozen[slot] = TorchFrozenPolicy(path, self.env.device)

    @torch.no_grad()
    def frozen_actions(self):
        """The frozen teams' actions for the coming step, written into their rows; weak random play until
        the population has saved a checkpoint, as in the league."""
        env = self.env
        for slot, net in enumerate(self.frozen):
            lo, hi = env.team_rows[self.learners + slot]
            if net is None:
                shape = env.actions[lo:hi].shape
                env.actions[lo:hi] = (torch.rand(shape, device=env.device, generator=self._noise) * 2 - 1) * WEAK_RANDOM
            else:
                env.actions[lo:hi] = net.act(env.obs[lo:hi])

    def _step(self):
        self.frozen_actions()
        self.env.step(self.env.actions)
        self.rounds += 1

    def _epoch(self):
        self.epoch += 1
        epoch = self.epoch
        if self.frozen_teams and epoch % self.frozen_refresh == 0:
            self.refresh_frozen()
        if self.pbt is not None:
            interval, window = self.pbt['interval'], min(self.pbt['window'], self.pbt['interval'])
            if epoch % interval == 0:
                self.pbt_iteration(self.fitness(self.rounds - self._window_start))
            if (epoch + window) % interval == 0:
                self.env.tally.zero_()
                self._window_start = self.rounds
        if epoch % self.log_every == 0 or epoch == 1:
            self._log()

    def _say(self, line):
        line = f"{time.strftime('%H:%M:%S')} {line}"
        with open(os.path.join(self.run_dir, 'population.log'), 'a') as file:
            file.write(line + '\n')
        self.out(line)

    def _log(self):
        now, frames = time.time(), int(self.agents[0].frame)
        rate = (frames - self._logged[1]) * self.learners / max(now - self._logged[0], 1e-9)
        self._logged = (now, frames)
        rewards = ' '.join(f'{float(a.game_rewards.get_mean().reshape(-1)[0]):.0f}' if a.game_rewards.current_size > 0 else '-'
                           for a in self.agents)
        self._say(f'epoch {self.epoch} frames per member {frames / 1e6:.2f}M, all members {rate / 1e3:.0f}k frames/s, '
                  f'mean rewards {rewards}')

    def _member(self, index):
        try:
            self.agents[index].train()
        except BaseException as error:
            self.conductor.leave(error)
        else:
            self.conductor.leave()

    def train(self):
        self.env.reset()
        self.env.tally.zero_()
        self._logged = (time.time(), 0)
        threads = [threading.Thread(target=self._member, args=(i,), name=f'member{i}', daemon=True) for i in range(self.learners)]
        for thread in threads:
            thread.start()
        try:
            conduct(self.conductor, self._step, self._epoch)
        finally:
            for thread in threads:
                thread.join(60)
        self._say(f'done: {self.epoch} epochs, {int(self.agents[0].frame) / 1e6:.1f}M frames per member')


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cfg', required=True, help='rl_games yaml: the game (env_config) and every learner\'s recipe')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--learners', type=int, default=8)
    parser.add_argument('--cross', type=int, required=True, help='matches of every learner at home to every other learner')
    parser.add_argument('--own', type=int, default=0, help='matches of every learner against itself')
    parser.add_argument('--frozen', type=int, default=0, help='teams that play snapshots of the population')
    parser.add_argument('--versus', type=int, default=0, help='matches of every learner against every frozen team')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-epochs', type=int, default=None)
    parser.add_argument('--no-pbt', action='store_true')
    parser.add_argument('--interval-frames', type=float, default=100e6, help='frames of a member between PBT iterations')
    parser.add_argument('--window-epochs', type=int, default=10, help='epochs before an iteration over which the goals are counted')
    parser.add_argument('--frozen-refresh', type=int, default=2, help='epochs between two looks for new snapshots')
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='values of RULE, e.g. replace_threshold_absolute=0.2')
    args = parser.parse_args()
    params = yaml.safe_load(open(args.cfg))
    config = params['params']['config']
    if args.max_epochs is not None:
        config['max_epochs'] = args.max_epochs
    config['name'] = os.path.basename(os.path.normpath(args.run_dir))
    config['print_stats'] = False
    # a learner's rows: its players in the matches against the others (home and away), itself (both sides), the frozen teams
    rows = int(config['env_config'].get('team_size', 2)) * (2 * (args.learners - 1) * args.cross + 2 * args.own + args.frozen * args.versus)
    pbt = None
    if not args.no_pbt:
        pbt = {'interval': max(1, round(args.interval_frames / (int(config['horizon_length']) * rows))), 'window': args.window_epochs}
        pbt.update({key: yaml.safe_load(value) for key, value in (item.split('=', 1) for item in args.set)})
    population = Population(params, args.run_dir, args.learners, args.cross, args.own, args.frozen, args.versus, seed=args.seed,
                            device=args.device, pbt=pbt, frozen_refresh=args.frozen_refresh, log_every=args.log_every)
    population._say(f'population: {args.learners} learners, {population.rows[0]} rows each, {population.matches} matches, '
                    f'{args.frozen} frozen teams, {config["max_epochs"]} epochs of {int(config["horizon_length"])} steps, PBT {pbt}')
    population.train()


if __name__ == '__main__':
    main()
