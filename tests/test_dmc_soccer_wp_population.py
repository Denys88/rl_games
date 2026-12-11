"""A population of rl_games PPO learners in one batch of the Warp-kernel soccer env
(rl_games/envs/dmc_soccer_wp_population.py).

The meeting point of the learners' threads and the agent behind a view of an env are tested on a small
deterministic env and run anywhere; the tests on the real env need CUDA and mujoco_warp.
"""

import glob
import json
import os
import shutil
import threading
import time

import gymnasium
import pytest
import torch
import yaml

pytest.importorskip('mujoco')
pytest.importorskip('dm_control.locomotion.soccer')

from rl_games.common.algo_observer import DefaultAlgoObserver  # noqa: E402
from rl_games.common.ivecenv import IVecEnv  # noqa: E402
from rl_games.envs.dmc_soccer_warp import TorchFrozenPolicy  # noqa: E402
from rl_games.envs.dmc_soccer_wp_population import (EVOLVED, Conductor, MemberObserver, Population, TeamView,  # noqa: E402
                                                    build_agent, conduct, population_pairs)

try:
    import mujoco_warp  # noqa: F401
    HAS_WARP = torch.cuda.is_available()
except ImportError:
    HAS_WARP = False
if HAS_WARP:
    from rl_games.envs.dmc_soccer_wp import SoccerWp
needs_warp = pytest.mark.skipif(not HAS_WARP, reason='needs CUDA and mujoco_warp')

DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
BASE = os.path.join(os.path.dirname(__file__), '..', 'rl_games', 'configs', 'dm_control', 'boxhead_soccer_2v2_wp.yaml')
SCRATCH = None
GAME = dict(team_size=2, pitch_scale=0.6, enable_field_box=True, player_margin=2.5, terminate_on_goal=False,
            max_episode_steps=40, goal_w_score=150.0, goal_w_concede=0.0, vel_ball_w=0.5, vel_player_w=0.25,
            time_w=0.05, team_chase=True, dense_anneal_steps=0, seed=3, device=DEVICE, opponent='self')


@pytest.fixture(autouse=True)
def scratch(tmp_path):
    """Every test writes its runs under a folder of its own."""
    global SCRATCH
    SCRATCH = str(tmp_path)
    yield
    SCRATCH = None


def write_snapshot(path, seed):
    """A league snapshot: the checkpoint of a small policy with random weights."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape: torch.randn(*shape, generator=g)
    model = {'running_mean_std.running_mean': r(113) * 0.5, 'running_mean_std.running_var': r(113).abs() + 0.5,
             'a2c_network.actor_mlp.0.weight': r(64, 113) * 0.1, 'a2c_network.actor_mlp.0.bias': r(64) * 0.1,
             'a2c_network.actor_mlp.2.weight': r(32, 64) * 0.15, 'a2c_network.actor_mlp.2.bias': r(32) * 0.1,
             'a2c_network.mu.weight': r(3, 32) * 0.2, 'a2c_network.mu.bias': r(3) * 0.1}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({'model': model}, path)


def small(**config):
    """The shipped recipe, shrunk: rollouts of 8 steps, games of 40."""
    with open(BASE) as file:
        params = yaml.safe_load(file)
    cfg = params['params']['config']
    cfg.update(horizon_length=8, mini_epochs=2, max_epochs=2, save_frequency=1, save_best_after=10 ** 9,
               device=DEVICE, device_name=DEVICE)
    cfg['env_config']['device'] = DEVICE
    cfg.update(config)
    cfg['env_config']['max_episode_steps'] = 40
    return params


def fresh(name):
    path = os.path.join(SCRATCH, name)
    shutil.rmtree(path, ignore_errors=True)
    return path


def close(a, b, what, atol, rtol=0.0):
    a, b = a.float(), b.float()
    assert a.shape == b.shape, f'{what}: shapes {tuple(a.shape)} and {tuple(b.shape)}'
    gap = (a - b).abs() - rtol * b.abs()
    assert float(gap.max()) <= atol, f'{what}: off by {float(gap.max()):.3g} (allowed {atol} + {rtol} relative)'


def same(a, b, what):
    assert a.shape == b.shape, f'{what}: shapes {tuple(a.shape)} and {tuple(b.shape)}'
    differ = a.float().cpu() != b.float().cpu()
    assert not differ.any(), f'{what}: {int(differ.sum())} of {differ.numel()} differ'


def tensors(agent):
    """Every tensor of a learner's state: the model with its normalizers, and the optimizer's moments."""
    found = dict(agent.model.state_dict())
    for index, state in enumerate(agent.optimizer.state_dict()['state'].values()):
        for key, value in state.items():
            if torch.is_tensor(value):
                found[f'optimizer.{index}.{key}'] = value
    return found


def run_members(conductor, bodies):
    def member(body):
        try:
            body()
        except BaseException as error:
            conductor.leave(error)
        else:
            conductor.leave()
    threads = [threading.Thread(target=member, args=(body,), daemon=True) for body in bodies]
    for thread in threads:
        thread.start()
    return threads


def test_the_pairs_give_every_learner_the_same_rows():
    pairs = population_pairs(learners=3, frozen=2, cross=8, own=4, versus=6)
    assert [8] * 6 == [count for home, away, count in pairs if home != away and max(home, away) < 3]
    assert sorted((home, away) for home, away, _ in pairs if home != away and max(home, away) < 3) == \
        [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    sides = [0] * 5
    for home, away, count in pairs:
        sides[home] += count
        sides[away] += count
    assert sides[:3] == [2 * 2 * 8 + 2 * 4 + 2 * 6] * 3, sides        # the others home and away, itself twice, the frozen
    assert sides[3:] == [3 * 6] * 2, sides
    assert population_pairs(learners=2, frozen=0, cross=5, own=0, versus=0) == [[0, 1, 5], [1, 0, 5]]


@needs_warp
def test_team_views_step_the_shared_env_once_per_round():
    cfg = dict(GAME, population={'teams': 3, 'pairs': [[0, 1, 8], [1, 2, 8], [2, 0, 8], [0, 0, 4], [1, 1, 4]]})
    env, ref = SoccerWp('test', 128, **cfg), SoccerWp('test', 128, **cfg)
    conductor = Conductor(3)
    views = [TeamView(env, team, conductor) for team in range(3)]
    assert [view.rows for view in views] == [48, 48, 32]
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(11)
    plan = [torch.rand(128, 3, generator=generator, device=DEVICE) * 2 - 1 for _ in range(6)]
    seen = [[] for _ in views]

    def body(team):
        lo, hi = env.team_rows[team]

        def run():
            seen[team].append((views[team].reset().clone(),))
            for actions in plan:
                obs, reward, done, infos = views[team].step(actions[lo:hi])
                seen[team].append((obs.clone(), reward.clone(), done.clone(), infos['time_outs'].clone()))
        return run

    env.reset()
    first = ref.reset().clone()
    counted = []

    def step():
        counted.append(1)
        env.step(env.actions)
    threads = run_members(conductor, [body(team) for team in range(3)])
    rounds = conduct(conductor, step)
    for thread in threads:
        thread.join(30)
    assert rounds == 6 and len(counted) == 6, (rounds, len(counted))
    for team, (lo, hi) in enumerate(env.team_rows):
        close(seen[team][0][0], first[lo:hi], f'team {team}: first observation', atol=1e-5)
    for step_index, actions in enumerate(plan):
        obs, reward, done, infos = ref.step(actions)
        for team, (lo, hi) in enumerate(env.team_rows):
            got = seen[team][step_index + 1]
            close(got[0], obs[lo:hi], f'step {step_index}, team {team}: observation', atol=5e-2, rtol=5e-3)
            close(got[1], reward[lo:hi], f'step {step_index}, team {team}: reward', atol=5e-2)
            same(got[2], done[lo:hi], f'step {step_index}, team {team}: done')
            same(got[3], infos['time_outs'][lo:hi], f'step {step_index}, team {team}: time-outs')


def test_a_member_that_fails_stops_the_others_and_its_error_comes_out():
    conductor, steps = Conductor(3), []

    def body(index):
        def run():
            for k in range(5):
                if index == 1 and k == 2:
                    raise ValueError('member 1 broke')
                conductor.hand_in('step')
        return run
    threads = run_members(conductor, [body(i) for i in range(3)])
    with pytest.raises(ValueError, match='member 1 broke'):
        conduct(conductor, lambda: steps.append(1))
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive(), 'a member still waits'
    assert len(steps) == 2, steps


def test_members_that_fall_out_of_step_are_an_error():
    conductor, steps = Conductor(3), []

    def body(count):
        def run():
            for _ in range(count):
                conductor.hand_in('step')
        return run
    threads = run_members(conductor, [body(2), body(4), body(4)])
    with pytest.raises(RuntimeError, match='out of step'):
        conduct(conductor, lambda: steps.append(1))
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive(), 'a member still waits'
    assert len(steps) == 2, steps


def test_an_error_in_the_step_itself_stops_the_members():
    conductor = Conductor(2)

    def run():
        for _ in range(3):
            conductor.hand_in('step')
    threads = run_members(conductor, [run, run])

    def step():
        raise FloatingPointError('the env broke')
    with pytest.raises(FloatingPointError):
        conduct(conductor, step)
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive(), 'a member still waits'


class Toy(IVecEnv):
    """A deterministic env with what SoccerWp hands out: rows that drift with the actions, written in place as
    the kernels write them, and an episode every 5 steps."""

    def __init__(self, rows, width=113):
        generator = torch.Generator(device=DEVICE)
        generator.manual_seed(1)
        self.device = torch.device(DEVICE)
        self.state = torch.randn(rows, width, generator=generator, device=DEVICE)
        self.mix = torch.randn(3, width, generator=generator, device=DEVICE) * 0.1
        self.obs, self.reward = self.state.clone(), torch.zeros(rows, device=DEVICE)
        self.done_rows, self.actions = torch.zeros(rows, dtype=torch.bool, device=DEVICE), torch.zeros(rows, 3, device=DEVICE)
        self.infos = {'time_outs': torch.zeros(rows, dtype=torch.bool, device=DEVICE)}
        self.team_rows, self.count = [(0, rows)], 0
        self.observation_space = gymnasium.spaces.Box(-float('inf'), float('inf'), (width,), dtype='float32')
        self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (3,), dtype='float32')

    def reset(self):
        return self.obs

    def step(self, actions):
        if actions is not self.actions:
            self.actions.copy_(actions)
        self.count += 1
        self.state.add_(self.actions @ self.mix).mul_(0.99)
        self.obs.copy_(self.state)
        self.reward.copy_(self.state[:, 0] * self.actions[:, 0])
        self.done_rows.fill_(self.count % 5 == 0)
        self.infos['time_outs'].fill_(self.count % 5 == 0)
        return self.obs, self.reward, self.done_rows, self.infos

    def get_number_of_agents(self):
        return 1

    def get_env_info(self):
        return {'observation_space': self.observation_space, 'action_space': self.action_space, 'agents': 1}


def test_an_agent_behind_a_view_trains_exactly_as_one_that_steps_the_env_itself():
    params = small(max_epochs=4, minibatch_size=1024)
    direct_env = Toy(256)
    direct = build_agent(params, direct_env, fresh('toy_direct'), 'member0', 77, 256, DefaultAlgoObserver())
    direct.train()

    env, conductor, epochs = Toy(256), Conductor(1), []
    agent = build_agent(params, TeamView(env, 0, conductor), fresh('toy_view'), 'member0', 77, 256, MemberObserver(conductor))
    threads = run_members(conductor, [agent.train])
    rounds = conduct(conductor, lambda: env.step(env.actions), lambda: epochs.append(1))
    for thread in threads:
        thread.join(30)
    assert rounds == 4 * 8 == direct_env.count == env.count and len(epochs) == 4, (rounds, direct_env.count, env.count, epochs)
    same(env.state, direct_env.state, 'the state of the two envs')
    assert float(direct_env.state.abs().max()) > 1.0
    for (name, a), b in zip(tensors(agent).items(), tensors(direct).values()):
        same(a, b, name)
    start = build_agent(params, Toy(256), fresh('toy_start'), 'member0', 77, 256, DefaultAlgoObserver())
    assert not torch.equal(start.model.state_dict()['a2c_network.mu.weight'], agent.model.state_dict()['a2c_network.mu.weight'])


@needs_warp
def test_a_population_of_one_trains_as_rl_games_does_on_the_same_env():
    """On the real env two runs of the same thing differ a little (the physics on the card is not exactly
    repeatable), so the loop is held to that difference: measured here with two runs of rl_games alone."""
    params = small(max_epochs=3, minibatch_size=1024)
    population = Population(params, fresh('one'), learners=1, cross=0, own=64, seed=5, device=DEVICE, out=lambda line: None)
    population.train()
    mine = population.agents[0]

    def alone(name, train=True):
        env = SoccerWp('alone', 256, **population.env_config)
        agent = build_agent(params, env, fresh(name), 'member0', population.member_seed(0), 256, DefaultAlgoObserver())
        if train:
            agent.train()
        return agent

    def gap(x, y):
        return max(float((a.float() - b.float()).abs().max()) for (key, a), b in
                   zip(x.model.state_dict().items(), y.model.state_dict().values()) if key.startswith('a2c_network'))
    first, second, start = alone('alone1'), alone('alone2'), alone('start', train=False)
    assert mine.frame == first.frame == 3 * 8 * 256 and mine.epoch_num == first.epoch_num == 3, (mine.frame, first.frame)
    loop, floor, moved = gap(mine, first), gap(first, second), gap(first, start)
    print(f'    network weights after 3 epochs: the loop against rl_games alone {loop:.3g}, rl_games alone twice {floor:.3g}, '
          f'moved by training {moved:.3g}')
    assert loop <= 3 * floor + 1e-6, 'the loop differs from rl_games alone by more than rl_games alone differs from itself'
    assert moved > 3 * loop, 'training moved the weights too little for the comparison to show anything'


@needs_warp
def test_a_transfer_gives_the_recipient_the_donors_state_and_no_shared_memory():
    population = Population(small(max_epochs=2, minibatch_size=384), fresh('transfer'), learners=3, cross=8, own=8,
                            seed=5, device=DEVICE, out=lambda line: None)
    population.train()
    donor, recipient, other = population.agents[0], population.agents[2], population.agents[1]
    before_other = {k: v.clone() for k, v in tensors(other).items()}
    assert any(not torch.equal(a, b) for a, b in zip(tensors(donor).values(), tensors(recipient).values()))
    population.set_params(0, dict(population.params_of[0], gamma=0.99, kl_threshold=0.012, vel_ball_w=0.9))
    donor.last_lr = 1.25e-4
    for group in donor.optimizer.param_groups:
        group['lr'] = 1.25e-4
    population.transfer(2, 0)
    mine, theirs = tensors(recipient), tensors(donor)
    assert mine.keys() == theirs.keys() and any(k.startswith('optimizer.') for k in mine), sorted(mine)[:5]
    for key in mine:
        same(mine[key], theirs[key], key)
        assert mine[key].data_ptr() != theirs[key].data_ptr(), f'{key}: the two learners share this memory'
    for key, value in tensors(other).items():
        same(value, before_other[key], f'the member left alone: {key}')
    assert recipient.last_lr == 1.25e-4 and recipient.optimizer.param_groups[0]['lr'] == 1.25e-4
    assert population.params_of[2] == population.params_of[0] and population.params_of[2] is not population.params_of[0]
    assert recipient.gamma == 0.99 and recipient.kl_threshold == 0.012 and recipient.scheduler.kl_threshold == 0.012
    assert abs(float(population.env.weights[2, 2]) - 0.9) < 1e-6 and abs(float(population.env.weights[1, 2]) - 0.5) < 1e-6
    assert recipient.epoch_num == 2 and recipient.frame == donor.frame


@needs_warp
def test_a_pbt_iteration_replaces_the_worst_member_from_a_top_one():
    rule = dict(interval=1, window=1, replace_fraction_worst=0.25, replace_threshold_absolute=0.2,
                change_range=(1.1, 1.5), mutation_rate=1.0, initial_mutation=False)
    run_dir = fresh('pbt')
    population = Population(small(minibatch_size=256), run_dir, learners=4, cross=4, own=4, seed=5, device=DEVICE,
                            pbt=rule, out=lambda line: None)
    start = [{k: v.clone() for k, v in agent.model.state_dict().items()} for agent in population.agents]
    assert not torch.equal(start[1]['a2c_network.mu.weight'], start[2]['a2c_network.mu.weight'])
    base = dict(population.params_of[0])
    record = population.pbt_iteration([0.1, -0.9, 0.5, 0.3])           # member 1 is last, 2 and 3 lead
    decisions = {d['member']: d for d in record['decisions']}
    assert [decisions[i]['source'] for i in (0, 2, 3)] == [None, None, None], record['decisions']
    source = decisions[1]['source']
    assert source in (2, 3), decisions[1]
    for i, agent in enumerate(population.agents):
        expect = start[source] if i == 1 else start[i]
        for key, value in agent.model.state_dict().items():
            same(value, expect[key], f'member {i}: {key}')
    new = population.params_of[1]
    assert new == decisions[1]['params'] and population.params_of[0] == base
    for key, (_, (low, high)) in EVOLVED.items():
        assert low <= new[key] <= high and new[key] != base[key], (key, new[key], base[key])
    agent = population.agents[1]
    assert agent.gamma == new['gamma'] and agent.kl_threshold == new['kl_threshold'] == agent.scheduler.kl_threshold
    close(population.env.weights[1, 2:].cpu(), torch.tensor([new['vel_ball_w'], new['vel_player_w'], new['time_w']]),
          'the shaping weights of the replaced member', atol=1e-6)
    close(population.env.weights[0, 2:].cpu(), torch.tensor([0.5, 0.25, 0.05]), 'the weights of a member left alone', atol=1e-6)

    kept = {k: v.clone() for k, v in population.agents[1].model.state_dict().items()}
    record = population.pbt_iteration([0.1, 0.0, 0.15, 0.12])           # last again, but by less than the threshold
    decision = {d['member']: d for d in record['decisions']}[1]
    assert decision['source'] == 1, decision
    for key, value in population.agents[1].model.state_dict().items():
        same(value, kept[key], f'a member that only mutates keeps its weights: {key}')
    assert population.params_of[1] != new
    lines = [json.loads(line) for line in open(os.path.join(run_dir, 'pbt.jsonl'))]
    assert len(lines) == 2 and lines[0]['fitness'] == [0.1, -0.9, 0.5, 0.3] and lines[1]['iteration'] == 2, lines


@needs_warp
def test_the_first_mutation_gives_the_members_different_discounts_and_kl_thresholds():
    rule = dict(interval=4, window=1, initial_mutation=True, mutation_rate=1.0)
    population = Population(small(minibatch_size=256), fresh('initial'), learners=4, cross=4, own=4, seed=5,
                            device=DEVICE, pbt=rule, out=lambda line: None)
    gammas = {p['gamma'] for p in population.params_of}
    assert len(gammas) == 4 and all(0.98 <= g <= 0.999 for g in gammas), gammas
    assert all(agent.gamma == p['gamma'] and agent.scheduler.kl_threshold == p['kl_threshold']
               for agent, p in zip(population.agents, population.params_of))
    assert all((p['vel_ball_w'], p['vel_player_w'], p['time_w']) == (0.5, 0.25, 0.05) for p in population.params_of)


@needs_warp
def test_fitness_is_the_goal_difference_per_game_against_the_other_learners():
    population = Population(small(minibatch_size=192), fresh('fitness'), learners=3, cross=4, own=2, frozen=1, versus=4,
                            seed=5, device=DEVICE, out=lambda line: None)
    env = population.env
    first = {(home, away): start for home, away, start, count in env.blocks}
    env.tally.zero_()
    env.tally[first[(0, 1)], 0] = 3              # team 0, at home to team 1, scores 3
    env.tally[first[(1, 0)], 0] = 1              # team 1, at home to team 0, scores 1
    env.tally[first[(1, 0)] + 1, 1] = 2          # and team 0 scores 2 there
    env.tally[first[(0, 0)], :] = 5              # a learner against itself: not counted
    env.tally[first[(0, 3)], 0] = 7              # against the frozen team: not counted
    got = population.fitness(steps=env.max_steps)   # one game long: 2 * (3 - 1) * 4 = 16 games per learner
    assert got == [(5 - 1) / 16, (1 - 5) / 16, 0.0], got
    assert population.fitness(steps=2 * env.max_steps) == [4 / 32, -4 / 32, 0.0]


@needs_warp
def test_a_frozen_team_plays_the_newest_checkpoint_of_the_population():
    run_dir = fresh('frozen')
    population = Population(small(minibatch_size=256), run_dir, learners=1, cross=0, own=8, frozen=2, versus=8,
                            seed=5, device=DEVICE, out=lambda line: None)
    env = population.env
    env.reset()
    (lo, hi), (lo2, hi2) = env.team_rows[1], env.team_rows[2]
    env.actions.zero_()
    population.frozen_actions()                  # no checkpoint yet: weak random play, as the league does
    weak = env.actions[lo:hi2]
    assert 0.05 < float(weak.abs().max()) <= 0.3 and float(env.actions[:lo].abs().max()) == 0.0
    for index in range(2):
        target = os.path.join(run_dir, 'member0', 'nn', f'last_test_ep_{index + 1}_rew_0.pth')
        write_snapshot(target, seed=index)
        os.utime(target, (time.time() - 100 + index, time.time() - 100 + index))
    newest = target
    population.refresh_frozen()
    assert population.frozen[0].path == newest and population.frozen[1].path.startswith(os.path.join(run_dir, 'member0'))
    population.frozen_actions()
    same(env.actions[lo:hi], TorchFrozenPolicy(newest, env.device).act(env.obs[lo:hi]), 'the newest snapshot plays the first frozen team')
    same(env.actions[lo2:hi2], TorchFrozenPolicy(population.frozen[1].path, env.device).act(env.obs[lo2:hi2]),
         'a snapshot of the pool plays the second')
    assert float(env.actions[:lo].abs().max()) == 0.0, 'the frozen teams wrote into the rows of the learner'


@needs_warp
def test_a_small_population_trains_to_the_end_with_pbt_and_frozen_teams():
    rule = dict(interval=2, window=1, replace_fraction_worst=0.34, replace_threshold_absolute=0.0, mutation_rate=1.0,
                initial_mutation=True)
    run_dir = fresh('whole')
    lines = []
    # games of 40 steps: rl_games saves from the first finished game on, so the first snapshot is that of epoch 6
    population = Population(small(max_epochs=8, minibatch_size=448, save_frequency=2), run_dir, learners=3, cross=8, own=8,
                            frozen=1, versus=8, seed=5, device=DEVICE, pbt=rule, frozen_refresh=1, log_every=2, out=lines.append)
    assert population.rows == [112, 112, 112, 48], population.rows
    population.train()
    assert population.epoch == 8 and population.rounds == 8 * 8, (population.epoch, population.rounds)
    for index, agent in enumerate(population.agents):
        assert agent.frame == 8 * 8 * 112 and agent.epoch_num == 8, (agent.frame, agent.epoch_num)
        saved = glob.glob(os.path.join(run_dir, f'member{index}', 'nn', 'last_*_ep_8_*.pth'))
        assert len(saved) >= 1, saved            # the save of every second epoch, and rl_games' own at the end
        for value in agent.model.state_dict().values():
            assert bool(torch.isfinite(value.float()).all())
    records = [json.loads(line) for line in open(os.path.join(run_dir, 'pbt.jsonl'))]
    assert [r['epoch'] for r in records] == [2, 4, 6, 8], records
    assert all(len(r['fitness']) == 3 and len(r['goals']) == 4 for r in records)
    assert abs(sum(records[0]['fitness'])) < 1e-9, 'the goal differences between the learners must add up to zero'
    assert population.frozen[0] is not None and population.frozen[0].path.endswith('.pth')
    assert any('epoch 8' in line for line in lines), lines
    assert os.path.exists(os.path.join(run_dir, 'population.log'))
