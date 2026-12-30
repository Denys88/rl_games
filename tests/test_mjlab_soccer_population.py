"""Several learners on one G1 soccer simulator, dealt onto the players of every scene
(rl_games.envs.mjlab_soccer.population). Pure torch: the simulator is a stand-in."""
import threading
import time

import pytest
import torch

from rl_games.envs.mjlab_soccer import population as pp

ACTIONS = 2


class FakeEnv:
    """Stands in for MjlabSoccerVecEnv with `opponent: self`: every observation and window names its scene, its
    player and the step, a player's reward is 10 * scene + player."""

    def __init__(self, scenes=8, players=4, restarts=None, goals=None):
        self.num_envs, self.players, self.team_size = scenes, players, players // 2
        self.num_actors, self.joints, self.report = scenes * players, ACTIONS, 0
        self.restarts, self.goals = dict(restarts or {}), dict(goals or {})
        self.steps, self.got, self.state = 0, [], None

    def _tags(self):
        scene = torch.arange(self.num_envs).repeat_interleave(self.players)
        player = torch.arange(self.players).repeat(self.num_envs)
        return torch.stack([scene, player, torch.full_like(scene, self.steps)], dim=1).float()

    def reset(self):
        return {'obs': self._tags(), 'states': self._tags() + 0.5}

    def step(self, actions):
        self.got.append(actions.clone())
        self.steps += 1
        tags = self._tags()
        restarted = torch.zeros(self.num_envs, dtype=torch.bool)
        restarted[list(self.restarts.get(self.steps, []))] = True
        dones = restarted.repeat_interleave(self.players)
        goals = torch.zeros(self.num_envs, 2)
        for scene, team in self.goals.get(self.steps, []):
            goals[scene, team] += 1
        windows = tags.clone()
        windows[:, 2] -= 1                                  # the window is of the step that was acted on
        infos = {'time_outs': dones.to(torch.uint8), 'disc_obs': windows, 'goals': goals}
        return {'obs': tags, 'states': tags + 0.5}, tags[:, 0] * 10 + tags[:, 1], dones, infos

    def get_env_info(self):
        return {'observation_space': 'obs', 'action_space': 'act', 'agents': 1, 'value_size': 1}

    def fetch_disc_obs_demo(self, n):
        return torch.full((n, 3), 7.0)

    def get_env_state(self):
        return {'steps': self.steps}

    def set_env_state(self, state):
        self.state = state


def acts(population, value=None):
    """Every learner's actions for one step: learner k sends k everywhere (or `value`)."""
    n = population.env.num_envs
    return [torch.full((n, ACTIONS), float(k if value is None else value)) for k in range(population.learners)]


def test_every_scene_has_each_learner_on_one_of_its_players():
    population = pp.Population(FakeEnv(scenes=16), 4, seed=3)
    seen = torch.stack([population.view(k).reset()['obs'] for k in range(4)], dim=1)           # (scenes, learners, 3)
    assert seen.shape == (16, 4, 3)
    assert (seen[:, :, 0] == torch.arange(16)[:, None]).all()            # a learner's row s is a player of scene s
    assert (seen[:, :, 1].sort(dim=1).values == torch.arange(4.0)).all()  # and the four learners have the four players
    states = population.view(2).reset()['states']
    assert torch.equal(states, population.view(2).reset()['obs'] + 0.5)


def test_a_learner_meets_every_other_learner_as_its_ally():
    population = pp.Population(FakeEnv(scenes=64), 4, seed=1)
    team = population.slot // 2                                          # players 0, 1: home; 2, 3: away
    allies = {k for k in range(1, 4) if (team[:, k] == team[:, 0]).any()}
    assert allies == {1, 2, 3}
    assert not (population.slot == population.slot[0]).all()             # the scenes are not all dealt alike


def test_actions_reach_the_player_the_learner_sees():
    env = FakeEnv(scenes=16)
    population = pp.Population(env, 4, seed=3)
    slot = population.slot.clone()
    population.round(acts(population))
    got = env.got[0].reshape(16, 4, ACTIONS)
    for k in range(4):
        assert (got[torch.arange(16), slot[:, k]] == k).all()


def test_rewards_and_windows_are_of_the_player_that_acted():
    population = pp.Population(FakeEnv(scenes=16), 4, seed=3)
    slot = population.slot.clone()
    results = population.round(acts(population))
    for k, (obs, reward, dones, infos) in enumerate(results):
        assert torch.equal(reward, torch.arange(16.0) * 10 + slot[:, k])
        assert torch.equal(infos['disc_obs'][:, 1], slot[:, k].float())
        assert torch.equal(obs['obs'][:, 1], slot[:, k].float()) and (obs['obs'][:, 2] == 1).all()
        assert not dones.any() and dones.shape == (16,) and infos['time_outs'].shape == (16,)
        assert 'goals' not in infos                                     # a scene's count, not a player's


def test_a_restarted_scene_deals_its_players_again():
    scenes = 64
    population = pp.Population(FakeEnv(scenes=scenes, restarts={1: range(0, scenes, 2)}), 4, seed=3)
    old = population.slot.clone()
    results = population.round(acts(population))
    new = population.slot
    even, odd = torch.arange(0, scenes, 2), torch.arange(1, scenes, 2)
    assert torch.equal(new[odd], old[odd])                              # a match that goes on keeps its teams
    assert not torch.equal(new[even], old[even])                        # new matches are dealt again
    assert (new.sort(dim=1).values == torch.arange(4)).all()
    for k, (obs, reward, dones, infos) in enumerate(results):
        assert torch.equal(dones, torch.arange(scenes) % 2 == 0)
        assert torch.equal(reward, torch.arange(float(scenes)) * 10 + old[:, k])        # the ended match pays who played it
        assert torch.equal(infos['disc_obs'][:, 1], old[:, k].float())
        assert torch.equal(obs['obs'][:, 1], new[:, k].float())                         # the new match is seen from the new player


def test_goals_are_counted_for_the_learners_of_the_team_that_scored():
    population = pp.Population(FakeEnv(scenes=4, goals={1: [(0, 0), (0, 0), (2, 1)]}), 4, seed=3)
    slot = population.slot.clone()
    population.round(acts(population))
    scored, conceded = population.pop_goals()
    for k in range(4):
        home0, home2 = slot[0, k] < 2, slot[2, k] < 2
        assert scored[k] == (2 if home0 else 0) + (0 if home2 else 1)
        assert conceded[k] == (0 if home0 else 2) + (1 if home2 else 0)
    assert population.pop_goals() == ([0] * 4, [0] * 4)                 # counted since the last look
    line = population.report_line(['a', 'b', 'c', 'd'], scored, conceded)
    assert 'a ' in line and '%' in line


def test_a_step_waits_for_every_learner_and_is_one_step_of_the_simulator():
    env = FakeEnv(scenes=8)
    population = pp.Population(env, 4, seed=3, in_turn=False)           # in turn, a learner gets its part once the one before it has acted again
    server = threading.Thread(target=population.serve, daemon=True)
    server.start()
    out = [None] * 4

    def learner(k):
        out[k] = population.view(k).step(torch.full((8, ACTIONS), float(k)))

    threads = [threading.Thread(target=learner, args=(k,), daemon=True) for k in range(4)]
    for thread in threads[:3]:
        thread.start()
    threads[0].join(timeout=0.3)
    assert env.steps == 0 and threads[0].is_alive()                     # three of four have acted: nothing moves
    threads[3].start()
    for thread in threads:
        thread.join(timeout=5)
    assert env.steps == 1 and all(result is not None for result in out)
    assert out[1][1].shape == (8,)
    population.stop('the test is over')
    server.join(timeout=5)
    assert not server.is_alive()


def _work_together(population, steps=6):
    """The most learners at work between two steps at the same time, and the steps the simulator made."""
    server = threading.Thread(target=population.serve, daemon=True)
    server.start()
    count, state = threading.Lock(), {'inside': 0, 'most': 0}

    def learner(k):
        view = population.view(k)
        try:
            for _ in range(steps):
                view.step(torch.full((population.env.num_envs, ACTIONS), float(k)))
                with count:
                    state['inside'] += 1
                    state['most'] = max(state['most'], state['inside'])
                time.sleep(0.01)                                # the learner's work between two steps
                with count:
                    state['inside'] -= 1
        except RuntimeError:                                    # another learner finished first
            return
        population.stop(f'learner {k} finished')                # as the launcher does: the others wait for this one

    threads = [threading.Thread(target=learner, args=(k,), daemon=True) for k in range(population.learners)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    server.join(timeout=5)
    return state['most'], population.env.steps


def test_learners_in_turn_work_between_steps_one_at_a_time():
    most, steps = _work_together(pp.Population(FakeEnv(scenes=8), 4, seed=3))
    assert most == 1 and steps == 6


def test_learners_not_in_turn_work_between_steps_side_by_side():
    most, steps = _work_together(pp.Population(FakeEnv(scenes=8), 4, seed=3, in_turn=False))
    assert most > 1 and steps == 6


def test_when_a_learner_ends_the_waiting_ones_are_told():
    population = pp.Population(FakeEnv(scenes=8), 4, seed=3)
    server = threading.Thread(target=population.serve, daemon=True)
    server.start()
    errors = []

    def learner():
        try:
            population.view(0).step(torch.zeros(8, ACTIONS))
        except RuntimeError as error:
            errors.append(str(error))

    thread = threading.Thread(target=learner, daemon=True)
    thread.start()
    thread.join(timeout=0.2)
    population.stop('learner b ended')
    thread.join(timeout=5)
    server.join(timeout=5)
    assert errors and 'learner b ended' in errors[0]
    with pytest.raises(RuntimeError, match='learner b ended'):
        population.view(1).step(torch.zeros(8, ACTIONS))


def test_a_view_is_an_env_of_its_learner_s_actors():
    env = FakeEnv(scenes=8)
    population = pp.Population(env, 4, seed=3)
    view = population.view(1)
    assert view.get_env_info() == env.get_env_info() and view.get_number_of_agents() == 1
    assert view.num_actors == 8
    assert torch.equal(view.fetch_disc_obs_demo(5), torch.full((5, 3), 7.0))
    assert view.get_env_state() == {'steps': 0}
    view.set_env_state({'steps': 12})
    assert env.state == {'steps': 12}


def test_population_wants_a_learner_for_every_player_of_a_scene():
    with pytest.raises(ValueError, match='4 players'):
        pp.Population(FakeEnv(scenes=8), 3)
    with pytest.raises(ValueError, match='learner'):
        pp.Population(FakeEnv(scenes=8), 4).view(4)


def test_the_first_learners_are_the_goalkeepers():
    """An env with goalkeepers' seats (`OrdersEnv.keepers`): the first two learners have these and nobody else does."""
    env = FakeEnv(scenes=400, players=6, restarts={1: range(200)})
    env.keepers = (0, 3)
    population = pp.Population(env, 6, seed=1)
    for _ in range(2):
        slot = population.slot                                          # (scenes, learners): the seat of each learner
        assert (slot[:, :2].sort(dim=1).values == torch.tensor([0, 3])).all()
        assert (slot[:, 2:].sort(dim=1).values == torch.tensor([1, 2, 4, 5])).all()
        assert 0.4 < (slot[:, 0] == 0).float().mean() < 0.6             # each goalkeeper in both goals
        assert all(0.15 < (slot[:, 2] == seat).float().mean() < 0.35 for seat in (1, 2, 4, 5))
        population.round(acts(population))
    env.keepers = (0, 3)
    with pytest.raises(ValueError, match='goalkeeper'):
        pp.Population(env, 3)


def test_two_learners_have_a_whole_team_each():
    population = pp.Population(FakeEnv(scenes=64, players=6), 2, seed=3)
    seen = population.view(0).reset()['obs'].reshape(64, 3, 3)          # a learner's rows: scene by scene, its three players
    assert (seen[:, :, 0] == torch.arange(64.0)[:, None]).all()
    mine = seen[:, :, 1].sort(dim=1).values
    home = (mine == torch.tensor([0.0, 1.0, 2.0])).all(dim=1)
    away = (mine == torch.tensor([3.0, 4.0, 5.0])).all(dim=1)
    assert (home | away).all() and home.any() and away.any()            # a whole team, either end
    other = population.view(1).reset()['obs'].reshape(64, 3, 3)[:, :, 1].sort(dim=1).values
    assert torch.equal(other[home], torch.tensor([3.0, 4.0, 5.0]).expand(int(home.sum()), 3))
    assert population.view(0).num_actors == 64 * 3


def test_three_learners_share_six_players_two_each():
    env = FakeEnv(scenes=32, players=6)
    population = pp.Population(env, 3, seed=3)
    seen = torch.stack([population.view(k).reset()['obs'].reshape(32, 2, 3) for k in range(3)], dim=1)   # (scenes, learners, 2, 3)
    assert (seen[..., 1].reshape(32, 6).sort(dim=1).values == torch.arange(6.0)).all()      # every player has one learner
    team = seen[..., 1] >= 3
    assert (team[:, :, 0] != team[:, :, 1]).any() and (team[:, :, 0] == team[:, :, 1]).any()  # beside itself and against itself
    results = population.round([torch.full((32 * 2, ACTIONS), float(k)) for k in range(3)])
    got = env.got[0].reshape(32, 6, ACTIONS)
    for k, (obs, reward, dones, infos) in enumerate(results):
        players = seen[:, k, :, 1].long()                                # (scenes, 2): the players learner k acted for
        assert (got[torch.arange(32)[:, None], players] == k).all()
        assert torch.equal(reward, (torch.arange(32.0)[:, None] * 10 + players).reshape(64))
        assert torch.equal(infos['disc_obs'][:, 1], players.reshape(64).float())
        assert dones.shape == (64,) and obs['obs'].shape == (64, 3)


def test_goals_of_a_team_learner_are_its_team_s():
    population = pp.Population(FakeEnv(scenes=4, players=6, goals={1: [(0, 0), (0, 0), (2, 1)]}), 2, seed=3)
    home = [bool(population.view(0).reset()['obs'].reshape(4, 3, 3)[scene, 0, 1] < 3) for scene in (0, 2)]
    population.round([torch.zeros(4 * 3, ACTIONS) for _ in range(2)])
    scored, conceded = population.pop_goals()
    assert scored[0] == (2 if home[0] else 0) + (0 if home[1] else 1)   # a goal counts once for a team, not once a player
    assert conceded[0] == (0 if home[0] else 2) + (1 if home[1] else 0)
    assert scored[1] == conceded[0] and conceded[1] == scored[0]


def test_fewer_configs_than_players_share_the_players_evenly():
    configs = [base_params(name, seed, team_size=3) for seed, name in enumerate('ab')]
    for params in configs:
        params['config']['num_actors'] = 96                              # a learner's actors: three players in 32 scenes
    env_config, scenes, names = pp.settings(configs)
    assert scenes == 32 and names == ['a', 'b'] and pp.players_of(env_config) == 6
    configs[0]['config']['num_actors'] = configs[1]['config']['num_actors'] = 64
    with pytest.raises(ValueError, match='3 players a scene'):
        pp.settings(configs)                                             # 64 actors are not a whole number of scenes


def base_params(name, seed, **env):
    return {'seed': seed, 'config': {'name': name, 'full_experiment_name': name, 'env_name': 'mjlab_soccer', 'num_actors': 64,
                                     'env_config': {'team_size': 2, 'opponent': 'self', 'report': 100, **env}}}


def test_population_settings_come_from_configs_that_agree_on_the_game():
    configs = [base_params(name, seed) for seed, name in enumerate('abcd')]
    env_config, scenes, names = pp.settings(configs)
    assert scenes == 64 and names == list('abcd') and env_config['team_size'] == 2
    with pytest.raises(ValueError, match='same env_config'):
        pp.settings(configs[:3] + [base_params('d', 3, episode_seconds=10.0)])
    with pytest.raises(ValueError, match='opponent: self'):
        pp.settings([base_params(name, 0, opponent='league') for name in 'abcd'])
    with pytest.raises(ValueError, match='num_actors'):
        other = base_params('d', 3)
        other['config']['num_actors'] = 32
        pp.settings(configs[:3] + [other])
    with pytest.raises(ValueError, match='4 players'):
        pp.settings(configs[:3])
    with pytest.raises(ValueError, match='names'):
        pp.settings(configs[:3] + [base_params('a', 3)])


def test_a_learner_is_ready_once_it_has_asked_for_its_first_observation():
    population = pp.Population(FakeEnv(scenes=8), 4, seed=3)
    assert not population.wait_ready(1, timeout=0.05)        # learners are built one after another: the next waits for this
    population.view(1).reset()
    assert population.wait_ready(1, timeout=0.05) and not population.wait_ready(2, timeout=0.05)
    population.stop('over')
    assert population.wait_ready(2, timeout=0.05)            # nobody waits for a learner of a stopped population


def test_learners_update_one_at_a_time_and_still_play_side_by_side():
    """`population.take_turns(agent, lock)`: from the moment an agent's `play_steps` returns until its `train_epoch`
    returns, no other agent given the same lock is in that stretch (six updates at once peak at 27 GB on the GPU,
    one after another at a third of it). The rollouts still run together: a learner's step waits for every other
    learner's. An update that fails gives the turn back."""
    import threading
    import time
    from rl_games.envs.mjlab_soccer import population as pp
    lock, state, together = threading.Lock(), {'inside': 0, 'most': 0}, threading.Barrier(3)

    class Agent:
        fail = False

        def play_steps(self):
            together.wait(timeout=5)                # breaks if a learner still held the turn while the others play
            return 'batch'

        def train_epoch(self):
            batch = self.play_steps()
            state['inside'] += 1
            state['most'] = max(state['most'], state['inside'])
            time.sleep(0.02)
            state['inside'] -= 1
            if self.fail:
                raise ValueError('the update failed')
            return batch

    agents, errors = [Agent() for _ in range(3)], []
    for agent in agents:
        pp.take_turns(agent, lock)

    def learn(agent):
        try:
            for _ in range(4):
                assert agent.train_epoch() == 'batch'
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=learn, args=(agent,)) for agent in agents]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    assert not errors, errors
    assert state['most'] == 1 and not lock.locked()
    together.reset()
    agents[0].fail, single = True, threading.Barrier(1)
    together = single
    with pytest.raises(ValueError):
        agents[0].train_epoch()
    assert not lock.locked()


class SamplingAgent:
    """An agent's sampling: a policy whose mean is the observation's first two numbers, std 0.5 and 0.1."""

    def get_action_values(self, obs):
        mus = obs['obs'][:, :2]
        sigmas = torch.tensor([0.5, 0.1]).expand_as(mus)
        return {'mus': mus, 'sigmas': sigmas, 'actions': mus + sigmas * torch.randn_like(mus),
                'neglogpacs': torch.zeros(len(mus)), 'values': torch.ones(len(mus), 1)}


def held_noise(steps, actors=400, play=40):
    torch.manual_seed(5)
    agent = pp.hold_noise(SamplingAgent(), steps)
    rows = []
    for _ in range(play):
        out = agent.get_action_values({'obs': torch.rand(actors, 3)})
        rows.append((out, (out['actions'] - out['mus']) / out['sigmas']))
    return [out for out, _ in rows], torch.stack([noise for _, noise in rows])


def test_held_noise_is_the_same_draw_for_that_many_steps():
    _, noise = held_noise(steps=10)
    fresh = ((noise[1:] - noise[:-1]).abs() > 1e-4).any(dim=-1)             # (steps - 1, actors)
    drawn_at = [fresh[:, actor].nonzero().squeeze(-1).tolist() for actor in range(noise.shape[1])]
    assert all(later - at == 10 for times in drawn_at for at, later in zip(times, times[1:]))
    assert all(3 <= len(times) <= 4 for times in drawn_at)
    assert len({times[0] for times in drawn_at}) == 10                      # the actors do not all draw at the same step
    assert abs(noise.mean()) < 0.05 and abs(noise.std() - 1.0) < 0.05       # the policy's own std


def test_held_noise_comes_with_the_probability_of_its_action():
    outs, _ = held_noise(steps=10, play=3)
    for out in outs:
        expected = -torch.distributions.Normal(out['mus'], out['sigmas']).log_prob(out['actions']).sum(dim=-1)
        assert torch.allclose(out['neglogpacs'], expected, atol=1e-4)
        assert out['values'].shape == (400, 1)


def test_noise_held_for_less_than_a_step_is_refused():
    with pytest.raises(ValueError, match='noise_hold'):
        pp.hold_noise(SamplingAgent(), 0)


def test_a_learner_holds_its_noise_only_when_its_config_says_so():
    class Agent(SamplingAgent):
        play_steps = train_epoch = lambda self: None

    for config, held in (({'noise_hold': 5}, True), ({}, False)):
        lock = threading.Lock()
        agent = pp.learner(Agent(), config, lock)
        agent.play_steps()
        assert lock.locked()                                                # and it takes turns with the other learners
        obs = {'obs': torch.zeros(300, 3)}
        first, second = (agent.get_action_values(obs)['actions'] for _ in range(2))
        same = (first == second).all(dim=-1).float().mean()
        assert (0.7 < same < 0.9) if held else same == 0                    # a fifth of the actors draw at any step
