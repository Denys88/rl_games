"""Several learners on one G1 soccer simulator, dealt onto the players of every scene
(rl_games.envs.mjlab_soccer.population). Pure torch: the simulator is a stand-in."""
import threading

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
    population = pp.Population(env, 4, seed=3)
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


def test_shared_env_finds_its_population_by_name():
    population = pp.Population(FakeEnv(scenes=8), 4, seed=3)
    pp.POPULATIONS['test_pop'] = population
    try:
        view = pp.shared_env('any', 8, population='test_pop', learner=2, seed=5)
        assert view.learner == 2 and view.population is population
        with pytest.raises(ValueError, match='8 scenes'):
            pp.shared_env('any', 16, population='test_pop', learner=2)
        with pytest.raises(ValueError, match='no population'):
            pp.shared_env('any', 8, population='missing', learner=0)
    finally:
        del pp.POPULATIONS['test_pop']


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
        pp.settings(configs[:2])
    with pytest.raises(ValueError, match='names'):
        pp.settings(configs[:3] + [base_params('a', 3)])


def test_a_learner_s_params_point_at_the_shared_env():
    params = pp.learner_params(base_params('b', 12), 'pop', 1)
    assert params['config']['env_name'] == 'mjlab_soccer_shared'
    assert params['config']['env_config'] == {'population': 'pop', 'learner': 1}
    assert params['config']['num_actors'] == 64 and params['seed'] == 12


def test_a_learner_is_ready_once_it_has_asked_for_its_first_observation():
    population = pp.Population(FakeEnv(scenes=8), 4, seed=3)
    assert not population.wait_ready(1, timeout=0.05)        # learners are built one after another: the next waits for this
    population.view(1).reset()
    assert population.wait_ready(1, timeout=0.05) and not population.wait_ready(2, timeout=0.05)
    population.stop('over')
    assert population.wait_ready(2, timeout=0.05)            # nobody waits for a learner of a stopped population
