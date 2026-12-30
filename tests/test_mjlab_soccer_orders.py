"""Orders: a policy that names where to run and where to kick, over a frozen body (rl_games.envs.mjlab_soccer.orders)."""
import math

import pytest
import torch

pytest.importorskip('mjlab')
from rl_games.envs.mjlab_soccer import orders as od

HALF = torch.tensor([10.0, 7.0])
P = od.PROPRIO


def turn(angle, v):
    c, s = angle.cos(), angle.sin()
    return torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], dim=-1)


def seen(place, heading, ball, speed):
    """The 14 game numbers of a player at `place` that attacks the goal at +x, as `game.observe` gives them."""
    goal = torch.tensor([[HALF[0].item(), 0.0]]).expand(len(place), 2)
    height = torch.full((len(place), 1), 0.11)
    return torch.cat([turn(-heading, ball - place), height, turn(-heading, speed), torch.zeros_like(height), turn(-heading, -goal - place),
                      turn(-heading, goal - place), place / HALF, heading.cos()[:, None], heading.sin()[:, None]], dim=-1)


@pytest.fixture
def scene():
    g = torch.Generator().manual_seed(4)
    n = 50
    place, ball = [(torch.rand(n, 2, generator=g) * 2 - 1) * HALF for _ in range(2)]
    return place, (torch.rand(n, generator=g) * 2 - 1) * math.pi, ball, torch.randn(n, 2, generator=g)


def test_no_order_changes_nothing(scene):
    obs = torch.cat([torch.randn(50, P), seen(*scene)], dim=-1)
    assert torch.allclose(od.shown(obs, torch.zeros(50, 3), HALF, reach=2.0), obs, atol=1e-5)


def test_the_run_order_moves_the_ball_the_body_sees_by_a_share_of_its_distance(scene):
    """Far from the ball an order (and the noise on it) moves by metres, at the ball by centimetres."""
    place, heading, ball, speed = scene
    order = torch.tensor([[0.5, -0.25, 0.0]]).expand(50, 3)
    out = od.shown(torch.cat([torch.zeros(50, P), seen(*scene)], dim=-1), order, HALF, reach=2.0)
    away = (ball - place).norm(dim=-1, keepdim=True)
    assert torch.allclose(out[:, P:], seen(place, heading, ball + torch.tensor([1.0, -0.5]) * away, speed), atol=1e-4)


def test_the_kick_order_turns_the_pitch_about_the_ball(scene):
    """The body sees what it would see on the real pitch after player and ball's surroundings were turned the other way:
    its own view of the ball is untouched, and the goal lies `kick * 180` degrees round from the real one."""
    place, heading, ball, speed = scene
    angle = torch.full((50,), 0.25 * math.pi)
    out = od.shown(torch.cat([torch.zeros(50, P), seen(*scene)], dim=-1), torch.tensor([[0.0, 0.0, 0.25]]).expand(50, 3), HALF, reach=2.0)
    expected = seen(ball + turn(-angle, place - ball), heading - angle, ball, turn(-angle, speed))
    assert torch.allclose(out[:, P:], expected, atol=1e-5)
    real = torch.tensor([[10.0, 0.0]]) - ball
    line = turn(heading, out[:, P + 8:P + 10] - out[:, P:P + 2])                       # ball to the goal it is shown, on the real pitch
    assert torch.allclose(line, turn(angle, real), atol=1e-4)


def test_the_mirrored_order_in_the_mirrored_scene_shows_the_mirror(scene):
    maps = od.mirror(3, ball_info=True)
    assert len(maps['obs_perm']) == len(maps['obs_sign']) == 14 + 35 + 16 + 4 and maps['act_perm'] == [0, 1, 2]
    sign = torch.tensor(maps['obs_sign'][:14])
    obs, order = torch.cat([torch.zeros(50, P), seen(*scene)], dim=-1), torch.tensor([[0.3, 0.6, -0.2]]).expand(50, 3)
    flipped = torch.cat([obs[:, :P], obs[:, P:] * sign], dim=-1)
    out = od.shown(flipped, order * torch.tensor(maps['act_sign']), HALF, reach=2.0)
    assert torch.allclose(out[:, P:], od.shown(obs, order, HALF, reach=2.0)[:, P:] * sign, atol=1e-5)


class FakeEnv:
    """Two scenes of two players; counts its steps; scene 1 starts anew on step 3."""
    num_envs, players, team_size, num_actors, device, report, step_dt, controlled, league = 2, 2, 1, 4, 'cpu', 40, 0.02, 2, None
    scores_at = None                # None: a goal in both scenes every step; else scene 0 scores at that step alone

    def __init__(self):
        self.count, self.actions = 0, []
        self.game = type('Game', (), {'pitch': (20.0, 14.0)})()

    def _obs(self):
        obs = torch.full((4, P + 21), float(self.count))
        return {'obs': obs, 'states': torch.cat([obs, torch.full((4, 4), -1.0)], dim=-1)}

    def reset(self):
        return self._obs()

    def step(self, actions):
        self.count += 1
        self.actions.append(actions.clone())
        dones = torch.tensor([False, False, True, True]) if self.count == 3 else torch.zeros(4, dtype=torch.bool)
        goals = torch.tensor([[1, 0], [0, 1]]) if self.scores_at is None else torch.tensor([[int(self.count == self.scores_at), 0], [0, 0]])
        return self._obs(), torch.ones(4), dones, {'time_outs': dones.to(torch.uint8), 'goals': goals, 'disc_obs': None}

    def get_env_info(self):
        return {'agents': 1, 'value_size': 1, 'autoreset_mode': 'same_step', 'disc_obs_space': None}


class FakeBody:
    width = P + 14

    def __init__(self):
        self.saw = []

    def act(self, obs):
        self.saw.append(obs.clone())
        return obs[:, :2]


def test_an_order_stands_for_its_steps_and_the_match_that_ended_is_paid_alone():
    fake, body = FakeEnv(), FakeBody()
    env = od.OrdersEnv(fake, body, steps=5, reach=2.0)
    obs = env.reset()
    assert obs['obs'].shape == (4, 21 + 4) and set(obs) == {'obs'}, 'the game and its own speed and height, not the joints'
    assert env.step_dt == pytest.approx(0.1) and env.report == 8
    obs, reward, dones, infos = env.step(torch.zeros(4, 3))
    assert fake.count == 5 and len(body.saw) == 5
    assert [saw[0, 0].item() for saw in body.saw] == [0.0, 1.0, 2.0, 3.0, 4.0], 'the body reads its sensors anew every step'
    assert reward.tolist() == [5.0, 5.0, 3.0, 3.0], 'a match that ended is paid up to its end, not for the next one'
    assert dones.tolist() == [False, False, True, True] and infos['time_outs'].tolist() == [0, 0, 1, 1]
    assert infos['goals'].tolist() == [[5, 0], [0, 3]] and 'disc_obs' not in infos
    assert obs['obs'][0, 0].item() == 5.0
    assert env.get_env_info()['action_space'].shape == (3,) and env.get_env_info()['observation_space'].shape == (25,)


def test_an_order_does_not_outlive_its_match():
    fake, body = FakeEnv(), FakeBody()
    fake._obs = lambda: {k: v for k, v in zip(('obs', 'states'), 2 * [torch.cat([torch.zeros(4, P), seen(*[x[:4] for x in PLAIN]), torch.zeros(4, 11)], dim=-1)])}
    env = od.OrdersEnv(fake, body, steps=5, reach=2.0)
    env.reset()
    env.step(torch.tensor([[0.5, 0.0, 0.0]]).expand(4, 3))
    moved = [(saw[:, P:P + 2] - body_sees()).norm(dim=-1) > 1.0 for saw in body.saw]
    assert all(m[:2].all() for m in moved) and moved[2][2:].all() and not moved[3][2:].any() and not moved[4][2:].any()


PLAIN = (torch.tensor([[1.0, 2.0]]).expand(4, 2), torch.zeros(4), torch.tensor([[3.0, 1.0]]).expand(4, 2), torch.zeros(4, 2))


def test_a_lasting_order_carries_on_and_the_policy_sees_it():
    """`lasting: T`: the order that stands is the last one faded by exp(-dt / T) plus the action times sqrt(1 - fade^2),
    so noise on the action is noise of the same size on the order that lasts about T seconds, and a player really goes
    somewhere else. The policy is shown the order that stands: what it does next depends on it."""
    fake, body = FakeEnv(), FakeBody()
    env = od.OrdersEnv(fake, body, steps=2, reach=2.0, lasting=0.1)
    fade = math.exp(-0.04 / 0.1)
    first = env.reset()['obs']
    assert first.shape == (4, 21 + 4 + 3) == (4, env.observation_space.shape[0]) and (first[:, -3:] == 0).all()
    act = torch.tensor([[0.5, -0.5, 0.2]]).expand(4, 3)
    obs = env.step(act)[0]['obs']
    order = math.sqrt(1 - fade ** 2) * act
    assert torch.allclose(obs[:, -3:], order, atol=1e-6)
    obs, _, ended, _ = env.step(torch.zeros(4, 3))                  # scene 1 starts anew on step 3: its order is gone
    obs = obs['obs']
    assert ended.tolist() == [False, False, True, True]
    assert torch.allclose(obs[:2, -3:], fade * order[:2], atol=1e-6) and (obs[2:, -3:] == 0).all()
    g = torch.Generator().manual_seed(1)
    fake.count, trace = 10, []
    for _ in range(4000):
        trace.append(env.step(0.2 * torch.randn(4, 3, generator=g))[0]['obs'][:, -3:])
    trace = torch.stack(trace)
    assert abs(trace.std().item() - 0.2) < 0.01, 'as large as the noise on the action'
    assert abs((trace[1:] * trace[:-1]).mean().item() / 0.04 - fade) < 0.05
    for _ in range(20):
        obs = env.step(torch.ones(4, 3))[0]['obs']
    assert (obs[:, -3:] == 1.0).all(), 'an order stays in its range'


def test_an_order_counts_only_beyond_a_distance_from_the_ball():
    """`beyond: 2`: a player within 2 m of the ball plays as the body was trained to; the others follow their orders."""
    fake, body = FakeEnv(), FakeBody()
    ball = torch.tensor([[1.0, 1.0], [1.9, 0.0], [2.1, 0.0], [5.0, -3.0]])
    game = seen(torch.zeros(4, 2), torch.zeros(4), ball, torch.zeros(4, 2))
    fake._obs = lambda: {k: torch.cat([torch.zeros(4, P), game, torch.zeros(4, 11)], dim=-1) for k in ('obs', 'states')}
    env = od.OrdersEnv(fake, body, steps=1, reach=2.0, beyond=2.0)
    env.reset()
    env.step(torch.tensor([[0.5, 0.0, 0.3]]).expand(4, 3))
    changed = (body.saw[0][:, P:] - game).abs().amax(dim=1) > 0.1
    assert changed.tolist() == [False, False, True, True]


def test_a_kick_order_may_count_at_the_ball_too():
    """`kick_anywhere` (24 Dec, for passes): within `beyond` the run order is dropped and the kick order is not."""
    fake, body = FakeEnv(), FakeBody()
    ball = torch.tensor([[1.0, 1.0], [1.9, 0.0], [2.1, 0.0], [5.0, -3.0]])
    game = seen(torch.zeros(4, 2), torch.zeros(4), ball, torch.zeros(4, 2))
    fake._obs = lambda: {k: torch.cat([torch.zeros(4, P), game, torch.zeros(4, 11)], dim=-1) for k in ('obs', 'states')}
    env = od.OrdersEnv(fake, body, steps=1, reach=2.0, beyond=2.0, kick_anywhere=True)
    env.reset()
    order = torch.tensor([[0.5, 0.0, 0.3]]).expand(4, 3)
    env.step(order)
    full = torch.cat([torch.zeros(4, P), game], dim=-1)
    near, far = od.shown(full, order * torch.tensor([0.0, 0.0, 1.0]), HALF, 2.0), od.shown(full, order, HALF, 2.0)
    assert torch.allclose(body.saw[0][:2], near[:2]) and torch.allclose(body.saw[0][2:], far[2:])


def test_a_two_footed_body_takes_its_side_from_the_ordered_kick():
    """`two_footed`: the body plays as its mirror image when the goal it is SHOWN, which the kick order turns, lies to the right
    of its way to the ball; what the policy sees and orders is not mirrored."""
    from rl_games.envs.mjlab_soccer import symmetry
    maps = symmetry.maps(0)
    perm, sign = torch.tensor(maps['obs_perm']), torch.tensor(maps['obs_sign'])
    act_perm, act_sign = torch.tensor(maps['act_perm']), torch.tensor(maps['act_sign'])
    fake, body = FakeEnv(), FakeBody()
    moves = 0.1 * torch.randn(4, 29, generator=torch.Generator().manual_seed(1))
    body.act = lambda obs: body.saw.append(obs.clone()) or moves
    sensors = torch.randn(4, P, generator=torch.Generator().manual_seed(2))
    game = seen(torch.zeros(4, 2), torch.zeros(4), torch.tensor([[4.0, 0.0]]).expand(4, 2), torch.zeros(4, 2))        # the goal straight ahead
    fake._obs = lambda: {k: torch.cat([sensors, game, torch.zeros(4, 11)], dim=-1) for k in ('obs', 'states')}
    env = od.OrdersEnv(fake, body, steps=1, reach=2.0, two_footed=True)
    before = env.reset()['obs']
    order = torch.tensor([[0.0, 0.0, 0.25], [0.0, 0.0, -0.25], [0.0, 0.0, 0.25], [0.0, 0.0, -0.25]])                  # left, right, left, right
    after = env.step(order)[0]['obs']
    plain = od.shown(torch.cat([sensors, game], dim=-1), order, HALF, 2.0)
    assert torch.allclose(body.saw[0][[0, 2]], plain[[0, 2]], atol=1e-5) and torch.allclose(body.saw[0][[1, 3]], (plain[:, perm] * sign)[[1, 3]], atol=1e-5)
    assert torch.allclose(fake.actions[0][[0, 2]], moves[[0, 2]]) and torch.allclose(fake.actions[0][[1, 3]], (moves[:, act_perm] * act_sign)[[1, 3]])
    assert torch.equal(before, after)


def test_the_goalkeeper_has_a_body_of_its_own():
    """`keeper`: the first player of each team is played by that checkpoint, under the same orders as everybody."""
    fake, field, keeper = FakeEnv(), FakeBody(), FakeBody()
    keeper.act = lambda obs: keeper.saw.append(obs.clone()) or torch.full((len(obs), 2), 0.7)
    fake.num_envs, fake.players, fake.team_size = 1, 4, 2
    fake._obs = lambda: {k: torch.cat([torch.arange(4.0)[:, None].expand(4, P), torch.zeros(4, 14 + 21)], dim=-1) for k in ('obs', 'states')}
    env = od.OrdersEnv(fake, field, steps=1, reach=2.0, keeper=keeper)
    env.reset()
    env.inner.step = lambda actions: fake.actions.append(actions) or (fake._obs(), torch.zeros(4), torch.zeros(4, dtype=torch.bool),
                                                                    {'time_outs': torch.zeros(4), 'goals': torch.zeros(1, 2)})
    env.step(torch.zeros(4, 3))
    assert keeper.saw[0][:, 0].tolist() == [0.0, 2.0] and field.saw[0][:, 0].tolist() == [1.0, 3.0]
    assert fake.actions[-1][:, 0].tolist() == pytest.approx([0.7, 1.0, 0.7, 3.0])
    assert env.keepers == (0, 2) and od.OrdersEnv(FakeEnv(), FakeBody()).keepers == ()


def test_a_goal_that_places_everybody_anew_ends_the_order():
    fake = FakeEnv()
    fake.game.after_goal, fake.scores_at = True, 1
    env = od.OrdersEnv(fake, FakeBody(), steps=2, reach=2.0, lasting=0.1)
    env.reset()
    obs = env.step(torch.full((4, 3), 0.5))[0]['obs']
    assert (obs[:2, -3:] == 0).all() and (obs[2:, -3:] > 0).all()


def test_the_mirror_with_the_passes():
    maps, plain = od.three_v_three_pass_info(), od.three_v_three_ball_info()
    assert len(maps['obs_perm']) == len(plain['obs_perm']) + 2 and sorted(maps['obs_perm']) == list(range(71))
    assert maps['obs_sign'][-6:] == [1.0, 1.0, 1.0, -1.0, 1.0, 1.0], 'the passes, then its own velocity and height'


def test_the_mirror_of_a_lasting_order():
    maps, plain = od.three_v_three_lasting(), od.three_v_three_ball_info()
    assert maps['obs_perm'] == plain['obs_perm'] + [69, 70, 71] and maps['obs_sign'] == plain['obs_sign'] + [1.0, -1.0, -1.0]
    assert maps['act_sign'] == plain['act_sign'] and maps['act_perm'] == plain['act_perm']


def body_sees():
    return seen(*PLAIN)[:, :2]


def test_settings_are_checked():
    with pytest.raises(ValueError, match='orders'):
        od.OrdersEnv(FakeEnv(), FakeBody(), steps=0)
    with pytest.raises(ValueError, match='unknown orders settings'):
        od.make('x', 4, orders={'body': 'b.pth', 'speed': 2})
    with pytest.raises(ValueError, match='body'):
        od.make('x', 4, orders={'steps': 2})


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the simulator runs on the GPU')
def test_six_learners_train_two_epochs_of_orders_over_a_frozen_body(tmp_path):
    import os
    import yaml
    from rl_games.envs import mjlab_soccer_tools as tools
    from tests.test_mjlab_soccer_league import skills_checkpoint
    skills_checkpoint(tmp_path / 'body.pth', P + 14, P, 64, seed=3)
    model = torch.load(tmp_path / 'body.pth', weights_only=False)['model']
    width = model['a2c_network.mu.weight'].shape[1]
    model.update({'a2c_network.mu.weight': torch.zeros(29, width), 'a2c_network.mu.bias': torch.zeros(29)})
    torch.save({'model': model}, tmp_path / 'body.pth')
    paths = []
    for k in 'abcdef':
        params = {'seed': 5, 'algo': {'name': 'a2c_continuous'}, 'model': {'name': 'continuous_a2c_logstd'},
                  'network': {'name': 'actor_critic', 'separate': True, 'mlp': {'units': [32], 'activation': 'elu', 'initializer': {'name': 'default'}},
                              'space': {'continuous': {'mu_activation': 'None', 'sigma_activation': 'None', 'mu_init': {'name': 'default'},
                                                       'sigma_init': {'name': 'const_initializer', 'val': -1.6}, 'fixed_sigma': True}}},
                  'config': {'name': k, 'full_experiment_name': k, 'train_dir': str(tmp_path), 'env_name': 'mjlab_soccer', 'num_actors': 8,
                             'env_config': {'team_size': 3, 'pitch': [20.0, 14.0], 'ball_info': True, 'episode_seconds': 1.0, 'report': 8, 'opponent': 'self',
                                            'orders': {'body': str(tmp_path / 'body.pth'), 'steps': 4}},
                             'device': 'cuda:0', 'device_name': 'cuda:0', 'reward_shaper': {'scale_value': 1.0}, 'normalize_input': True, 'normalize_value': True,
                             'normalize_advantage': True, 'ppo': True, 'horizon_length': 8, 'minibatch_size': 64, 'mini_epochs': 2, 'e_clip': 0.2,
                             'clip_value': False, 'critic_coef': 1.0, 'entropy_coef': 0.0, 'learning_rate': 1e-4, 'lr_schedule': 'None', 'gamma': 0.99,
                             'tau': 0.95, 'grad_norm': 1.0, 'truncate_grads': True, 'max_epochs': 2, 'max_frames': 10 ** 9, 'games_to_track': 8,
                             'symmetry_loss': {'coef': 0.5, 'maps': 'rl_games.envs.mjlab_soccer.orders:three_v_three_ball_info'},
                             'save_best_after': 100, 'save_frequency': 1, 'score_to_win': 10 ** 6}}
        paths.append(str(tmp_path / f'{k}.yaml'))
        with open(paths[-1], 'w') as handle:
            yaml.safe_dump({'params': params}, handle)
    result = tools.population(paths)
    assert result['simulator_steps'] == 16, 'the learners count orders, not env steps'
    assert all(any(f.endswith('.pth') for _, _, files in os.walk(tmp_path / k) for f in files) for k in 'abcdef')


def test_the_tools_reach_the_simulator_through_the_orders():
    """`tools._start` sets the matches' clocks on `env.env`, the simulator of `MjlabSoccerVecEnv`."""
    fake = FakeEnv()
    fake.env = object()
    assert od.OrdersEnv(fake, FakeBody()).env is fake.env


def test_a_watcher_sees_every_env_step_of_an_order():
    """A film has the simulator's pictures, not one an order."""
    fake, told = FakeEnv(), []
    env = od.OrdersEnv(fake, FakeBody(), steps=5, reach=2.0)
    env.reset()
    env.step(torch.zeros(4, 3))
    env.on_step = lambda infos: told.append((fake.count, infos['goals'].tolist()))
    env.step(torch.zeros(4, 3))
    assert told == [(count, [[1, 0], [0, 1]]) for count in (6, 7, 8, 9, 10)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the simulator runs on the GPU')
def test_a_match_under_orders_is_filmed_at_the_simulator_s_rate(tmp_path):
    import numpy as np
    from rl_games.envs import mjlab_soccer_tools as tools
    from tests.test_mjlab_soccer_league import skills_checkpoint
    skills_checkpoint(tmp_path / 'body.pth', P + 14, P, 64, seed=3)
    params = {'config': {'env_config': {'team_size': 3, 'pitch': [20.0, 14.0], 'ball_info': True, 'opponent': 'self', 'report': 0,
                                        'orders': {'body': str(tmp_path / 'body.pth'), 'steps': 10}}}}
    env = tools.make_env(params, 6, seed=2, broadcast=True, episode_seconds=5.0)
    given = []

    def policy(obs, deterministic):
        given.append(obs.shape)
        return torch.zeros(6, 3, device=obs.device)

    tools.film_match(env, policy, None, seconds=1.0, keep=str(tmp_path / 'kept'))
    match = np.load(tmp_path / 'kept.npz')
    assert len(given) == 5 and match['qpos'].shape[0] == 50 and int(match['fps']) == 50
    assert match['clock'].tolist() == pytest.approx([0.02 * (k + 1) for k in range(50)]) and env.on_step is None
