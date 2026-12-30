"""G1 soccer on mjlab: the environment config and the game (spawning, observations, reward, goals)."""
import math
import os

import pytest
import torch

mjlab = pytest.importorskip('mjlab')
from importlib.metadata import version
if tuple(int(v) for v in version('mjlab').split('.')[:2]) < (1, 6):
    pytest.skip('the G1 soccer task needs mjlab 1.6 or newer', allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip('the G1 soccer game runs on the GPU', allow_module_level=True)

from rl_games.envs.dmc_soccer_motion import yaw_quat
from rl_games.envs.mjlab_soccer import env_cfg as ec
from rl_games.envs.mjlab_soccer import game as gm
from rl_games.envs.mjlab_soccer import motion as mo
from rl_games.envs.mjlab_soccer import scene as sc

if not os.path.isdir(mo.DEFAULT_DIRECTORY):
    pytest.skip(f'no LAFAN1 G1 clips in {mo.DEFAULT_DIRECTORY}', allow_module_level=True)

DEVICE = 'cuda'


@pytest.fixture(scope='module')
def motion():
    return mo.G1Motion(device=DEVICE)


@pytest.fixture(scope='module')
def solo(motion):
    return gm.build(16, 0, motion, device=DEVICE, randomize=False, noise=False, pushes=False)


@pytest.fixture(scope='module')
def four(motion):
    return gm.build(64, 2, motion, device=DEVICE, randomize=False, noise=False, pushes=False)


def stand(game, player=0, xy=(0.0, 0.0), yaw=0.0, velocity=(0.0, 0.0, 0.0)):
    """Every scene's `player` standing in the default pose at `xy`, facing `yaw`."""
    n = game.num_envs
    entity = game.players[player]
    pos = torch.tensor([xy[0], xy[1], gm.STAND_HEIGHT], device=DEVICE).expand(n, 3)
    quat = yaw_quat(torch.full((n,), float(yaw), device=DEVICE))
    vel = torch.tensor([*velocity, 0.0, 0.0, 0.0], device=DEVICE).expand(n, 6)
    game.set_player(player, None, pos, quat, entity.data.default_joint_pos, vel, torch.zeros(n, mo.JOINTS, device=DEVICE))


def ball(game, pos, velocity=(0.0, 0.0, 0.0)):
    n = game.num_envs
    game.set_ball(None, torch.tensor(pos, device=DEVICE).expand(n, 3), torch.tensor(velocity, device=DEVICE).expand(n, 3))


def test_proprio_has_no_linear_velocity_or_height():
    cfg = ec.soccer_env_cfg(4, 2)
    group, = cfg.observations.values()           # one group for all the players: see `env_cfg.proprio`
    assert tuple(group.terms) == ('base_ang_vel', 'projected_gravity', 'joint_pos', 'joint_vel', 'actions')
    assert group.history_length == 5 and group.enable_corruption
    assert all(term.params['names'] == sc.player_names(2) for term in group.terms.values())
    assert ec.PROPRIO_DIM == (3 + 3 + 29 + 29 + 29) * 5 == 465
    assert tuple(cfg.actions) == sc.player_names(2)
    assert set(cfg.terminations) == {'time_out', 'nan', 'blown_up'} and not cfg.rewards and not cfg.commands
    assert cfg.episode_length_s == 30.0 and cfg.decimation == 4 and cfg.sim.mujoco.timestep == 0.005


def test_env_shapes(solo, four):
    for (env, game), players in ((solo, 1), (four, 4)):
        obs, _ = env.reset()
        assert ec.proprio(obs, players).shape == (env.num_envs, players, ec.PROPRIO_DIM)
        assert env.action_manager.total_action_dim == players * mo.JOINTS
        assert gm.game_dim(players) == 14 + 7 * (players - 1)
        assert game.observe().shape == (env.num_envs, players, gm.game_dim(players))
        assert game.amp_frames().shape == (env.num_envs, players, mo.AMP_FRAME_DIM)
        assert game.privileged().shape == (env.num_envs, players, gm.PRIVILEGED_DIM)
        assert (env.scene.env_origins == 0).all()


def test_game_observation_frames(solo):
    env, game = solo
    env.reset()
    game.side[:] = 1.0                                           # attacks +x
    stand(game, xy=(0.0, 0.0), yaw=math.pi / 2)
    ball(game, (0.0, 2.0, sc.BALL_RADIUS), (0.0, 1.0, 0.0))
    game.refresh()
    first = game.observe()[:, 0]
    assert torch.allclose(first[:, :3], torch.tensor([2.0, 0.0, sc.BALL_RADIUS], device=DEVICE).expand(16, 3), atol=1e-3)
    assert torch.allclose(first[:, 3:6], torch.tensor([1.0, 0.0, 0.0], device=DEVICE).expand(16, 3), atol=1e-3)
    assert torch.allclose(first[:, 6:8], torch.tensor([0.0, 7.0], device=DEVICE).expand(16, 2), atol=1e-3), 'its own goal, to its left'
    assert torch.allclose(first[:, 8:10], torch.tensor([0.0, -7.0], device=DEVICE).expand(16, 2), atol=1e-3)
    assert torch.allclose(first[:, 10:14], torch.tensor([0.0, 0.0, 0.0, 1.0], device=DEVICE).expand(16, 4), atol=1e-3)
    game.side[:] = -1.0                                          # the same scene seen from the other side
    stand(game, xy=(0.0, 0.0), yaw=-math.pi / 2)
    ball(game, (0.0, -2.0, sc.BALL_RADIUS), (0.0, -1.0, 0.0))
    game.refresh()
    assert torch.allclose(game.observe()[:, 0], first, atol=1e-3)


def test_other_players_are_seen_team_mates_first(four):
    env, game = four
    env.reset()
    for player, (xy, yaw) in enumerate((((-2.0, 0.0), 0.0), ((-2.0, 3.0), 0.0), ((2.0, 0.0), math.pi), ((2.0, -3.0), math.pi))):
        stand(game, player, xy, yaw)
    ball(game, (0.0, 0.0, sc.BALL_RADIUS))
    game.refresh()
    obs = game.observe()
    home, away = obs[0, 0, 14:].reshape(3, 7), obs[0, 2, 14:].reshape(3, 7)
    assert torch.allclose(home[:, :2], torch.tensor([[0.0, 3.0], [4.0, 0.0], [4.0, -3.0]], device=DEVICE), atol=1e-3)
    assert torch.allclose(away[:, :2], torch.tensor([[0.0, 3.0], [4.0, 0.0], [4.0, -3.0]], device=DEVICE), atol=1e-3), 'mirrored'
    assert torch.allclose(home[:, 4:6], torch.tensor([[1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]], device=DEVICE), atol=1e-3)
    assert (home[:, 6] == 0).all(), 'nobody is down'


def test_near_first_shows_every_player_the_others_by_what_they_are(motion):
    """`near_first` (Denys, 27 Dec: "are you sure ... order of bots is the same?"): the field mates come first, the one nearer
    the ball before the other, then the own goalkeeper; of the opponents the goalkeeper, then the field players, the nearer
    first. Without it field 1 and field 2 found the keeper in different places. `ball_info` follows the same order."""
    env, game = gm.build(2, 3, motion, device=DEVICE, randomize=False, noise=False, pushes=False, pitch=[20.0, 14.0], ball_info=True, near_first=True)
    try:
        env.reset()
        where = [(-9.0, 0.0), (-3.0, 0.0), (-2.0, 3.0), (9.0, 0.0), (1.0, 0.0), (4.0, 2.0)]       # keeper, field 1, field 2 of each team
        for player, xy in enumerate(where):
            stand(game, player, xy, 0.0 if player < 3 else math.pi)

        def order(at):
            ball(game, (*at, sc.BALL_RADIUS))
            game.refresh()
            seen = game.observe()[0]
            place, far = seen[:, 14:14 + 35].reshape(6, 5, 7)[..., :2], seen[:, 49:49 + 15].reshape(6, 5, 3)[..., 0]
            real, found = torch.tensor(where, device=DEVICE), []
            away = (real - torch.tensor(at, device=DEVICE)).norm(dim=-1)
            for me in range(6):
                turned = place[me] if me < 3 else -place[me]                                        # the away team faces -x
                found.append((real[me] + turned)[:, None].sub(real).norm(dim=-1).argmin(dim=-1).tolist())
                assert torch.allclose(far[me], away[found[-1]] - away[me], atol=2e-3)
            return found

        assert order((-3.0, 1.0)) == [[1, 2, 3, 4, 5], [2, 0, 3, 4, 5], [1, 0, 3, 4, 5], [4, 5, 0, 1, 2], [5, 3, 0, 1, 2], [4, 3, 0, 1, 2]]
        assert order((2.0, 6.0)) == [[2, 1, 3, 5, 4], [2, 0, 3, 5, 4], [1, 0, 3, 5, 4], [5, 4, 0, 2, 1], [5, 3, 0, 2, 1], [4, 3, 0, 2, 1]]
    finally:
        env.close()


def test_the_past_shows_where_the_ball_and_the_others_were(motion):
    """`past: [2, 4]` (Denys, 27 Dec: 3 steps "for ball and all 5 players"): after everything else, for each of these numbers of
    env steps ago, the ball (place 3, velocity 3) and every other player (7 numbers, in the order of now) as they were then,
    seen from where the player is NOW. A match that starts anew and a ball put down anew have no past: they were always there."""
    env, game = gm.build(3, 2, motion, device=DEVICE, randomize=False, noise=False, pushes=False, near_first=True, past=[2, 4])
    try:
        assert gm.game_dim(4, past=2) == gm.game_dim(4) + 2 * (6 + 3 * 7)
        env.reset()
        for player, xy in enumerate([(-6.0, 0.0), (-2.0, 0.0), (6.0, 0.0), (2.0, 0.0)]):
            stand(game, player, xy, 0.0)
        for t in range(5):                                          # the ball and the player 3 move on by 1 m and .5 m a step
            stand(game, 3, (2.0, 0.5 * t), 0.1 * t, velocity=(0.0, 1.0 + t, 0.0))
            game.set_ball(None, torch.tensor([float(t), 1.0, 0.2], device=DEVICE).expand(3, 3), torch.tensor([1.0, t, 0.0], device=DEVICE).expand(3, 3))
            game.refresh()
            game.remember()
        stand(game, 1, (-2.0, -1.0), math.pi / 2)                   # the one who looks has moved and turned since
        game.refresh()
        seen = game.observe()
        assert seen.shape == (3, 4, gm.game_dim(4, past=2))
        was = seen[0, 1, gm.game_dim(4):].reshape(2, 27)
        for row, t in zip(was, (2, 0)):
            ball_, others = row[:6], row[6:].reshape(3, 7)          # facing +y: ahead is y, left is -x
            assert torch.allclose(ball_, torch.tensor([1.0 + 1.0, -(t + 2.0), 0.2, t, -1.0, 0.0], device=DEVICE), atol=2e-3), (t, ball_.tolist())
            assert torch.allclose(others[0, :2], torch.tensor([1.0, 4.0], device=DEVICE), atol=2e-3), 'the own goalkeeper'
            turn = 0.1 * t - math.pi / 2
            want = [0.5 * t + 1.0, -4.0, 1.0 + t, 0.0, math.cos(turn), math.sin(turn), 0.0]
            assert torch.allclose(others[2], torch.tensor(want, device=DEVICE), atol=2e-3), (t, others[2].tolist())
        game._place_ball(torch.tensor([1], device=DEVICE), game.root_position()[1:2, :, :2])
        game.refresh()
        game.remember()
        seen = game.observe()[:, 1]
        now, was = seen[:, :6], seen[:, gm.game_dim(4):].reshape(3, 2, 27)
        assert torch.allclose(was[1, :, :6], now[1].expand(2, 6), atol=2e-3), 'the new ball was always there'
        assert not torch.allclose(was[1, 0, 20:27], was[1, 1, 20:27], atol=2e-2), 'the players did not start anew'
        assert (was[0, :, :6] - now[0]).abs().amax() > 0.5, 'the other matches go on'
        env.reset()
        game.remember()
        seen = game.observe()
        others = seen[..., 14:14 + 21]
        assert torch.allclose(seen[..., gm.game_dim(4):].reshape(3, 4, 2, 27), torch.cat([seen[..., :6], others], -1)[:, :, None].expand(3, 4, 2, 27), atol=1e-4)
    finally:
        env.close()


def test_game_observation_is_finite_when_lying(solo):
    env, game = solo
    game.spawn_share = {'lying': 1.0}
    env.reset()
    for _ in range(5):
        game.step(torch.zeros(16, mo.JOINTS, device=DEVICE))
    obs = game.observe()
    assert torch.isfinite(obs).all() and torch.isfinite(game.amp_frames()).all()
    assert torch.allclose(obs[:, 0, 12:14].norm(dim=-1), torch.ones(16, device=DEVICE), atol=1e-4)
    game.spawn_share = {}


@pytest.mark.parametrize('case', ['ball_to_goal', 'ball_away', 'to_ball', 'upright', 'lying', 'time'])
def test_reward_terms(solo, case):
    env, game = solo
    game.spawn_share = {'lying': 1.0} if case == 'lying' else {}
    env.reset()
    game.side[:] = 1.0
    if case != 'lying':
        stand(game, xy=(-3.0, 0.0), velocity=(2.0, 0.0, 0.0) if case == 'to_ball' else (0.0, 0.0, 0.0))
    ball(game, (0.0, 0.0, sc.BALL_RADIUS), {'ball_to_goal': (2.0, 0.0, 0.0), 'ball_away': (-2.0, 0.0, 0.0)}.get(case, (0.0, 0.0, 0.0)))
    game.refresh()
    terms = game.after_step()['terms']
    want = {'ball_to_goal': ('ball_to_goal', 0.1 * 0.5 * 2), 'ball_away': ('ball_to_goal', 0.0), 'to_ball': ('to_ball', 0.1 * 0.25 * 2),
            'upright': ('upright', 0.1), 'time': ('time', -0.005)}
    if case == 'lying':
        assert (terms['upright'] < 0.03).all()
    else:
        name, value = want[case]
        assert torch.allclose(terms[name], torch.full((16, 1), value, device=DEVICE), atol=2e-3), terms[name][0]
    game.spawn_share = {}


@pytest.mark.parametrize('yaw, share', [(0.0, 1.0), (math.pi / 3, 0.5), (math.pi / 2, 0.0), (math.pi, 0.0)])
def test_running_to_the_ball_pays_only_as_far_as_the_player_faces_it(solo, yaw, share):
    """`face_ball`: a robot's cameras look forward, so backing or crabbing up to the ball earns nothing."""
    env, game = solo
    env.reset()
    game.reward_w['face_ball'] = 1.0
    try:
        stand(game, xy=(-3.0, 0.0), yaw=yaw, velocity=(2.0, 0.0, 0.0))
        ball(game, (0.0, 0.0, sc.BALL_RADIUS))
        game.refresh()
        terms = game.after_step()['terms']
        assert torch.allclose(terms['to_ball'], torch.full((16, 1), 0.1 * 0.25 * 2 * share, device=DEVICE), atol=2e-3), terms['to_ball'][0]
        # away from the ball costs by the same share: were it to cost in full, a step this way and that would lose
        # on average, and the robot learns to stand still (every run with the one-sided rule did)
        stand(game, xy=(-3.0, 0.0), yaw=yaw, velocity=(-2.0, 0.0, 0.0))
        game.refresh()
        assert torch.allclose(game.after_step()['terms']['to_ball'], torch.full((16, 1), -0.1 * 0.25 * 2 * share, device=DEVICE), atol=2e-3)
    finally:
        game.reward_w['face_ball'] = 0.0


@pytest.mark.parametrize('yaw, share', [(0.0, 1.0), (math.pi / 2, 0.5), (math.pi, 0.0)])
def test_facing_the_ball_pays_a_standing_player(solo, yaw, share):
    """`face`: with the facing rule alone a player with its back to the ball has nothing to gain from turning,
    and any step it tries costs; this term pays the turn itself."""
    env, game = solo
    env.reset()
    assert (game.after_step()['terms']['face'] == 0).all(), 'off unless the config asks for it'
    game.reward_w['face'] = 0.5
    try:
        stand(game, xy=(-3.0, 0.0), yaw=yaw)
        ball(game, (0.0, 0.0, sc.BALL_RADIUS))
        game.refresh()
        terms = game.after_step()['terms']
        assert torch.allclose(terms['face'], torch.full((16, 1), 0.1 * 0.5 * share, device=DEVICE), atol=2e-3), terms['face'][0]
    finally:
        game.reward_w['face'] = 0.0


def test_facing_the_ball_pays_nothing_on_the_floor(solo):
    env, game = solo
    game.spawn_share = {'lying': 1.0}
    game.reward_w['face'] = 0.5
    try:
        env.reset()
        game.refresh()
        assert (game.after_step()['terms']['face'] < 0.1 * 0.5 * 0.3).all()
    finally:
        game.reward_w['face'] = 0.0
        game.spawn_share = {}


def _bearing(game):
    gap = game.ball_position()[:, :2] - game.root_position()[:, 0, :2]
    turn = torch.atan2(gap[:, 1], gap[:, 0]) - game._headings()[:, 0]
    return (turn + math.pi) % (2 * math.pi) - math.pi, gap


def test_ball_ahead_starts_walk_towards_the_ball(solo):
    """`spawn.ball_ahead`: a start on a walking frame has the ball in front, so carrying the stride on is what the
    reward pays; with the ball anywhere the robot learned to stop and stand instead."""
    env, game = solo
    game.spawn_share = {'ball_ahead': 1.0}
    try:
        assert game.ball_ahead == 1.0 and game.spawn_share == {}
        env.reset()
        game.refresh()
        bearing, gap = _bearing(game)
        assert (bearing.abs() < gm.AHEAD_SPREAD + 0.02).all(), bearing
        assert (gap.norm(dim=-1) >= gm.BALL_CLEARANCE - 1e-3).all()
        velocity = game.root_velocity()[:, 0, :2]
        moving = velocity.norm(dim=-1) > 0.5
        towards = (velocity * gap).sum(dim=-1) / gap.norm(dim=-1)
        assert moving.sum() >= 3 and (towards[moving] > 0).float().mean() >= 0.6, 'the clips mostly walk forward'
    finally:
        game.spawn_share = {}
    assert game.ball_ahead == 0.0
    env.reset()
    game.refresh()
    assert (_bearing(game)[0].abs() > 1.0).sum() >= 4, 'without it the ball is anywhere'
    with pytest.raises(ValueError):
        game.spawn_share = {'ball_ahead': 1.5}


def test_ball_ahead_leaves_starts_on_the_floor_alone(solo):
    env, game = solo
    game.spawn_share = {'lying': 1.0, 'ball_ahead': 1.0}
    try:
        env.reset()
        game.refresh()
        assert (_bearing(game)[0].abs() > 1.0).sum() >= 4
    finally:
        game.spawn_share = {}


def test_goal_is_detected_and_only_the_ball_moves(solo):
    env, game = solo
    env.reset()
    game.side[:8], game.side[8:] = 1.0, -1.0
    stand(game, xy=(-2.0, 1.0))
    ball(game, (sc.PITCH[0] / 2 + 0.2, 0.0, sc.BALL_RADIUS))
    game.refresh()
    before = game.players[0].data.root_link_pos_w.clone()
    out = game.after_step()
    assert (out['goals'][:8, 0] == 1).all() and (out['goals'][:8, 1] == 0).all()
    assert (out['goals'][8:, 1] == 1).all() and (out['goals'][8:, 0] == 0).all(), 'into the goal it defends'
    assert torch.allclose(out['terms']['goal'][:8], torch.full((8, 1), 15.0, device=DEVICE))
    assert (out['terms']['goal'][8:] == 0).all(), 'a goal conceded costs nothing'
    place = game.ball_position()
    assert (place[:, 0].abs() < sc.PITCH[0] / 2 - 0.5).all() and (place[:, 1].abs() < sc.PITCH[1] / 2 - 0.5).all()
    game.refresh()
    assert torch.equal(game.players[0].data.root_link_pos_w, before), 'only the ball is put back'
    assert not game.after_step()['goals'].any()


def test_with_a_goal_pause_the_ball_stays_in_the_net_before_it_is_put_back(solo):
    """Denys, 17 Dec, for the videos: "when goal is is scored continue running env for 0.5-1 s more instead of
    immediate reset". The goal is counted and paid once, on the step it is scored; the new ball comes `goal_pause` later."""
    env, game = solo
    env.reset()
    game.side[:] = 1.0
    stand(game, xy=(-2.0, 1.0))
    where = (sc.PITCH[0] / 2 + 0.2, 0.0, sc.BALL_RADIUS)
    game.goal_pause = 3 * env.step_dt
    try:
        ball(game, where)
        game.refresh()
        out = game.after_step()
        assert (out['goals'][:, 0] == 1).all() and torch.allclose(out['terms']['goal'], torch.full((16, 1), 15.0, device=DEVICE))
        for step in range(2):
            game.refresh()
            assert torch.allclose(game.ball_position(), torch.tensor(where, device=DEVICE).expand(16, 3)), f'in the net, step {step + 1}'
            out = game.after_step()
            assert not out['goals'].any() and (out['terms']['goal'] == 0).all() and not out['ball_out'].any(), 'one goal, counted once'
        game.refresh()
        assert torch.allclose(game.ball_position(), torch.tensor(where, device=DEVICE).expand(16, 3)), 'in the net until the pause is over'
        assert not game.after_step()['goals'].any()
        place = game.ball_position()
        assert (place[:, 0].abs() < sc.PITCH[0] / 2 - 0.5).all() and (place[:, 1].abs() < sc.PITCH[1] / 2 - 0.5).all(), 'the new ball'
        game.refresh()
        assert not game.after_step()['goals'].any()
        ball(game, where)
        game.refresh()
        assert (game.after_step()['goals'][:, 0] == 1).all(), 'the next goal counts'
        env.reset()                             # a scene that starts anew forgets the pause it was in
        game.side[:] = 1.0
        ball(game, where)
        game.refresh()
        assert (game.after_step()['goals'][:, 0] == 1).all(), 'a goal right after a restart counts'
    finally:
        game.goal_pause = 0.0
        env.reset()


@pytest.mark.parametrize('where', [(7.2, 0.0, 1.5), (7.2, 2.0, 0.11), (6.9, 0.0, 0.11), (7.82, 2.0, 0.11), (8.6, 0.0, 0.11), (30.0, 0.0, 0.11)])
def test_ball_over_the_bar_or_wide_is_no_goal(solo, where):
    env, game = solo
    env.reset()
    stand(game, xy=(-2.0, 1.0))
    ball(game, where)
    game.refresh()
    assert not game.after_step()['goals'].any()


@pytest.mark.parametrize('where', [(8.6, 0.0, 0.11), (0.0, -6.4, 0.11), (2.0, 13.0, 0.3), (3.0, 1.0, -2.0)])
def test_ball_out_of_the_pitch_is_put_back_without_a_goal(solo, where):
    env, game = solo
    env.reset()
    stand(game, xy=(-2.0, 1.0))
    ball(game, where)
    game.refresh()
    out = game.after_step()
    assert not out['goals'].any() and (out['terms']['goal'] == 0).all() and out['ball_out'].all()
    place = game.ball_position()
    assert (place[:, 0].abs() <= game.spawn_half[0]).all() and (place[:, 1].abs() <= game.spawn_half[1]).all() and (place[:, 2] > 0).all()
    game.refresh()
    assert not game.after_step()['ball_out'].any()


@pytest.mark.parametrize('where, out', [((0.0, 5.7, 0.11), True), ((-7.7, 3.0, 0.11), True), ((0.0, 5.3, 0.11), False), ((6.9, 4.9, 2.5), False)])
def test_a_ball_that_got_over_the_field_box_is_out(solo, where, out):
    """The box holds the ball from both sides: one that got over it could not come back, so it is put back."""
    env, game = solo
    env.reset()
    stand(game, xy=(-2.0, 1.0))
    ball(game, where)
    game.refresh()
    assert bool(game.after_step()['ball_out'].all()) is out and sc.BALL_OUT == 0.5


def test_the_field_box_turns_the_ball_and_lets_a_player_stand_in_it(solo):
    env, game = solo
    env.reset()
    stand(game, xy=(3.0, sc.PITCH[1] / 2 + 0.05))                   # in the middle of the box's wall on the side line
    ball(game, (-3.0, 3.0, sc.BALL_RADIUS), velocity=(0.0, 8.0, 0.0))
    game.refresh()
    furthest = torch.zeros(game.num_envs, device=DEVICE)
    for _ in range(40):
        _, out = game.step(torch.zeros(game.num_envs, mo.JOINTS, device=DEVICE))
        assert not out['ball_out'].any() and not out['restarted'].any()
        furthest = torch.maximum(furthest, game.ball_position()[:, 1])
    assert (furthest < sc.PITCH[1] / 2).all() and (furthest > sc.PITCH[1] / 2 - 2 * sc.BALL_RADIUS).all(), 'the ball came to the line and no further'
    assert (game.ball_velocity()[:, 1] < 0).all(), 'and came back'
    moved = game.root_position()[:, 0, :2] - torch.tensor([3.0, sc.PITCH[1] / 2 + 0.05], device=DEVICE)
    assert (moved.norm(dim=-1) < 0.3).all(), 'a wall inside a player would throw it out'


def test_a_wild_speed_does_not_pay_more_than_a_fast_ball(solo):
    env, game = solo
    env.reset()
    game.side[:] = 1.0
    stand(game, xy=(-2.0, 1.0), velocity=(300.0, 0.0, 0.0))
    ball(game, (0.0, 1.0, sc.BALL_RADIUS), velocity=(500.0, 0.0, 0.0))
    game.refresh()
    terms = game.after_step()['terms']
    assert torch.allclose(terms['ball_to_goal'], torch.full((16, 1), 0.1 * 0.5 * gm.BALL_SPEED_CAP, device=DEVICE), rtol=1e-3)
    assert torch.allclose(terms['to_ball'], torch.full((16, 1), 0.1 * 0.25 * gm.PLAYER_SPEED_CAP, device=DEVICE), rtol=1e-3)


def test_joints_past_their_soft_limits_cost(solo):
    env, game = solo
    env.reset()
    stand(game, xy=(-2.0, 1.0))
    game.refresh()
    assert (game.after_step()['terms']['joint_limit'] == 0).all(), 'the standing pose is inside the limits'
    entity = game.players[0]
    joints = entity.data.default_joint_pos.clone()
    knee = list(entity.joint_names).index('left_knee_joint')
    joints[:, knee] = entity.data.soft_joint_pos_limits[:, knee, 1] + 0.2
    entity.write_joint_state_to_sim(joints, torch.zeros_like(joints))
    game.refresh()
    assert torch.allclose(game.after_step()['terms']['joint_limit'], torch.full((16, 1), -0.1 * 1.0 * 0.2, device=DEVICE), atol=1e-4)


def test_heading_is_steady_for_players_thrashing_on_the_floor(solo):
    """The frame of the game observation and of the discriminator must not jump while a player lies and moves."""
    env, game = solo
    game.spawn_share = {'lying': 1.0}
    env.reset()
    env.episode_length_buf[:] = 0
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    before, jumps, steps = game._headings().clone(), 0, 150
    for _ in range(steps):
        game.step(0.5 * torch.rand(16, mo.JOINTS, generator=generator, device=DEVICE) - 0.25)
        now = game._headings().clone()
        jumps += int((((now - before + math.pi) % (2 * math.pi) - math.pi).abs() > 1.0).sum())
        before = now
    game.spawn_share = {}
    assert jumps <= 2, f'{jumps} heading jumps of more than 1 rad in {16 * steps} player-steps'


def test_fallen_bank_is_not_one_pose(solo):
    env, game = solo
    default = game.players[0].data.default_joint_pos[0]
    away = (game.bank['joint_pos'] - default).abs().mean(dim=-1)
    assert away.mean() > 0.2, 'limbs lie as they fell, not held in the standing pose'
    assert (game.bank['height'] < gm.DOWN_HEIGHT).all() and len(game.bank['height']) >= 64
    spread = game.bank['joint_pos'].std(dim=0).mean()
    assert spread > 0.15, spread


def test_discriminator_frame_of_a_clip_start_is_the_clips_frame(solo):
    env, game = solo
    game.spawn_share = {'get_up': 0.5}
    env.reset()
    game.spawn_share = {}
    index = game.spawn_index[:, 0]
    assert torch.allclose(game.amp_frames()[:, 0], game.motion.frames[index], atol=2e-4)


def test_the_ball_slows_down_on_the_gpu_too(solo):
    env, game = solo
    env.reset()
    env.episode_length_buf[:] = 0
    stand(game, xy=(-5.0, -3.0))
    ball(game, (-3.0, 3.0, sc.BALL_RADIUS), velocity=(3.0, 0.0, 0.0))
    game.refresh()
    for _ in range(100):                                    # 2 s
        game.step(torch.zeros(16, mo.JOINTS, device=DEVICE))
    speed = game.ball_velocity()[:, :2].norm(dim=-1)                # 3 m/s sliding: rolling at 2.1 after 0.1 s, then -1 m/s a second
    assert (speed > 0.05).all() and (speed < 0.7).all(), speed


def test_spawn_keeps_clearances(four):
    env, game = four
    game.spawn_share = {'lying': 0.3, 'get_up': 0.3}
    for _ in range(10):
        env.reset()
        place = torch.stack([p.data.root_link_pos_w[:, :2] for p in game.players], dim=1)          # (N, P, 2)
        gaps = (place[:, :, None] - place[:, None]).norm(dim=-1) + 100 * torch.eye(4, device=DEVICE)
        assert gaps.min() >= gm.PLAYER_CLEARANCE - 1e-3
        assert (place - game.ball_position()[:, None, :2]).norm(dim=-1).min() >= gm.BALL_CLEARANCE - 1e-3
        assert (place[..., 0].abs() <= game.spawn_half[0] + 1e-3).all() and (place[..., 1].abs() <= game.spawn_half[1] + 1e-3).all()
    game.spawn_share = {}


def test_a_larger_pitch_moves_the_goal_lines_the_spawns_and_what_a_player_is_told(motion):
    """Denys, 17 Dec: "it looks a field should be slightly bigger". With `pitch: (16, 11)` a ball past the old goal
    line at 7 m is in play, one past 8 m is a goal; players and balls start anywhere inside the new lines less 1 m;
    a player is told the way to the goals where they now stand and its own place as a share of the new half."""
    env, game = gm.build(16, 0, motion, device=DEVICE, randomize=False, noise=False, pushes=False, pitch=(16.0, 11.0))
    assert game.pitch == (16.0, 11.0) and game.spawn_half == (7.0, 4.5)
    far = 0.0
    for _ in range(6):
        env.reset()
        place = torch.cat([game.players[0].data.root_link_pos_w[:, :2], game.ball_position()[:, :2]])
        assert (place[:, 0].abs() <= 7.0 + 1e-3).all() and (place[:, 1].abs() <= 4.5 + 1e-3).all()
        far = max(far, float(place[:, 0].abs().max()))
    assert far > 6.0, 'the new ground is used (the old spawns ended at 6 m)'
    game.side[:] = 1.0
    stand(game, xy=(4.0, 0.0))
    ball(game, (7.5, 0.0, sc.BALL_RADIUS))
    game.refresh()
    seen = game.observe()[:, 0]
    assert torch.allclose(seen[:, 6:8], torch.tensor([-12.0, 0.0], device=DEVICE).expand(16, 2), atol=1e-3), 'its own goal, 12 m behind'
    assert torch.allclose(seen[:, 8:10], torch.tensor([4.0, 0.0], device=DEVICE).expand(16, 2), atol=1e-3)
    assert torch.allclose(seen[:, 10:12], torch.tensor([0.5, 0.0], device=DEVICE).expand(16, 2), atol=1e-3)
    out = game.after_step()
    assert not out['goals'].any() and not out['ball_out'].any(), 'past the old line and still in play'
    ball(game, (8.2, 0.0, sc.BALL_RADIUS))
    game.refresh()
    assert (game.after_step()['goals'][:, 0] == 1).all()
    ball(game, (3.0, 5.4, 2.5))                                  # over the side box of the new pitch, inside its lines
    game.refresh()
    assert not game.after_step()['ball_out'].any()
    env.close()


def test_spawn_kinds(solo):
    env, game = solo
    game.spawn_share = {'lying': 1.0}
    env.reset()
    assert (game.players[0].data.root_link_pos_w[:, 2] < gm.DOWN_HEIGHT).all()
    game.spawn_share = {}
    env.reset()
    assert (game.players[0].data.root_link_pos_w[:, 2] > 0.55).all()
    assert len(game.bank['joint_pos']) >= 16
    with pytest.raises(ValueError, match='spawn'):
        game.spawn_share = {'flying': 0.5}


def test_lying_starts_from_a_file(solo, tmp_path):
    """`spawn.fallen`: poses gathered elsewhere (robots that did not get up in a match), a share `fallen_share` of the
    lying starts; the rest are the env's own. Without `lying` nobody starts on them."""
    env, game = solo
    own, path = game.bank, tmp_path / 'fallen.pt'
    file = {'height': torch.full((3,), 0.31), 'quat': own['quat'][:3].cpu(), 'joint_pos': own['joint_pos'][:3].cpu()}
    torch.save(file, path)
    lies = lambda: game.players[0].data.root_link_pos_w[:, 2].clone()
    try:
        game.spawn_share = {'lying': 1.0, 'fallen': str(path), 'fallen_share': 1.0}
        env.reset()
        assert (lies() - 0.31).abs().max() < 1e-3
        game.spawn_share = {'lying': 1.0, 'fallen': str(path), 'fallen_share': 0.5}
        seen = []
        for _ in range(8):
            env.reset()
            seen.append((lies() - 0.31).abs() < 1e-4)
        assert 0.35 < torch.cat(seen).float().mean() < 0.65
        game.spawn_share = {'fallen': str(path), 'fallen_share': 1.0}
        env.reset()
        assert (lies() > 0.55).all()
        with pytest.raises(ValueError, match='fallen'):
            game.spawn_share = {'lying': 1.0, 'fallen_share': 0.5}
        with pytest.raises(ValueError, match='fallen'):
            game.spawn_share = {'lying': 1.0, 'fallen': str(path), 'fallen_share': 1.5}
    finally:
        game.spawn_share = {}
    env.reset()
    assert (lies() > 0.55).all()


def test_own_half_starts(four):
    """`spawn.own_half` (the start rule of the BoxHead populations, 11 Dec): the ball anywhere, every player anywhere
    in the half of the goal it defends, so that nobody starts with an open goal in front of it."""
    env, game = four
    game.spawn_share = {'lying': 0.3, 'own_half': 1.0}
    ball_x = []
    try:
        for _ in range(5):
            env.reset()
            game.refresh()
            place = game.root_position()[..., :2]
            assert (place[..., 0] * game.side <= 1e-3).all(), 'home attacks +x, so it starts at x < 0'
            gaps = (place[:, :, None] - place[:, None]).norm(dim=-1) + 100 * torch.eye(4, device=DEVICE)
            assert gaps.min() >= gm.PLAYER_CLEARANCE - 1e-3
            assert (place - game.ball_position()[:, None, :2]).norm(dim=-1).min() >= gm.BALL_CLEARANCE - 1e-3
            ball_x.append(game.ball_position()[:, 0])
        ball_x = torch.cat(ball_x)
        assert 0.35 < (ball_x > 0).float().mean() < 0.65
        game.spawn_share = {'own_half': 0.5}
        env.reset()
        game.refresh()
        home = (game.root_position()[..., 0] * game.side <= 1e-3).all(dim=1).float().mean()
        assert 0.3 < home < 0.75, 'half of the scenes, and one in sixteen of the rest by chance'
    finally:
        game.spawn_share = {}
    assert game.own_half == 0.0
    with pytest.raises(ValueError, match='own_half'):
        game.spawn_share = {'own_half': 1.5}


def test_after_a_goal_everybody_starts_anew(four):
    """`spawn.after_goal`: a goal puts the ball and every player at a new place, as at the start of a match, and the
    match goes on: nothing ends. A player that lay on the floor lies on the floor at its new place too: a goal gets
    nobody to its feet. The other scenes are not touched."""
    env, game = four
    game.spawn_share = {'own_half': 1.0, 'after_goal': True}
    still = torch.zeros(game.num_envs, env.action_manager.total_action_dim, device=DEVICE)
    try:
        env.reset()
        for player in range(4):
            stand(game, player, xy=(-6.0 + 3.0 * player, 3.0))
        lying = game.bank
        ids = torch.arange(game.num_envs, device=DEVICE)
        pose = lambda name: lying[name][:1].expand(game.num_envs, *lying[name].shape[1:])
        spot = torch.cat([torch.tensor([[-6.0, -3.0]], device=DEVICE).expand(game.num_envs, 2), pose('height')[:, None]], dim=-1)
        game.set_player(0, ids, spot, pose('quat'), pose('joint_pos'), torch.zeros(game.num_envs, 6, device=DEVICE), torch.zeros(game.num_envs, mo.JOINTS, device=DEVICE))
        ball(game, (0.0, 0.0, sc.BALL_RADIUS))
        scoring = ids[:20]
        game.set_ball(scoring, torch.tensor([[game.pitch[0] / 2 + 0.3, 0.0, sc.BALL_RADIUS]], device=DEVICE).expand(20, 3), torch.zeros(20, 3, device=DEVICE))
        game.refresh()
        before, clock = game.root_position().clone(), env.episode_length_buf.clone()
        _, out = game.step(still)
        assert (out['goals'][:20, 0] == 1).all() and not out['goals'][20:].any()
        obs, out = game.step(still)
        assert not out['goals'].any(), 'a goal counts once'
        assert not out['restarted'].any() and (env.episode_length_buf == clock + 2).all(), 'the match goes on'
        assert (out['respawned'] == (ids < 20)).all()
        after = game.root_position()
        moved = (after[..., :2] - before[..., :2]).norm(dim=-1)
        assert (moved[20:] < 0.2).all() and (moved[:20].amax(dim=1) > 1.0).all()
        assert (after[:20, :, 0] * game.side[:20] <= 0.05).all(), 'the start rule holds after a goal too'
        assert (after[:20, 0, 2] < gm.DOWN_HEIGHT).all() and (after[:20, 1:, 2] > 0.55).all()
        assert (game.ball_position()[:20, 0].abs() < game.pitch[0] / 2).all()
        joints = ec.proprio(obs, 4)[:, :, 30:30 + 5 * mo.JOINTS].reshape(game.num_envs, 4, 5, mo.JOINTS)
        assert torch.allclose(joints[:20], joints[:20, :, :1].expand(-1, -1, 5, -1), atol=1e-5), 'the sensors\' history starts anew'
        assert not torch.allclose(joints[20:, 1:], joints[20:, 1:, :1].expand(-1, -1, 5, -1), atol=1e-5)
        _, out = game.step(still)
        assert not out['respawned'].any()
    finally:
        game.spawn_share = {}
    assert game.after_goal is False


def test_a_drill_with_few_defenders(four):
    """`spawn.defenders` (the passing drill, 24 Dec: two learn to pass where nobody or one is in the way): how many of the away
    team play, drawn for each start out of the list. The rest lie outside the touch line, out of the ball's reach, for the whole
    match and after a goal too, and `idle` says who they are."""
    env, game = four
    still = torch.zeros(game.num_envs, env.action_manager.total_action_dim, device=DEVICE)
    try:
        game.spawn_share = {'defenders': [0, 1], 'after_goal': True}
        counts = []
        for _ in range(4):
            env.reset()
            game.refresh()
            idle, place = game.idle, game.root_position()
            assert not idle[:, :2].any(), 'the home team plays'
            assert ((~idle[:, 2:]).sum(dim=1) <= 1).all() and not idle[idle[:, 2:].sum(dim=1) == 1][:, 2].any(), 'the first of them plays'
            counts.append((~idle[:, 2:]).sum(dim=1))
            out = place[..., 1].abs() > game.pitch[1] / 2 + 0.8
            assert torch.equal(out, idle) and (place[idle][:, 2] < gm.DOWN_HEIGHT).all() and (place[~idle][:, 2] > 0.55).all()
            apart = (place[:, 2, :2] - place[:, 3, :2]).norm(dim=-1)[idle[:, 2:].all(dim=1)]
            assert (apart > 1.9).all()
        assert 0.3 < torch.cat(counts).float().mean() < 0.7
        ball(game, (game.pitch[0] / 2 + 0.3, 0.0, sc.BALL_RADIUS))
        game.refresh()
        game.step(still)
        _, out = game.step(still)
        assert out['respawned'].all() and torch.equal(game.root_position()[..., 1].abs() > game.pitch[1] / 2 + 0.8, game.idle)
    finally:
        game.spawn_share = {}
    env.reset()
    assert not game.idle.any()
    for wrong in ([0, 3], [], [0.5]):
        with pytest.raises(ValueError, match='defenders'):
            game.spawn_share = {'defenders': wrong}


def test_passing_starts(four):
    """`spawn.passer` (24 Dec, after the film of a passing drill in which both ran after the ball side by side): that share of
    the starts has one of the home team, either of them, at the ball and facing it, and its mates PASS_MATE away from it."""
    env, game = four
    try:
        game.spawn_share = {'passer': 1.0, 'defenders': [0], 'after_goal': True}
        first = []
        for _ in range(5):
            env.reset()
            game.refresh()
            at, place = game.ball_position()[:, None, :2], game.root_position()[:, :2, :2]
            far = (place - at).norm(dim=-1)
            near = far.argmin(dim=1)
            first.append(near)
            rows = torch.arange(64, device=DEVICE)
            assert (far[rows, near] > gm.BALL_CLEARANCE - 1e-3).all() and (far[rows, near] < 2.05).all()
            mate = far[rows, 1 - near]
            assert (mate > gm.PASS_MATE[0] - 1e-3).all() and (mate < gm.PASS_MATE[1] + 1e-3).all()
            gap = at[:, 0] - place[rows, near]
            off = torch.atan2(gap[:, 1], gap[:, 0]) - game._headings()[rows, near]
            assert (torch.atan2(off.sin(), off.cos()).abs() < gm.AHEAD_SPREAD + 0.02).all()
            assert (place.abs() <= torch.tensor(game.spawn_half, device=DEVICE) + 1e-3).all() and not game.ball_velocity().any()
        assert 0.35 < torch.cat(first).float().mean() < 0.65
        game.spawn_share = {'passer': 1.0}
        env.reset()
        game.refresh()
        apart = (game.root_position()[:, 2:, None, :2] - game.root_position()[:, None, :2, :2]).norm(dim=-1)
        assert apart.min() > gm.PLAYER_CLEARANCE - 1e-3, 'the defenders are placed clear of them'
    finally:
        game.spawn_share = {}
    with pytest.raises(ValueError, match='passer'):
        game.spawn_share = {'passer': 1.5}


def test_a_duel_start_puts_one_field_player_of_each_team_at_the_ball(four):
    """`spawn.duel` (26 Dec; the robots never practised winning the ball from an opponent): that share of the starts has
    one field player of each team DUEL_REACH from a resting ball and facing it, everybody else DUEL_CLEAR from it."""
    env, game = four
    rows, half = torch.arange(64, device=DEVICE), torch.tensor(game.spawn_half, device=DEVICE)
    try:
        for goalie, field in ((None, (0, 1)), ('both', (1,))):
            game.spawn_share = {'duel': 1.0, 'after_goal': True, **({'goalie': goalie} if goalie else {})}
            drawn = torch.zeros(4, device=DEVICE)
            for _ in range(4):
                env.reset()
                game.refresh()
                ball, place = game.ball_position()[:, None, :2], game.root_position()[:, :, :2]
                assert (ball.abs() <= half + 1e-3).all() and not game.ball_velocity().any()
                far = (place - ball).norm(dim=-1)
                near = torch.stack([far[:, :2].argmin(dim=1), 2 + far[:, 2:].argmin(dim=1)], dim=1)       # one of each team
                close = far.gather(1, near)
                assert (close > gm.DUEL_REACH[0] - 1e-3).all() and (close < gm.DUEL_REACH[1] + 1e-3).all()
                others = far.scatter(1, near, math.inf).amin(dim=1)
                assert (others > gm.DUEL_CLEAR - 1e-3).float().mean() > 0.95
                two = place[rows[:, None], near]
                assert (two[:, 0] - two[:, 1]).norm(dim=-1).min() > gm.DUEL_REACH[0] - 1e-3, 'not in each other'
                gap = ball - two
                off = torch.atan2(gap[..., 1], gap[..., 0]) - game._headings().gather(1, near)
                assert (torch.atan2(off.sin(), off.cos()).abs() < gm.AHEAD_SPREAD + 0.02).all()
                drawn.scatter_add_(0, near.flatten(), torch.ones(128, device=DEVICE))
            expected = [k in field or k - 2 in field for k in range(4)]
            assert [bool(d > 40) for d in drawn] == expected and [bool(d > 0) for d in drawn] == expected, drawn
        game.spawn_share = {'duel': 0.5}
        env.reset()
        game.refresh()
        far = (game.root_position()[:, :, :2] - game.ball_position()[:, None, :2]).norm(dim=-1)
        assert 0 < ((far[:, :2].amin(1) < gm.DUEL_REACH[1]) & (far[:, 2:].amin(1) < gm.DUEL_REACH[1])).sum() < 64
    finally:
        game.spawn_share = {}
    for wrong in ({'duel': 1.5}, {'duel': 0.5, 'passer': 0.5}):
        with pytest.raises(ValueError, match='duel'):
            game.spawn_share = wrong


def test_passing_starts_with_goalkeepers(four):
    """`passer` beside `goalie` (27 Dec: two against one and the goalkeepers, in the scene of a match): the player at the ball
    is a field player, never the goalkeeper, who stands in its goal, and the ball lies GOALIE_CLEAR or more from a guarded goal."""
    env, game = four
    try:
        game.spawn_share = {'passer': 1.0, 'goalie': 'both', 'defenders': [1], 'after_goal': True}
        for _ in range(5):
            env.reset()
            game.refresh()
            at, place = game.ball_position()[:, :2], game.root_position()[..., :2]
            far = (place - at[:, None]).norm(dim=-1)
            assert (far[:, 1] > gm.BALL_CLEARANCE - 1e-3).all() and (far[:, 1] < 2.05).all(), 'the field player is at the ball'
            goal = torch.stack([-game.side * game.pitch[0] / 2, torch.zeros_like(game.side)], dim=-1)
            for keeper in (0, 2):
                assert ((place[:, keeper] - goal[:, keeper]).norm(dim=-1) < 1.6).all()
                assert ((at - goal[:, keeper]).norm(dim=-1) > gm.GOALIE_CLEAR - 1e-3).all()
            assert torch.equal(game.idle, torch.tensor([False, False, False, True], device=DEVICE).expand(64, 4))
            assert (place[:, 1:2] - place[:, [0, 2]]).norm(dim=-1).min() > gm.PLAYER_CLEARANCE - 1e-3
        side = game.side[:1].expand(4096, 4)
        pair = game._passing_places(4096, side)
        assert not (pair['players'][:, 0] - pair['ball']).norm(dim=-1).lt(gm.PASS_MATE[0] - 1e-3).any(), 'the goalkeeper is never the one at the ball'
        goals = torch.tensor([[-1.0, 0.0], [1.0, 0.0]], device=DEVICE) * game.pitch[0] / 2
        assert (pair['players'][:, 1, None] - goals).norm(dim=-1).min() > gm.PLAYER_CLEARANCE + 1.2 and (pair['ball'][:, None] - goals).norm(dim=-1).min() > gm.GOALIE_CLEAR - 1e-3
    finally:
        game.spawn_share = {}


def test_a_goalkeeper_starts_in_its_goal_and_pays_for_leaving_it(four):
    """Denys, 24 Dec: "in 3v3 one should always have goalkeeper roal". The first player of a team is its goalkeeper.
    `spawn.goalie`: it starts up to 1.2 m in front of the goal it defends, facing up the pitch, with the ball GOALIE_CLEAR away
    or more: `home` for that team alone (a keeper's drill against an attacker), `both` for a match. `guard`: what a metre
    beyond GUARD from the middle of its goal costs a goalkeeper a step, GUARD_CAP metres at most; nobody else pays."""
    env, game = four
    kept = dict(game.reward_w)
    try:
        for who, keepers in (('home', [0]), ('both', [0, 2])):
            game.spawn_share = {'goalie': who, 'own_half': 1.0}
            for _ in range(3):
                env.reset()
                game.refresh()
                place, side = game.root_position()[..., :2], game.side
                goal = torch.stack([-side * game.pitch[0] / 2, torch.zeros_like(side)], dim=-1)
                depth = (place[..., 0] - goal[..., 0]) * side
                for k in keepers:
                    assert (depth[:, k] > 0.3).all() and (depth[:, k] < 1.25).all() and (place[:, k, 1].abs() < sc.GOAL[0] / 2).all()
                    away = game._headings()[:, k] - (side[:, k] < 0) * math.pi
                    assert (torch.atan2(away.sin(), away.cos()).abs() < gm.AHEAD_SPREAD + 0.02).all()
                    assert (game.ball_position()[:, :2] - goal[:, k]).norm(dim=-1).min() >= gm.GOALIE_CLEAR - 1e-3
                assert (depth[:, 1] > 1.3).float().mean() > 0.6, 'the others start anywhere'
        assert gm.REWARD_DEFAULTS['guard'] == 0.0
        game.reward_w = {**kept, 'scale': 1.0, 'guard': 2.0}
        s, line = float(game.side[0, 0]), game.pitch[0] / 2

        def paid(out):
            stand(game, 0, (-s * (line - out), 0.0)); stand(game, 1, (0.0, 3.0)); stand(game, 2, (s * (line - 1.0), 0.0)); stand(game, 3, (0.0, -3.0))
            game.refresh()
            return game.after_step()['terms']['guard'][0].tolist()

        assert paid(1.0) == [0.0] * 4 and paid(gm.GUARD - 0.1) == [0.0] * 4
        assert paid(gm.GUARD + 1.5) == pytest.approx([-3.0, 0.0, 0.0, 0.0], abs=1e-2)
        assert paid(gm.GUARD + gm.GUARD_CAP + 1.0) == pytest.approx([-2.0 * gm.GUARD_CAP, 0.0, 0.0, 0.0], abs=1e-2)
    finally:
        game.reward_w, game.spawn_share = kept, {}
    with pytest.raises(ValueError, match='goalie'):
        game.spawn_share = {'goalie': 'away'}


def test_rolling_balls(four):
    """`spawn.rolling` (drills, Denys 24 Dec: "kicking ball from different positions even moving"): that share of the
    placed balls rolls along the floor, half of them at one of the players as a pass would, the rest any way. At a
    start and when a ball is placed alone after a goal."""
    env, game = four
    still = torch.zeros(game.num_envs, env.action_manager.total_action_dim, device=DEVICE)
    low, high = gm.ROLL_SPEED
    try:
        game.spawn_share = {'rolling': 1.0}
        aimed = []
        for _ in range(6):
            env.reset()
            game.refresh()
            velocity, at = game.ball_velocity(), game.ball_position()
            speed = velocity[:, :2].norm(dim=-1)
            assert (speed > low - 1e-3).all() and (speed < high + 1e-3).all() and (velocity[:, 2] == 0).all()
            gap = game.root_position()[..., :2] - at[:, None, :2]
            along = (velocity[:, None, :2] / speed[:, None, None] * gap / gap.norm(dim=-1, keepdim=True)).sum(-1)
            aimed.append((along > 0.9999).any(dim=1))
        assert 0.4 < torch.cat(aimed).float().mean() < 0.62
        ball(game, (game.pitch[0] / 2 + 0.3, 0.0, sc.BALL_RADIUS))
        game.refresh()
        _, out = game.step(still)
        assert (out['goals'][:, 0] == 1).all() and (game.ball_velocity()[:, :2].norm(dim=-1) > low - 1e-3).all()
        game.spawn_share = {'rolling': 0.5}
        env.reset()
        assert 0.25 < (game.ball_velocity().norm(dim=-1) > 0).float().mean() < 0.75
    finally:
        game.spawn_share = {}
    env.reset()
    assert not game.ball_velocity().any(), 'the default: every ball at rest'
    with pytest.raises(ValueError, match='rolling'):
        game.spawn_share = {'rolling': 1.5}


def test_keeper_starts(solo, four):
    """`spawn.keeper` (drills, "also be goalkeeper"), for a player alone: that share of the starts is a shot on the goal
    it defends, on target and hard enough to get there, with the player in front of that goal and facing the ball. One
    that lies on the floor is not put there."""
    env, game = solo
    try:
        game.spawn_share = {'keeper': 1.0}
        sides = []
        for _ in range(6):
            env.reset()
            game.refresh()
            side = game.side[:, 0]
            sides.append(side.clone())
            turned = lambda v: v[:, :2] * side[:, None]                         # the pitch as attacked along +x
            line = -game.pitch[0] / 2
            man, at, velocity = turned(game.root_position()[:, 0]), turned(game.ball_position()), turned(game.ball_velocity())
            assert (man[:, 0] > line).all() and (man[:, 0] < line + 2.5).all() and (man[:, 1].abs() < sc.GOAL[0] / 2).all()
            assert (at[:, 0] - line > 3.0).all() and ((at - man).norm(dim=-1) > gm.BALL_CLEARANCE).all()
            assert (at[:, 0].abs() <= game.spawn_half[0] + 1e-3).all() and (at[:, 1].abs() <= game.spawn_half[1] + 1e-3).all()
            time = (line - at[:, 0]) / velocity[:, 0]
            assert (time > 0).all() and ((at + velocity * time[:, None])[:, 1].abs() < sc.GOAL[0] / 2 - sc.BALL_RADIUS).all(), 'on target'
            far = torch.stack([torch.full_like(time, line) - at[:, 0], (velocity * time[:, None])[:, 1]], dim=-1).norm(dim=-1)
            assert (velocity.norm(dim=-1) ** 2 > 2 * 1.02 * far).all(), 'a rolling ball loses about 1 m/s every second'
            gap = game.ball_position()[:, :2] - game.root_position()[:, 0, :2]
            off = torch.atan2(gap[:, 1], gap[:, 0]) - game._headings()[:, 0]
            assert (torch.atan2(off.sin(), off.cos()).abs() < gm.AHEAD_SPREAD + 0.02).all()
        assert 0.2 < (torch.cat(sides) > 0).float().mean() < 0.8, 'it defends either goal'
        game.spawn_share = {'keeper': 1.0, 'lying': 1.0}
        env.reset()
        assert not game.ball_velocity().any()
    finally:
        game.spawn_share = {}
    env.reset()
    assert not game.ball_velocity().any()
    with pytest.raises(ValueError, match='keeper'):
        game.spawn_share = {'keeper': -0.1}
    with pytest.raises(ValueError, match='keeper'):
        four[1].spawn_share = {'keeper': 0.5}


def test_keeper_starts_with_shots_through_the_air(solo):
    """`spawn.lofted` (Denys, 24 Dec: "for keeper ball should go higher sometimes"): that share of the shots flies, and
    comes down to the goal line inside the goal, under its bar, at any height; the rest roll as before."""
    env, game = solo
    try:
        game.spawn_share = {'keeper': 1.0, 'lofted': 1.0}
        heights = []
        for _ in range(8):
            env.reset()
            side = game.side[:, 0]
            at, velocity = game.ball_position(), game.ball_velocity()
            assert (velocity[:, 2] > 0).all()
            time = (-side * game.pitch[0] / 2 - at[:, 0]) / velocity[:, 0]
            assert (time > 0.4).all() and (time < 1.2).all()
            assert ((at + velocity * time[:, None])[:, 1].abs() < sc.GOAL[0] / 2 - sc.BALL_RADIUS).all()
            top = at[:, 2] + velocity[:, 2] ** 2 / (2 * 9.81)
            assert (top < sc.BOX_HEIGHT).all(), 'inside the field box all the way'
            heights.append(at[:, 2] + velocity[:, 2] * time - 0.5 * 9.81 * time ** 2)
        heights = torch.cat(heights)
        assert heights.min() > sc.BALL_RADIUS and heights.max() < sc.GOAL[1] - sc.BALL_RADIUS
        assert heights.min() < 0.4 and heights.max() > 0.9
        still = torch.zeros(game.num_envs, env.action_manager.total_action_dim, device=DEVICE)
        env.reset()
        game.set_player(0, None, torch.tensor([0.0, 6.0, gm.STAND_HEIGHT], device=DEVICE).expand(16, 3), yaw_quat(torch.zeros(16, device=DEVICE)),
                        game.players[0].data.default_joint_pos, torch.zeros(16, 6, device=DEVICE), torch.zeros(16, mo.JOINTS, device=DEVICE))
        let_in = torch.zeros(16, device=DEVICE)
        for _ in range(int(1.3 / env.step_dt)):
            let_in += game.step(still)[1]['goals'][:, 1]
            game.spawn_share = {}                       # the balls placed after these roll nowhere
        assert (let_in == 1).float().mean() > 0.9, 'with the player out of the way they go in'
        game.spawn_share = {'keeper': 1.0, 'lofted': 0.5}
        flying = []
        for _ in range(6):
            env.reset()
            flying.append(game.ball_velocity()[:, 2] > 0)
        assert 0.3 < torch.cat(flying).float().mean() < 0.7
    finally:
        game.spawn_share = {}
    with pytest.raises(ValueError, match='lofted'):
        game.spawn_share = {'lofted': 2.0}


def test_nobody_is_moved_after_a_fall(solo):
    env, game = solo
    env.reset()
    last = game.players[0].data.root_link_pos_w.clone()
    restarts, jump = 0, 0.0
    for _ in range(200):                                # 4 s without control: a clip's runner does not stay up
        _, out = game.step(torch.zeros(16, mo.JOINTS, device=DEVICE))
        now = game.players[0].data.root_link_pos_w.clone()
        jump = max(jump, float((now - last).norm(dim=-1).max()))
        restarts += int(out['restarted'].sum())
        last = now
    assert out['down'].any(), 'somebody fell'
    assert jump < 0.3 and restarts == 0


def test_broken_scene_restarts_alone(solo):
    env, game = solo
    env.reset()
    for _ in range(3):
        game.step(torch.zeros(16, mo.JOINTS, device=DEVICE))
    clock = env.episode_length_buf.clone()
    game.players[0].write_joint_velocity_to_sim(torch.full((1, mo.JOINTS), float('nan'), device=DEVICE), env_ids=torch.tensor([5], device=DEVICE))
    _, out = game.step(torch.zeros(16, mo.JOINTS, device=DEVICE))
    assert out['broken'].tolist() == [i == 5 for i in range(16)]
    assert (out['reward'][5] == 0).all() and torch.isfinite(out['reward']).all() and torch.isfinite(game.observe()).all()
    assert env.episode_length_buf[5] == 0 and (env.episode_length_buf[torch.arange(16) != 5] == clock[torch.arange(16) != 5] + 1).all()


def test_scene_that_blows_up_with_finite_numbers_restarts_and_pays_nothing(solo):
    # 20 Dec 2026: one scene of a 3v3 run blew up without a NaN; its joint_limit penalty reached a learner (-76M) and it stood still after
    env, game = solo
    env.reset()
    for _ in range(3):
        game.step(torch.zeros(16, mo.JOINTS, device=DEVICE))
    clock = env.episode_length_buf.clone()
    flying = torch.zeros(1, 6, device=DEVICE)
    flying[0, 0] = 2000.0                                               # m/s: no robot moves like this
    game.players[0].write_root_link_velocity_to_sim(flying, env_ids=torch.tensor([5], device=DEVICE))
    _, out = game.step(torch.zeros(16, mo.JOINTS, device=DEVICE))
    assert out['broken'].tolist() == [i == 5 for i in range(16)]
    assert (out['reward'][5] == 0).all() and torch.isfinite(game.observe()).all()
    assert env.episode_length_buf[5] == 0 and (env.episode_length_buf[torch.arange(16) != 5] == clock[torch.arange(16) != 5] + 1).all()
    assert game.root_velocity().norm(dim=-1).max() < 10.0               # the scene started anew


def test_joint_limit_penalty_has_a_cap(solo):
    env, game = solo
    env.reset()
    game.step(torch.zeros(16, mo.JOINTS, device=DEVICE))
    far = game.players[0].data.joint_pos[5:6].clone() + 1000.0          # rad past every limit, as in a scene that is blowing up
    game.players[0].write_joint_state_to_sim(far, torch.zeros_like(far), env_ids=torch.tensor([5], device=DEVICE))
    env.sim.forward()
    out = game.after_step()
    w = game.reward_w
    assert out['terms']['joint_limit'][5, 0].item() == pytest.approx(-w['scale'] * w['joint_limit'] * gm.JOINT_LIMIT_CAP)
    assert out['terms']['joint_limit'][4, 0] > -0.1 * w['scale'] * w['joint_limit'] * gm.JOINT_LIMIT_CAP
    env.reset()


def test_assist_pulls_only_the_fallen(solo):
    env, game = solo
    game.spawn_share = {'lying': 0.5}
    env.reset()
    game.spawn_share = {}
    down = game.down()[:, 0]
    assert down.any() and (~down).any()
    game.assist(0.5)
    pull = game.players[0].data.body_external_force[:, game.torso_body, 2]
    assert (pull[~down] == 0).all() and torch.allclose(pull[down], torch.full_like(pull[down], 0.5 * game.weight), rtol=1e-3)
    game.assist(0.0)
    assert (game.players[0].data.body_external_force == 0).all()


def test_a_conceded_goal_costs_its_weight(solo):
    env, game = solo
    env.reset()
    game.side[:8], game.side[8:] = 1.0, -1.0
    stand(game, xy=(-2.0, 1.0))
    ball(game, (sc.PITCH[0] / 2 + 0.2, 0.0, sc.BALL_RADIUS))
    game.refresh()
    kept = dict(game.reward_w)
    game.reward_w = {**kept, 'goal': 600.0, 'concede': 400.0}
    try:
        out = game.after_step()
    finally:
        game.reward_w = kept
    assert torch.allclose(out['terms']['goal'][:8], torch.full((8, 1), 60.0, device=DEVICE)), 'the scorer'
    assert torch.allclose(out['terms']['goal'][8:], torch.full((8, 1), -40.0, device=DEVICE)), 'the one whose goal it went into'


def lie(game, player=0, xy=(0.0, 0.0), height=0.2):
    """Every scene's `player` with its pelvis at `height`: off its feet."""
    n = game.num_envs
    entity = game.players[player]
    pos = torch.tensor([xy[0], xy[1], height], device=DEVICE).expand(n, 3)
    game.set_player(player, None, pos, yaw_quat(torch.zeros(n, device=DEVICE)), entity.data.default_joint_pos,
                    torch.zeros(n, 6, device=DEVICE), torch.zeros(n, mo.JOINTS, device=DEVICE))


def test_time_off_its_feet_costs_a_player_only_after_the_grace(solo):
    """`floor`: a fall that is followed by a prompt get-up is free; lying about, sitting or kneeling is not."""
    env, game = solo
    env.reset()
    assert gm.REWARD_DEFAULTS['floor'] == 0.0 and gm.REWARD_DEFAULTS['floor_grace'] == 2.0
    kept = dict(game.reward_w)
    grace = 5                                                       # steps
    game.reward_w = {**kept, 'floor': 1.5, 'floor_grace': grace * float(env.step_dt)}

    def costs(steps, **kwargs):
        return torch.stack([game.after_step(**kwargs)['terms']['floor'][:, 0] for _ in range(steps)])       # (steps, N)

    try:
        ball(game, (3.0, 3.0, sc.BALL_RADIUS))
        stand(game)
        game.refresh()
        assert (costs(3) == 0).all(), 'on its feet'
        lie(game)
        game.refresh()
        down = costs(grace + 3)
        assert (down[:grace] == 0).all(), 'the grace: time enough to get up'
        assert torch.allclose(down[grace:], torch.full_like(down[grace:], -0.15)), 'then every step costs scale * floor'
        lie(game, height=0.55)                                      # kneeling: above the height of "down", below standing
        game.refresh()
        assert torch.allclose(costs(2), torch.full((2, game.num_envs), -0.15, device=DEVICE)), 'kneeling is not standing'
        stand(game)
        game.refresh()
        assert (costs(1) == 0).all()
        lie(game)
        game.refresh()
        assert (costs(grace) == 0).all(), 'a new fall has its own grace'
        restarted = torch.zeros(game.num_envs, dtype=torch.bool, device=DEVICE)
        restarted[:4] = True
        again = game.after_step(restarted=restarted)['terms']['floor'][:, 0]
        assert (again[:4] == 0).all() and torch.allclose(again[4:], torch.full_like(again[4:], -0.15))
        assert (costs(grace)[:, :4] == 0).all(), 'a new match starts the count anew, lying start or not'
    finally:
        game.reward_w = kept


def test_per_player_pays_the_chaser_and_the_one_who_last_had_the_ball(four):
    """`per_player: 1`: going to the ball pays the team's closest player alone, for its own speed, and the ball's
    speed to the goal pays the player that last had the ball at its feet. 0 pays both to the whole team."""
    env, game = four
    env.reset()
    assert gm.REWARD_DEFAULTS['per_player'] == 0.0
    kept = dict(game.reward_w)
    s = float(game.side[0, 0])                                      # +1: the home team attacks the goal at +x
    assert float(game.side[0, 1]) == s and float(game.side[0, 2]) == -s

    def place(ball_xy, ball_vx):
        stand(game, 0, (0.0, 0.0), velocity=(s * 1.0, 0.0, 0.0))    # runs at the attacked goal at 1 m/s
        stand(game, 1, (-s * 3.0, 0.0))                             # its team mate, behind it
        stand(game, 2, (s * 5.0, 3.0))
        stand(game, 3, (s * 5.0, -3.0))
        ball(game, (s * ball_xy[0], ball_xy[1], sc.BALL_RADIUS), (s * ball_vx, 0.0, 0.0))
        game.refresh()

    def paid(name, per_player):
        game.reward_w = {**kept, 'to_ball': 1.0, 'ball_to_goal': 1.0, 'face_ball': 0.0, 'per_player': per_player}
        return game.after_step()['terms'][name][0]                 # the first scene's four players

    try:
        place((0.4, 0.0), 2.0)                                      # at player 0's feet, rolling at the attacked goal
        chase = paid('to_ball', 0.0)
        assert torch.allclose(chase[:2], torch.full((2,), 0.1, device=DEVICE), atol=1e-3), 'team: both, for the closest'
        chase = paid('to_ball', 1.0)
        assert abs(float(chase[0]) - 0.1) < 1e-3 and float(chase[1]) == 0.0, 'player: the closest alone'
        assert abs(float(paid('to_ball', 0.5)[1]) - 0.05) < 1e-3, 'in between it is a blend'
        rolled = paid('ball_to_goal', 1.0)
        assert abs(float(rolled[0]) - 0.2) < 1e-3 and (rolled[1:] == 0).all(), 'the one at whose feet it is'
        place((3.0, 0.0), 2.0)                                      # it has rolled on, out of everybody's reach
        rolled = paid('ball_to_goal', 1.0)
        assert abs(float(rolled[0]) - 0.2) < 1e-3 and (rolled[1:] == 0).all(), 'still the last one who had it'
        assert torch.allclose(paid('ball_to_goal', 0.0)[:2], torch.full((2,), 0.2, device=DEVICE), atol=1e-3)
        assert abs(float(paid('ball_to_goal', 0.5)[1]) - 0.1) < 1e-3
        place((5.0, 2.6), 2.0)                                      # at an opponent's feet, still rolling at its own goal
        rolled = paid('ball_to_goal', 1.0)
        assert (rolled == 0).all(), 'an opponent had it last: no home player earned this, and it is not to his goal'
        ball(game, (s * (sc.PITCH[0] / 2 + 0.3), 0.0, sc.BALL_RADIUS))
        game.refresh()
        assert game.after_step()['goals'][0, 0], 'a goal: the ball is put back'
        place((3.0, 0.0), 2.0)
        assert (paid('ball_to_goal', 1.0) == 0).all(), 'nobody has had the new ball yet'
    finally:
        game.reward_w = kept


def test_all_chase_pays_every_player_for_its_own_run_to_the_ball(four):
    """`all_chase: 1` with `per_player: 1`: every player is paid for its own speed to the ball, not the team's closest alone:
    the drills' pay in a crowd (22 Dec 2026). By default nothing changes."""
    env, game = four
    env.reset()
    assert gm.REWARD_DEFAULTS['all_chase'] == 0.0
    kept = dict(game.reward_w)
    stand(game, 0, (-1.0, 0.0), velocity=(1.0, 0.0, 0.0))           # the closest of its team, at 1 m/s to the ball
    stand(game, 1, (-4.0, 0.0), velocity=(2.0, 0.0, 0.0))           # its team mate, farther and faster
    stand(game, 2, (3.0, 0.0), velocity=(1.0, 0.0, 0.0))            # an opponent running away from it
    stand(game, 3, (5.0, 0.0))
    ball(game, (0.0, 0.0, sc.BALL_RADIUS))
    game.refresh()

    def paid(**weights):
        game.reward_w = {**kept, 'to_ball': 1.0, 'face_ball': 0.0, 'per_player': 1.0, **weights}
        return game.after_step()['terms']['to_ball'][0]

    try:
        assert torch.allclose(paid(), torch.tensor([0.1, 0.0, -0.1, 0.0], device=DEVICE), atol=2e-3), 'the closest of each team'
        assert torch.allclose(paid(all_chase=1.0), torch.tensor([0.1, 0.2, -0.1, 0.0], device=DEVICE), atol=2e-3), 'each its own'
    finally:
        game.reward_w = kept


def test_a_ball_rolling_at_ones_own_goal_costs_its_weight(four):
    """Denys, 14 Dec: with `ball_to_goal` alone a ball rolling at a team's own goal costs it nothing until it is in,
    so winning it back or standing in its way earns nothing. `ball_to_own_goal`: what a metre a second of the ball
    at the goal a team defends costs every player of it; with the same weight as `ball_to_goal` what one team is
    paid the other pays. Without it nothing changes."""
    env, game = four
    env.reset()
    assert gm.REWARD_DEFAULTS['ball_to_own_goal'] == 0.0
    kept = dict(game.reward_w)
    s = float(game.side[0, 0])                                      # +1: the home team attacks the goal at +x
    for player, xy in enumerate(((-s * 4.0, 2.0), (-s * 4.0, -2.0), (s * 4.0, 2.0), (s * 4.0, -2.0))):
        stand(game, player, xy)

    def paid(weight, ball_vx):
        ball(game, (0.0, 0.0, sc.BALL_RADIUS), (s * ball_vx, 0.0, 0.0))
        game.refresh()
        game.reward_w = {**kept, 'ball_to_goal': 1.0, 'ball_to_own_goal': weight, 'per_player': 0.0}
        try:
            return game.after_step()['terms']['ball_to_goal'][0]
        finally:
            game.reward_w = kept

    home_attacks = paid(1.0, 2.0)                                   # the ball rolls at the away goal at 2 m/s
    assert torch.allclose(home_attacks, torch.tensor([0.2, 0.2, -0.2, -0.2], device=DEVICE), atol=1e-3), home_attacks
    assert abs(float(home_attacks.sum())) < 1e-3, 'what one team is paid the other pays'
    assert torch.allclose(paid(1.0, -2.0), torch.tensor([-0.2, -0.2, 0.2, 0.2], device=DEVICE), atol=1e-3)
    assert torch.allclose(paid(0.5, 2.0), torch.tensor([0.2, 0.2, -0.1, -0.1], device=DEVICE), atol=1e-3)
    assert torch.allclose(paid(0.0, 2.0), torch.tensor([0.2, 0.2, 0.0, 0.0], device=DEVICE), atol=1e-3), 'as it was'
    fast = paid(1.0, 4 * gm.BALL_SPEED_CAP)
    assert torch.allclose(fast[2:], torch.full((2,), -0.1 * gm.BALL_SPEED_CAP, device=DEVICE), rtol=1e-3), 'capped as the pay is'


def test_covering_pays_the_teams_far_player_for_standing_between_the_ball_and_its_goal(four, solo):
    """15 Dec: with the base controller on both sides, a team whose player farther from the ball goes halfway to its
    own goal instead of joining the chase wins 54.5% of the goals and falls a third less often; nothing in the reward
    pays for it (`to_ball` and `face` are for the closest player). `cover`: paid a step for the team's player
    farthest from the ball, by how near it stands to the point halfway between the ball and the goal the team
    defends: all of it there, nothing COVER_RANGE away, times how upright it is. To the whole team, or under
    `per_player` to that player alone. A team of one is paid nothing."""
    env, game = four
    env.reset()
    assert gm.REWARD_DEFAULTS['cover'] == 0.0 and gm.COVER_RANGE == 3.0
    kept = dict(game.reward_w)
    s = float(game.side[0, 0])                                      # +1: the home team attacks the goal at +x
    half = sc.PITCH[0] / 2
    spot = (s * (3.0 - half) / 2, 0.0)                              # halfway from the ball at (3 s, 0) to the home goal

    def paid(far_xy, per_player=0.0, weight=1.0, lying=False):
        stand(game, 0, (s * 2.0, 0.0))                              # the home player at the ball
        (lie if lying else stand)(game, 1, far_xy)                  # its team mate
        stand(game, 2, (s * 4.0, 0.5))                              # the opponent at the ball
        stand(game, 3, (s * (3.0 + half) / 2, 1.5))                 # the other one, 1.5 m off its own spot
        ball(game, (s * 3.0, 0.0, sc.BALL_RADIUS))
        game.refresh()
        game.reward_w = {**kept, 'cover': weight, 'per_player': per_player}
        try:
            return game.after_step()['terms']['cover'][0]
        finally:
            game.reward_w = kept

    assert (paid(spot, weight=0.0) == 0).all(), 'nothing by default'
    assert torch.allclose(paid(spot), torch.tensor([0.1, 0.1, 0.05, 0.05], device=DEVICE), atol=2e-3), 'the whole team'
    assert torch.allclose(paid(spot, per_player=1.0), torch.tensor([0.0, 0.1, 0.0, 0.05], device=DEVICE), atol=2e-3), 'the far player alone'
    assert torch.allclose(paid(spot, per_player=0.5)[:2], torch.tensor([0.05, 0.1], device=DEVICE), atol=2e-3), 'a blend'
    assert abs(float(paid((spot[0], 1.5))[0]) - 0.05) < 2e-3, 'half of it half the range away'
    assert float(paid((spot[0], gm.COVER_RANGE + 0.2))[0]) == 0.0, 'nothing COVER_RANGE away'
    assert float(paid(spot, lying=True)[0]) < 0.01, 'nor for lying there'

    env, game = solo
    env.reset()
    kept = dict(game.reward_w)
    s = float(game.side[0, 0])
    stand(game, 0, (s * (3.0 - half) / 2, 0.0))
    ball(game, (s * 3.0, 0.0, sc.BALL_RADIUS))
    game.refresh()
    game.reward_w = {**kept, 'cover': 1.0}
    try:
        assert (game.after_step()['terms']['cover'] == 0).all(), 'a team of one has nobody to cover for'
    finally:
        game.reward_w = kept


def test_cover_min_keeps_the_covering_place_at_least_that_far_goal_side_of_the_ball(four):
    """18 Dec: halfway to the own goal is 2-4 m from a ball in midfield, and the team mates of the network fitted to
    that place both run at the ball a quarter of the time. `cover_min` (m; not a term of its own): the place `cover`
    pays for is at least that far from the ball towards the goal the team defends, and never behind that goal: a
    ball closer to the goal than `cover_min` puts the place in the goal mouth. 0: halfway, as it was."""
    env, game = four
    env.reset()
    kept = dict(game.reward_w)
    s = float(game.side[0, 0])                                      # +1: the home team attacks the goal at +x
    half = sc.PITCH[0] / 2                                          # the ball at (3 s, 0) is 3 + half from the home goal

    def paid(far_x, cover_min):
        stand(game, 0, (s * 2.0, 0.0))                              # the home player at the ball
        stand(game, 1, (s * far_x, 0.0))                            # its team mate
        stand(game, 2, (s * 4.0, 0.5))
        stand(game, 3, (s * (3.0 + half) / 2, 1.5))
        ball(game, (s * 3.0, 0.0, sc.BALL_RADIUS))
        game.refresh()
        game.reward_w = {**kept, 'cover': 1.0, 'cover_min': cover_min}
        try:
            return float(game.after_step()['terms']['cover'][0, 0])
        finally:
            game.reward_w = kept

    halfway = (3.0 - half) / 2
    assert abs(paid(halfway, 0.0) - 0.1) < 2e-3, 'halfway, as it was'
    assert abs(paid(3.0 - 6.0, 6.0) - 0.1) < 2e-3, 'all of it 6 m goal-side of the ball'
    assert abs(paid(halfway, 6.0) - 0.1 * (1.0 - (6.0 - (3.0 + half) / 2) / gm.COVER_RANGE)) < 2e-3, 'the halfway spot is off the place now'
    assert abs(paid(halfway, 4.0) - 0.1) < 2e-3, 'halfway where that is the farther of the two'
    assert abs(paid(-half, 20.0) - 0.1) < 3e-3, 'never behind the goal: in its mouth'
    assert gm.REWARD_DEFAULTS.get('cover_min') == 0.0


def test_all_players_are_read_at_once_and_as_mjlab_reads_each(four):
    """The game reads every player's state with one gather per quantity (an env step is mostly the cost of
    launching small operations, and reading player by player launches four times as many). What it reads is
    what mjlab's own data of each player gives."""
    from mjlab.utils.lab_api.math import quat_apply_inverse
    env, game = four
    env.reset()
    env.episode_length_buf[:] = 0
    generator = torch.Generator(device=DEVICE).manual_seed(3)
    for _ in range(20):                                                          # moving, some of them falling
        game.step(2.0 * torch.rand(env.num_envs, game.num_players * mo.JOINTS, generator=generator, device=DEVICE) - 1.0)
    each = lambda read: torch.stack([read(player.data) for player in game.players], dim=1)
    assert torch.equal(game.root_position(), each(lambda d: d.root_link_pos_w))
    assert torch.equal(game.root_quat(), each(lambda d: d.root_link_quat_w))
    assert torch.equal(game.root_velocity(), each(lambda d: d.root_link_lin_vel_w))
    assert torch.equal(game.root_angular_velocity(), each(lambda d: d.root_link_ang_vel_w))
    assert torch.equal(game.joint_position(), each(lambda d: d.joint_pos))
    assert torch.equal(game.joint_velocity(), each(lambda d: d.joint_vel))
    assert game.root_velocity().abs().max() > 0.1 and game.joint_velocity().abs().max() > 0.1
    frames = each(lambda d: mo.amp_frame(d.root_link_pos_w, d.root_link_quat_w, d.root_link_lin_vel_w, d.root_link_ang_vel_w,
                                         d.joint_pos, d.joint_vel, d.body_link_pos_w[:, game.key_bodies]))
    assert torch.allclose(game.amp_frames(), frames, atol=1e-6)
    privileged = each(lambda d: torch.cat([quat_apply_inverse(d.root_link_quat_w, d.root_link_lin_vel_w), d.root_link_pos_w[:, 2:3]], dim=-1))
    assert torch.allclose(game.privileged(), privileged, atol=1e-6)


def test_the_players_proprioception_is_one_mjlab_group_laid_out_player_by_player(four):
    """mjlab works out one observation group for all the players: five terms, not five a player (an env step is
    mostly the cost of launching small operations). `env_cfg.proprio` lays it out as the policy was trained on:
    (N, P, 465), for each player each term's last five steps, oldest first; a scene that started anew has its
    first frame in all five."""
    env, game = four
    n, p, h = env.num_envs, game.num_players, ec.HISTORY

    def frame():                                 # five terms of (N, P, d), from mjlab's own data of each player
        rows = [[d.root_link_ang_vel_b, d.projected_gravity_b, d.joint_pos - d.default_joint_pos, d.joint_vel - d.default_joint_vel,
                 env.action_manager.get_term(name).raw_action] for name, d in ((name, player.data) for name, player in zip(game.names, game.players))]
        return [torch.stack([row[term] for row in rows], dim=1) for term in range(5)]

    groups, _ = env.reset()
    assert set(groups) == {'players'} and groups['players'].shape == (n, p * ec.PROPRIO_DIM)
    env.episode_length_buf[:] = 0
    env.episode_length_buf[:8] = int(env.max_episode_length) - 4                 # these scenes end during the test
    history = [term[:, :, None].repeat(1, 1, h, 1) for term in frame()]
    expected = lambda: torch.cat([term.reshape(n, p, -1) for term in history], dim=-1)
    assert torch.allclose(ec.proprio(groups, p), expected(), atol=1e-6)
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    restarts = 0
    for _ in range(12):
        groups, out = game.step(2.0 * torch.rand(n, p * mo.JOINTS, generator=generator, device=DEVICE) - 1.0)
        fresh = out['restarted'][:, None, None, None]
        history = [torch.where(fresh, term[:, :, None].expand(n, p, h, term.shape[-1]), torch.cat([old[:, :, 1:], term[:, :, None]], dim=2))
                   for old, term in zip(history, frame())]
        restarts += int(out['restarted'].sum())
        assert torch.allclose(ec.proprio(groups, p), expected(), atol=1e-6)
    assert 0 < restarts < n and ec.proprio(groups, p).shape == (n, p, ec.PROPRIO_DIM)


def test_the_compiled_game_gives_what_the_plain_one_gives(four):
    """`game.compile()` has torch.compile fuse the small operations of the game's reading and reward code (an env step
    is mostly the cost of launching them). From the same state it must give what the plain code gives, step after
    step: observations, the reward's terms, goals, and what the step leaves in the game and in the simulation."""
    env, game = four
    n, p = env.num_envs, game.num_players
    names = ('observe', 'privileged', 'amp_frames', 'after_step')
    plain = {name: getattr(game, name) for name in names}
    data = env.sim.data

    def state():
        return ({k: v.clone() for k, v in vars(game).items() if isinstance(v, torch.Tensor)}, game.rng.get_state(),
                data.qpos.clone(), data.qvel.clone())

    def put(kept):
        tensors, rng, qpos, qvel = kept
        for k, v in tensors.items():
            setattr(game, k, v.clone())
        game.rng.set_state(rng)
        data.qpos[:], data.qvel[:] = qpos, qvel

    def same(a, b, what):
        if a.dtype == torch.bool or not a.is_floating_point():
            assert torch.equal(a, b), what
        else:
            assert torch.allclose(a, b, atol=1e-4, rtol=1e-5), (what, float((a - b).abs().max()))

    env.reset()
    game.compile()
    try:
        assert game.compiled == names and all(getattr(game, name) is not plain[name] for name in names)
        generator = torch.Generator(device=DEVICE).manual_seed(7)
        goals = outs = restarts = 0
        for step in range(24):
            env.episode_length_buf[:4] = int(env.max_episode_length) - 1 if step == 9 else env.episode_length_buf[:4]
            _, _, terminated, time_outs, _ = env.step(2.0 * torch.rand(n, p * mo.JOINTS, generator=generator, device=DEVICE) - 1.0)
            game._ball_written[:] = False
            if step in (5, 15):                  # a goal in half of the scenes, a ball out of the pitch in a few
                where = torch.tensor([game.pitch[0] / 2 + 0.2, 0.0, sc.BALL_RADIUS], device=DEVICE).expand(n // 2, 3)
                game.set_ball(torch.arange(n // 2, device=DEVICE), where, torch.zeros(n // 2, 3, device=DEVICE))
                far = torch.tensor([0.0, 30.0, 0.3], device=DEVICE).expand(4, 3)
                game.set_ball(torch.arange(n - 4, n, device=DEVICE), far, torch.zeros(4, 3, device=DEVICE))
            restarted = terminated | time_outs
            before = state()
            for name in names[:3]:
                same(getattr(game, name)(), plain[name](), name)
            put(before)
            got = game.after_step(restarted=restarted, broken=terminated)
            left = state()
            put(before)
            want = plain['after_step'](restarted=restarted, broken=terminated)
            for key in ('reward', 'goals', 'down', 'restarted', 'broken', 'ball_out'):
                same(got[key], want[key], key)
            assert set(got['terms']) == set(want['terms'])
            for term in want['terms']:
                same(got['terms'][term], want['terms'][term], term)
            now = state()
            assert set(left[0]) == set(now[0])
            for k in now[0]:
                same(left[0][k], now[0][k], k)
            same(left[2], now[2], 'qpos'), same(left[3], now[3], 'qvel')
            assert torch.equal(left[1], now[1]), 'the random numbers drawn'
            goals, outs, restarts = goals + int(want['goals'].sum()), outs + int(want['ball_out'].sum()), restarts + int(restarted.sum())
        assert goals >= n // 2 and outs >= 4 and restarts >= 4, (goals, outs, restarts)
    finally:
        game.compile(False)
    assert game.compiled == () and all(getattr(game, name) == plain[name] for name in names)


def test_holding_the_controls_gives_every_physics_step_the_controls_it_had(four):
    """The motors' targets do not change within an env step, and with MuJoCo's own position motors the control is the
    target. `game.hold_controls()` has mjlab write them on the first of an env step's physics steps only (it
    otherwise writes the same values four times). Every physics step must see the controls it saw before, also in
    the step after scenes started anew."""
    env, game = four
    n, p = env.num_envs, game.num_players
    sim, scene = env.sim, env.scene
    seen, writes = [], [0]
    step, write = sim.step, scene.write_data_to_sim

    def watched_step():
        seen.append(sim.data.ctrl.clone())
        step()

    def counted_write(*scenes, **named):          # mjlab from 1.6.2 on names the scenes that a reset writes
        writes[0] += 1
        write(*scenes, **named)

    def play():
        seen.clear()
        writes[0] = 0
        env.reset()
        env.episode_length_buf[:8] = int(env.max_episode_length) - 3             # these scenes start anew on the way
        generator = torch.Generator(device=DEVICE).manual_seed(13)
        restarts = 0
        for _ in range(5):
            _, out = game.step(2.0 * torch.rand(n, p * mo.JOINTS, generator=generator, device=DEVICE) - 1.0)
            restarts += int(out['restarted'].sum())
        return [c.clone() for c in seen], writes[0], restarts

    sim.step, scene.write_data_to_sim = watched_step, counted_write
    try:
        plain, plain_writes, restarts = play()
        release = game.hold_controls()
        try:
            held, held_writes, _ = play()
        finally:
            release()
        again, again_writes, _ = play()
    finally:
        sim.step, scene.write_data_to_sim = step, write
    decimation = env.cfg.decimation
    assert restarts >= 8 and len(plain) == len(held) == 5 * decimation and decimation == 4
    for a, b, c in zip(plain, held, again):
        assert torch.equal(a, b) and torch.equal(a, c)
    assert not torch.equal(plain[0], plain[decimation]), 'the controls do change from env step to env step'
    assert plain_writes - held_writes == 5 * (decimation - 1), (plain_writes, held_writes)
    assert again_writes == plain_writes, 'released: mjlab writes every physics step again'



def test_ball_info_tells_who_is_nearer_the_ball_closing_on_it_and_facing_it(motion):
    """`ball_info: True` adds, after everything else of the game observation: for every other player (team mates
    first, as before) how much farther from the ball it is than the player itself (m, negative: it is nearer), how
    fast it closes on the ball (m/s) and how far it faces it (the cosine); then which team last had the ball (1 the
    player's own, -1 the other, 0 nobody since the ball was put down). What is before them does not change."""
    env, game = gm.build(16, 2, motion, device=DEVICE, randomize=False, noise=False, pushes=False, ball_info=True)
    try:
        assert gm.game_dim(4, ball_info=True) == gm.game_dim(4) + 3 * 3 + 1 and gm.game_dim(1, ball_info=True) == gm.game_dim(1)
        env.reset()
        game.side[:, :2], game.side[:, 2:] = 1.0, -1.0
        where = [(-2.0, 0.0), (1.0, 4.0), (4.0, 0.0), (1.0, -1.0)]         # the ball is at (1, 0): 3, 4, 3 and 1 m away
        yaws = [0.0, -math.pi / 2, 0.0, math.pi / 2]                       # facing it, facing it, back to it, facing it
        speeds = [(1.0, 0.0, 0.0), (0.0, -2.0, 0.0), (1.5, 0.0, 0.0), (0.5, 0.0, 0.0)]    # to it at 1, at 2, away at 1.5, across
        for player in range(4):
            stand(game, player, xy=where[player], yaw=yaws[player], velocity=speeds[player])
        ball(game, (1.0, 0.0, sc.BALL_RADIUS))
        game.last_touch[:8], game.last_touch[8:] = 3, -1
        game.refresh()
        seen = game.observe()
        assert seen.shape == (16, 4, gm.game_dim(4, ball_info=True))
        game.ball_info = False
        assert torch.equal(game.observe(), seen[..., :gm.game_dim(4)]), 'what was there is where it was'
        game.ball_info = True
        distance, closing, facing = [3.0, 4.0, 3.0, 1.0], [1.0, 2.0, -1.5, 0.0], [1.0, 1.0, -1.0, 1.0]
        others = torch.stack(game._others(), dim=1).tolist()
        for me in range(4):
            want = [value for other in others[me] for value in (distance[other] - distance[me], closing[other], facing[other])]
            got = seen[0, me, gm.game_dim(4):-1]
            assert torch.allclose(got, torch.tensor(want, device=DEVICE), atol=2e-3), (me, got.tolist(), want)
        assert seen[:8, :2, -1].eq(-1.0).all() and seen[:8, 2:, -1].eq(1.0).all(), 'player 3 is of the away team'
        assert seen[8:, :, -1].eq(0.0).all()
    finally:
        env.close()


def test_a_goal_pays_more_after_passes(motion):
    """Denys, 24 Dec: "a few passes then goal". `pass_goal`: what a goal pays on top for each pass before it, two at most. A
    pass: the ball goes PASS_LENGTH or more from one player to a team mate with no opponent at it between. Passing alone
    pays nothing, so nothing is won by kicking to and fro. With `pass_info` a player is told whether it was the last at the
    ball and how many passes its team has made."""
    env, game = gm.build(16, 2, motion, device=DEVICE, randomize=False, noise=False, pushes=False, pass_info=True)
    assert gm.REWARD_DEFAULTS['pass_goal'] == 0.0 and gm.game_dim(4, pass_info=True) == gm.game_dim(4) + 2
    env.reset()
    s = float(game.side[0, 0])
    game.reward_w = {**game.reward_w, 'scale': 1.0, 'goal': 5.0, 'pass_goal': 10.0}
    places = {0: (0.0, 0.0), 1: (s * 4.0, 2.0), 2: (-s * 4.0, -3.0), 3: (s * 1.0, -4.0)}       # 0, 1 at home; 2, 3 away

    def at(player, off=0.3):
        x, y = places[player]
        ball(game, (x + s * off, y, sc.BALL_RADIUS))
        game.refresh()
        return game.after_step()

    def score():
        ball(game, (s * (game.pitch[0] / 2 + 0.3), 0.0, sc.BALL_RADIUS))
        game.refresh()
        return game.after_step()['terms']['goal'][0].tolist()

    def fresh():
        game._place_ball(torch.arange(16, device=DEVICE), game.root_position()[..., :2])
        for player, xy in places.items():
            stand(game, player, xy)

    def told():
        return game.observe()[0, :, -2:].tolist()

    fresh()
    assert told() == [[0.0, 0.0]] * 4
    out = at(0)
    assert told() == [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    assert score() == [5.0, 5.0, 0.0, 0.0], 'alone'
    fresh(); at(0); out = at(1)
    assert (out['terms']['goal'] == 0).all(), 'a pass pays nothing by itself'
    assert told() == [[0.0, 0.5], [1.0, 0.5], [0.0, 0.0], [0.0, 0.0]]
    assert score() == [15.0, 15.0, 0.0, 0.0]
    fresh(); at(0); at(1); at(0)
    assert score() == [25.0, 25.0, 0.0, 0.0]
    fresh(); at(0); at(1); at(0); at(1); at(0)
    assert told()[0] == [1.0, 1.0]
    assert score() == [25.0, 25.0, 0.0, 0.0], 'two at most'
    fresh(); at(0); at(1); at(2)
    assert told() == [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], 'lost'
    at(0)
    assert score() == [5.0, 5.0, 0.0, 0.0], 'won back: from nothing'
    fresh(); at(0); at(1); at(2)
    assert score() == [5.0, 5.0, 0.0, 0.0], 'the opponent had it last'
    fresh(); stand(game, 1, (s * 1.0, 1.5)); at(0); stand(game, 1, places[1]); at(1)
    assert score() == [5.0, 5.0, 0.0, 0.0], 'a mate that ran along beside the kicker: PASS_LENGTH apart when the ball leaves, or no pass'
    fresh()
    game.reward_w['pass'] = 2.0                             # a pay for the pass itself: the first two of a move, nothing after
    fresh(); at(0)
    assert [at(player)['terms']['pass'][0].tolist() for player in (1, 0, 1)] == [[2.0, 2.0, 0.0, 0.0]] * 2 + [[0.0] * 4]
    assert (at(1)['terms']['pass'] == 0).all(), 'once a pass, not once a step at the ball'
    game.reward_w['pass'] = 0.0
    places[1] = (s * 1.5, 0.0)
    fresh(); at(0); at(1)
    assert score() == [5.0, 5.0, 0.0, 0.0], 'handed over, not passed'
    fresh()
    assert told() == [[0.0, 0.0]] * 4, 'a new ball'
    env.close()


def test_a_player_that_crowds_the_ball_of_its_mate_pays(four):
    """Denys, 24 Dec, on the passing drill: "they both are running to the ball". `crowd`: what a step within CROWD of the ball
    costs a player while a mate on its feet is nearer to it, all of it at the ball, nothing at CROWD. The player at the ball
    pays nothing, nor does one whose nearer mate lies on the floor; opponents do not matter."""
    env, game = four
    env.reset()
    assert gm.REWARD_DEFAULTS['crowd'] == 0.0
    kept = dict(game.reward_w)
    game.reward_w = {**kept, 'scale': 1.0, 'crowd': 2.0}

    def paid(second):
        stand(game, 0, (0.5, 0.0)); stand(game, 1, (-second, 0.0)); stand(game, 2, (0.0, 0.9)); stand(game, 3, (0.0, -6.0))
        ball(game, (0.0, 0.0, sc.BALL_RADIUS))
        game.refresh()
        return game.after_step()['terms']['crowd'][0].tolist()

    try:
        assert paid(1.0) == pytest.approx([0.0, -2.0 * (1.0 - 1.0 / gm.CROWD), 0.0, 0.0], abs=1e-3)
        assert paid(2.0) == pytest.approx([0.0, -2.0 * (1.0 - 2.0 / gm.CROWD), 0.0, 0.0], abs=1e-3)
        assert paid(gm.CROWD + 0.2) == [0.0] * 4
        game.spawn_share = {'lying': 1.0}
        env.reset()
        lying = game.root_position()[:, 0].clone()
        stand(game, 1, (float(lying[0, 0]) + 1.5, float(lying[0, 1]))); stand(game, 2, (0.0, 6.0)); stand(game, 3, (0.0, -6.0))
        game.set_ball(None, torch.cat([lying[:1, :2] + 0.3, torch.full((1, 1), sc.BALL_RADIUS, device=DEVICE)], dim=-1).expand(64, 3), torch.zeros(64, 3, device=DEVICE))
        game.refresh()
        assert game.after_step()['terms']['crowd'][0, 1] == 0.0, 'its mate is down: somebody has to go'
    finally:
        game.reward_w, game.spawn_share = kept, {}


def test_a_jump_at_a_ball_in_the_air_pays(solo):
    """Denys, 24 Dec, on the keeper drill: "encourage jumping". `jump`: what a metre of the LOWER foot's height above
    JUMP_FOOT pays a step, while the ball flies (above JUMP_BALL) within JUMP_RANGE of the player and its pelvis is
    at FEET_HEIGHT or above. Neither one raised leg nor a robot on its back with its legs up jumps."""
    env, game = solo
    env.reset()
    assert gm.REWARD_DEFAULTS['jump'] == 0.0
    game.reward_w['jump'] = 1.0
    n = game.num_envs
    entity = game.players[0]

    def paid(rise, ball_at=(1.0, 0.0, 0.9), quat=(1.0, 0.0, 0.0, 0.0), knee=None):
        joints = entity.data.default_joint_pos.clone()
        if knee is not None:
            joints[:, mo_names.index('left_knee_joint')] = knee
        pos = torch.tensor([0.0, 0.0, gm.STAND_HEIGHT + rise], device=DEVICE).expand(n, 3)
        game.set_player(0, None, pos, torch.tensor(quat, device=DEVICE).expand(n, 4), joints, torch.zeros(n, 6, device=DEVICE), torch.zeros(n, mo.JOINTS, device=DEVICE))
        ball(game, ball_at)
        game.refresh()
        return game.after_step()['terms']['jump']

    from rl_games.envs.mjlab_soccer.symmetry import JOINT_NAMES as mo_names
    try:
        assert (paid(0.0) == 0).all(), 'standing'
        low, high = paid(0.2), paid(0.3)
        assert (low > 0).all() and torch.allclose(high - low, torch.full_like(low, 0.1 * 0.1), atol=1e-3), 'a metre is a metre'
        assert (paid(3.0) <= 0.1 * gm.JUMP_CAP + 1e-6).all(), 'capped'
        assert (paid(0.3, ball_at=(1.0, 0.0, sc.BALL_RADIUS)) == 0).all(), 'a ball on the floor asks for no jump'
        assert (paid(0.3, ball_at=(gm.JUMP_RANGE + 0.5, 0.0, 0.9)) == 0).all(), 'nor does one far away'
        assert (paid(0.0, knee=1.8) == 0).all(), 'one leg raised'
        assert (paid(-0.5, quat=(0.7071, 0.0, -0.7071, 0.0)) == 0).all(), 'on its back'
    finally:
        game.reward_w['jump'] = 0.0


def test_a_shot_pays_the_balls_speed_at_the_goal_above_a_running_players(four, solo):
    """Denys, 21 Dec, on the 3v3 film: "cannot kick ball". `ball_to_goal` pays a metre the same whether the ball is
    pushed there or struck, and a player that runs through the ball collects it without risking its balance.
    `shot`: what a metre a second of the ball's speed at the attacked goal ABOVE `shot_speed` pays a step, to whom
    `ball_to_goal` pays (the team, or under `per_player` the one that last had the ball). A pushed ball pays nothing."""
    env, game = four
    env.reset()
    assert gm.REWARD_DEFAULTS['shot'] == 0.0 and gm.REWARD_DEFAULTS['shot_speed'] == 4.0
    kept = dict(game.reward_w)
    s = float(game.side[0, 0])                                      # +1: the home team attacks the goal at +x
    stand(game, 0, (0.0, 0.0))
    stand(game, 1, (-s * 3.0, 0.0))
    stand(game, 2, (s * 5.0, 3.0))
    stand(game, 3, (s * 5.0, -3.0))

    def paid(ball_vx, per_player=0.0, weight=1.0, ball_x=0.4, **more):
        ball(game, (s * ball_x, 0.0, sc.BALL_RADIUS), (s * ball_vx, 0.0, 0.0))
        game.refresh()
        game.reward_w = {**kept, 'shot': weight, 'per_player': per_player, **more}
        try:
            return game.after_step(**({'restarted': more_restarted} if more_restarted is not None else {}))['terms']['shot'][0]
        finally:
            game.reward_w = kept

    more_restarted = None
    assert (paid(7.0, weight=0.0) == 0).all(), 'off by default'
    struck = paid(7.0)                                              # at player 0's feet, struck at the attacked goal
    assert torch.allclose(struck, torch.tensor([0.3, 0.3, 0.0, 0.0], device=DEVICE), atol=1e-3), struck
    assert (paid(3.0) == 0).all(), 'a pushed ball: no faster than a player runs'
    assert (paid(-7.0)[:2] == 0).all(), 'at its own goal'
    assert torch.allclose(paid(-7.0)[2:], torch.full((2,), 0.3, device=DEVICE), atol=1e-3), 'the other team attacks that one'
    assert torch.allclose(paid(7.0, shot_speed=5.0)[:2], torch.full((2,), 0.2, device=DEVICE), atol=1e-3)
    alone = paid(7.0, per_player=1.0)
    assert abs(float(alone[0]) - 0.3) < 1e-3 and (alone[1:] == 0).all(), 'the one at whose feet it was'
    fast = paid(4 * gm.BALL_SPEED_CAP)
    assert torch.allclose(fast[:2], torch.full((2,), 0.1 * (gm.BALL_SPEED_CAP - 4.0), device=DEVICE), rtol=1e-3), 'capped as the pay is'
    more_restarted = torch.ones(game.num_envs, dtype=torch.bool, device=DEVICE)
    assert (paid(7.0) == 0).all(), 'a scene that started anew pays nothing'
    more_restarted = None

    env, game = solo
    env.reset()
    kept = dict(game.reward_w)
    s = float(game.side[0, 0])
    stand(game, 0, (0.0, 0.0))
    one = paid(6.0)
    assert one.shape == (1,) and abs(float(one[0]) - 0.2) < 1e-3, 'a drill: the one player'
