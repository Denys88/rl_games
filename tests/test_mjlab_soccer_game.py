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
    for player in sc.player_names(2):
        group = cfg.observations[player]
        assert tuple(group.terms) == ('base_ang_vel', 'projected_gravity', 'joint_pos', 'joint_vel', 'actions')
        assert group.history_length == 5 and group.enable_corruption
    assert ec.PROPRIO_DIM == (3 + 3 + 29 + 29 + 29) * 5 == 465
    assert tuple(cfg.actions) == sc.player_names(2)
    assert set(cfg.terminations) == {'time_out', 'nan'} and not cfg.rewards and not cfg.commands
    assert cfg.episode_length_s == 30.0 and cfg.decimation == 4 and cfg.sim.mujoco.timestep == 0.005


def test_env_shapes(solo, four):
    for (env, game), players in ((solo, 1), (four, 4)):
        obs, _ = env.reset()
        assert set(obs) == set(sc.player_names(game.team_size))
        assert all(value.shape == (env.num_envs, ec.PROPRIO_DIM) for value in obs.values())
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
    assert (place[:, 0].abs() <= gm.SPAWN_HALF[0]).all() and (place[:, 1].abs() <= gm.SPAWN_HALF[1]).all() and (place[:, 2] > 0).all()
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
    speed = game.ball_velocity()[:, :2].norm(dim=-1)
    assert (speed > 1.0).all() and (speed < 2.5).all(), speed


def test_spawn_keeps_clearances(four):
    env, game = four
    game.spawn_share = {'lying': 0.3, 'get_up': 0.3}
    for _ in range(10):
        env.reset()
        place = torch.stack([p.data.root_link_pos_w[:, :2] for p in game.players], dim=1)          # (N, P, 2)
        gaps = (place[:, :, None] - place[:, None]).norm(dim=-1) + 100 * torch.eye(4, device=DEVICE)
        assert gaps.min() >= gm.PLAYER_CLEARANCE - 1e-3
        assert (place - game.ball_position()[:, None, :2]).norm(dim=-1).min() >= gm.BALL_CLEARANCE - 1e-3
        assert (place[..., 0].abs() <= gm.SPAWN_HALF[0] + 1e-3).all() and (place[..., 1].abs() <= gm.SPAWN_HALF[1] + 1e-3).all()
    game.spawn_share = {}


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
