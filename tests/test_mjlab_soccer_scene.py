"""The G1 soccer scene on mjlab: a pitch, goals, a ball and the players (CPU: the compiled model only)."""
import numpy as np
import pytest

mjlab = pytest.importorskip('mjlab')
from importlib.metadata import version
if tuple(int(v) for v in version('mjlab').split('.')[:2]) < (1, 6):
    pytest.skip('the G1 soccer scene needs mjlab 1.6 or newer', allow_module_level=True)

import mujoco
from mjlab.scene import Scene

from rl_games.envs.mjlab_soccer import scene as sc


def compiled(team_size, **settings):
    model = Scene(sc.soccer_scene_cfg(1, team_size, **settings), device='cpu').compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def names(model, kind):
    return [mujoco.mj_id2name(model, kind, i) or '' for i in range({mujoco.mjtObj.mjOBJ_GEOM: model.ngeom, mujoco.mjtObj.mjOBJ_BODY: model.nbody}[kind])]


def ray(model, data, start, direction):
    geom = np.zeros(1, dtype=np.int32)
    distance = mujoco.mj_ray(model, data, np.array(start, dtype=float), np.array(direction, dtype=float), None, 1, -1, geom)
    return distance, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom[0])) if geom[0] >= 0 else None


def test_player_names():
    assert sc.player_names(0) == ('home_0',)
    assert sc.player_names(2) == ('home_0', 'home_1', 'away_0', 'away_1')
    with pytest.raises(ValueError, match='team_size'):
        sc.player_names(-1)


def test_solo_scene_has_one_g1_a_ball_and_a_pitch():
    model, data = compiled(0)
    assert model.nu == 29
    geoms = names(model, mujoco.mjtObj.mjOBJ_GEOM)
    ball = geoms.index('ball/ball_geom')
    assert model.geom_type[ball] == mujoco.mjtGeom.mjGEOM_SPHERE and model.geom_size[ball, 0] == pytest.approx(sc.BALL_RADIUS)
    assert model.body_mass[model.geom_bodyid[ball]] == pytest.approx(sc.BALL_MASS)
    half_x, half_y = sc.PITCH[0] / 2, sc.PITCH[1] / 2
    assert (half_x, half_y, sc.WALL_MARGIN) == (7.0, 5.0, 2.5)
    # from inside the pitch the first thing in the way is the field box, on the lines ...
    for start, direction, where in (((3, 4, 0.5), (1, 0, 0), half_x - 3), ((-3, 4, 0.5), (-1, 0, 0), half_x - 3),
                                    ((3, 0, 0.5), (0, 1, 0), half_y), ((3, 0, 0.5), (0, -1, 0), half_y)):
        distance, hit = ray(model, data, start, direction)
        assert distance == pytest.approx(where, abs=1e-6) and hit.startswith('box_'), (start, direction, distance, hit)
    # ... and from behind it the players' wall, WALL_MARGIN beyond the lines
    for start, direction in (((half_x + 0.5, 4, 0.5), (1, 0, 0)), ((-half_x - 0.5, 4, 0.5), (-1, 0, 0)),
                             ((3, half_y + 0.5, 0.5), (0, 1, 0)), ((3, -half_y - 0.5, 0.5), (0, -1, 0))):
        distance, hit = ray(model, data, start, direction)
        assert distance == pytest.approx(sc.WALL_MARGIN - 0.5, abs=1e-6) and hit.startswith('wall_'), (start, direction, distance, hit)
    assert sum(name.startswith('goal_') for name in geoms) == 6, 'two sides and a back for each goal'
    assert sum(name.startswith('box_') for name in geoms) == 8, 'two side lines; at each end the line on both sides of the goal and above it'


def test_2v2_scene_has_four_g1s_apart():
    model, data = compiled(2)
    assert model.nu == 4 * 29
    bodies = names(model, mujoco.mjtObj.mjOBJ_BODY)
    roots = [bodies.index(f'{player}/pelvis') for player in sc.player_names(2)]
    place = data.xpos[roots, :2]
    gaps = np.linalg.norm(place[:, None] - place[None], axis=-1) + 100 * np.eye(4)
    assert gaps.min() >= 2.0
    assert (place[:2, 0] < 0).all() and (place[2:, 0] > 0).all(), 'home on the -x half, away on the +x half'
    for contact in data.contact[:data.ncon]:
        owners = {bodies[model.body_rootid[model.geom_bodyid[g]]].split('/')[0] for g in (contact.geom1, contact.geom2)}
        assert len(owners - {'world', 'terrain', ''}) <= 1, f'two players touch at rest: {owners}'


def test_goal_mouth_is_open_and_the_goal_has_sides_and_a_back():
    model, data = compiled(0)
    line = sc.PITCH[0] / 2
    for sign in (1, -1):
        distance, hit = ray(model, data, (3 * sign, 0, 0.5), (sign, 0, 0))
        assert distance == pytest.approx(line + sc.GOAL_DEPTH - 3, abs=1e-6) and hit.startswith('goal_'), 'through the mouth to the goal\'s back'
        over, hit = ray(model, data, (3 * sign, 0, sc.GOAL[1] + 0.2), (sign, 0, 0))
        assert over == pytest.approx(line - 3, abs=1e-6) and hit.startswith('box_'), 'above the bar the field box is closed'
        wide, hit = ray(model, data, (3 * sign, sc.GOAL[0] / 2 + 0.7, 0.5), (sign, 0, 0))
        assert wide == pytest.approx(line - 3, abs=1e-6) and hit.startswith('box_'), 'and beside the goal'
        # across the goal, half way back: its sides close it
        along, hit = ray(model, data, (sign * (line + sc.GOAL_DEPTH / 2), 0.0, 0.5), (0, 1, 0))
        assert hit.startswith('goal_') and along == pytest.approx(sc.GOAL[0] / 2, abs=0.05)


def test_the_field_box_stops_the_ball_and_nothing_else():
    """As dm_control's field box: the ball cannot leave the field but through a goal mouth; players walk through
    it and are stopped by the walls further out (Denys, 13 Dec: "a wall which works only with ball")."""
    model, _ = compiled(2)
    geoms = names(model, mujoco.mjtObj.mjOBJ_GEOM)
    touch = lambda a, b: bool((model.geom_contype[a] & model.geom_conaffinity[b]) | (model.geom_contype[b] & model.geom_conaffinity[a]))
    box = [i for i, name in enumerate(geoms) if name.startswith('box_')]
    solid = [i for i, name in enumerate(geoms) if name.startswith(('wall_', 'goal_'))]
    players = [i for i, name in enumerate(geoms) if name.split('/')[0] in sc.player_names(2) and model.geom_contype[i]]
    ball = geoms.index('ball/ball_geom')
    floor = next(i for i, name in enumerate(geoms) if name.startswith('terrain'))
    assert len(box) == 8 and len(solid) == 10 and len(players) == 4 * 33
    assert all(touch(b, ball) for b in box) and not any(touch(b, p) for b in box for p in players)
    assert not any(touch(b, other) for b in box for other in solid + [floor])
    assert all(touch(s, ball) for s in solid) and all(touch(s, p) for s in solid for p in players), 'walls and goals stop everybody'
    assert all(touch(ball, p) for p in players) and touch(ball, floor) and all(touch(floor, p) for p in players)
    assert all(model.geom_size[b, 2] * 2 >= 2.0 for b in box if 'top' not in geoms[b]), 'the box is 2 m high or more'


def test_the_ball_slows_down():
    """A rolling ball loses 0.3 to 1 m/s every second (grass), and stops."""
    model, data = compiled(0)
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'ball/ball_joint')
    q, d = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    data.qpos[q:q + 2], data.qvel[d:d + 2] = (-4.0, 3.0), (3.0, 0.0)
    speeds = []
    for step in range(int(8.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        speeds.append(float(np.linalg.norm(data.qvel[d:d + 2])))
    per_second = int(1.0 / model.opt.timestep)
    slowing = speeds[per_second] - speeds[2 * per_second]
    assert 0.3 < slowing < 1.0, slowing
    assert speeds[-1] < 0.05 and abs(data.qpos[q]) < sc.PITCH[0] / 2, 'it stops on the pitch'


def test_every_scene_is_at_the_origin():
    cfg = sc.soccer_scene_cfg(16, 0)
    assert cfg.env_spacing == 0.0, 'the walls are part of the one model every scene shares: no scene may be offset from them'


def test_room_for_contacts_grows_with_the_players():
    solo, four = sc.sim_sizes(0), sc.sim_sizes(2)
    assert four['nconmax'] >= 4 * solo['nconmax'] and four['njmax'] >= 4 * solo['njmax']


def test_the_walls_and_nets_hold_the_ball():
    model, data = compiled(0)
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'ball/ball_joint')
    q, d = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    for start, velocity in (((3.0, 4.0), (12.0, 0.0)), ((3.0, 0.0), (12.0, 0.0)), ((3.0, 0.0), (0.0, -12.0))):
        mujoco.mj_resetData(model, data)
        data.qpos[q:q + 2], data.qvel[d:d + 2] = start, velocity
        for _ in range(400):
            mujoco.mj_step(model, data)
        x, y = data.qpos[q:q + 2]
        in_goal = abs(y) < sc.GOAL[0] / 2 and sc.PITCH[0] / 2 <= abs(x) < sc.PITCH[0] / 2 + sc.GOAL_DEPTH
        assert in_goal or (abs(x) < sc.PITCH[0] / 2 and abs(y) < sc.PITCH[1] / 2), (start, velocity, x, y)


def test_the_teams_wear_different_colours():
    """All four G1s in silver cannot be told apart in a video of a match: home is blue, away red; a player
    alone keeps the robot's own silver."""
    def shell(model, player):
        material = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f'{player}/silver')
        assert material >= 0, player
        return tuple(model.mat_rgba[material][:3])

    model, _ = compiled(2)
    home, away = shell(model, 'home_0'), shell(model, 'away_0')
    assert home == shell(model, 'home_1') == sc.TEAM_COLOURS['home'][:3] and away == shell(model, 'away_1') == sc.TEAM_COLOURS['away'][:3]
    assert home[2] > 2 * home[0] and away[0] > 2 * away[2], 'blue against red'
    solo, _ = compiled(0)
    assert shell(solo, 'home_0') == pytest.approx((0.7, 0.7, 0.7))


def test_each_goal_has_the_colour_of_the_team_that_defends_it():
    """Denys, 14 Dec: in a video of a match it must show whose goal is whose. Home defends the goal at -x, away
    the one at +x; a player alone has no team and the goals stay white."""
    def goal(model, tag):
        colours = {tuple(model.geom_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'goal_{tag}_{part}')])
                   for part in ('left', 'right', 'back')}
        assert len(colours) == 1, (tag, colours)
        return colours.pop()

    model, _ = compiled(2)
    assert goal(model, 'neg') == pytest.approx(sc.TEAM_COLOURS['home']) and goal(model, 'pos') == pytest.approx(sc.TEAM_COLOURS['away'])
    solo, _ = compiled(0)
    assert goal(solo, 'neg') == goal(solo, 'pos') == pytest.approx((0.95, 0.95, 0.95, 1.0))


def test_the_players_walls_can_stand_further_out():
    """A robot that is shown no pitch (the skills run) walks blind: its walls are moved out of its way."""
    model, data = compiled(0, wall_margin=60.0)
    half_x, half_y = sc.PITCH[0] / 2, sc.PITCH[1] / 2
    for start, direction in (((half_x + 0.5, 4, 0.5), (1, 0, 0)), ((3, -half_y - 0.5, 0.5), (0, -1, 0))):
        distance, hit = ray(model, data, start, direction)
        assert distance == pytest.approx(60.0 - 0.5, abs=1e-4) and hit.startswith('wall_'), (start, direction, distance, hit)
    with pytest.raises(ValueError, match='wall_margin'):
        sc.soccer_scene_cfg(1, 0, wall_margin=0.5)          # inside the goals
