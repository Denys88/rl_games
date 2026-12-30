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


def test_an_ankle_s_two_joints_are_limited_each_on_its_own():
    """mjlab after 1.6.2 also limits pitch and roll together, as the real G1's push rods do. The networks learned to
    walk and kick without that (11% fewer goals with it), so the scene leaves it out."""
    model = Scene(sc.soccer_scene_cfg(1, team_size=1), device='cpu').compile()
    assert model.ntendon == 0
    ankles = [model.joint(j) for j in range(model.njnt) if 'ankle' in model.joint(j).name]
    assert len(ankles) == 8 and all(joint.limited[0] for joint in ankles)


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


@pytest.mark.parametrize('settings, low, high', [({}, 0.8, 1.3), ({'ball_rolling_friction': 0.008}, 0.3, 0.7)])
def test_the_ball_slows_down(settings, low, high):
    """A rolling ball loses about 1 m/s every second, and stops. Until 17 Dec it lost 0.5 (rolling friction 0.008): at
    6 m/s it would have rolled 36 m on a pitch of 14 (viktor-claude, forum #374: "In kick lengths it is far shorter")."""
    model, data = compiled(0, **settings)
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'ball/ball_joint')
    q, d = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    data.qpos[q:q + 3], data.qvel[d:d + 2] = (-4.0, 3.0, sc.BALL_RADIUS), (3.0, 0.0)       # on the floor: the model's own start is in it
    speeds = []
    for step in range(int(8.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        speeds.append(float(np.linalg.norm(data.qvel[d:d + 2])))
    per_second = int(1.0 / model.opt.timestep)
    slowing = speeds[per_second] - speeds[2 * per_second]
    assert low < slowing < high, slowing
    assert speeds[-1] < 0.05 and abs(data.qpos[q]) < sc.PITCH[0] / 2, 'it stops on the pitch'


def ball_address(model):
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'ball/ball_joint')
    return model.jnt_qposadr[joint], model.jnt_dofadr[joint]


def rebound(model, data, height):
    """How high the ball's underside comes back after a drop from `height`, at the game's physics step."""
    q, _ = ball_address(model)
    model.opt.timestep = 0.005
    mujoco.mj_resetData(model, data)
    data.qpos[q:q + 3] = (0.0, 3.0, height + sc.BALL_RADIUS)
    low, back = np.inf, 0.0
    for _ in range(int(4.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        under = float(data.qpos[q + 2]) - sc.BALL_RADIUS
        if under < low:
            low, back = under, under
        back = max(back, under)
    return back


def test_the_ball_bounces():
    """Denys, 17 Dec: "Ball damping shouldn't be 1.0, either 0.3 or 0.2 - still more damped the the real ball but at
    least behaving more realistically". With MuJoCo's default contact (damping ratio 1) the ball came back 0.00 m from
    a 2 m drop. viktor-claude's test (forum #323, the same 5 ms step): 0.57 m at 0.3, and 0.2 is where the contact
    stops being resolved, so the default is 0.3 and `ball_bounce` moves it."""
    assert sc.BALL_BOUNCE == 0.3
    usual = rebound(*compiled(0), 2.0)
    assert 0.4 < usual < 0.8, usual
    assert rebound(*compiled(0, ball_bounce=1.0), 2.0) < 0.05, 'the old dead ball'
    assert rebound(*compiled(0, ball_bounce=0.2), 2.0) > usual + 0.2
    for wrong in (0.15, 1.2, 0.0):
        with pytest.raises(ValueError, match='ball_bounce'):
            sc.soccer_scene_cfg(1, 0, ball_bounce=wrong)
    for wrong in (0.0, -0.01, 0.2):
        with pytest.raises(ValueError, match='ball_rolling_friction'):
            sc.soccer_scene_cfg(1, 0, ball_rolling_friction=wrong)


def test_the_ball_s_own_contact_decides_every_touch():
    """The G1's feet have contact priority 1, so in MuJoCo a foot's contact settings (ratio 1) would replace the ball's:
    a kicked ball would be the dead one. The ball's priority is above every other geom's, as dm_control's ball's."""
    model, data = compiled(2)
    geoms = names(model, mujoco.mjtObj.mjOBJ_GEOM)
    ball = geoms.index('ball/ball_geom')
    assert model.geom_priority[ball] > max(model.geom_priority[i] for i in range(model.ngeom) if i != ball)
    assert tuple(model.geom_solref[ball]) == (0.02, sc.BALL_BOUNCE)
    q, d = ball_address(model)
    model.opt.timestep = 0.005
    gate = sc.PITCH[0] / 2 - 0.5
    data.qpos[q:q + 3], data.qvel[d:d + 3] = (gate - 2.0, 3.5, sc.BALL_RADIUS), (8.0, 0.0, 0.0)
    speed_in = speed_out = None
    for _ in range(int(1.5 / model.opt.timestep)):
        before = float(data.qpos[q])
        mujoco.mj_step(model, data)
        assert data.qpos[q] < sc.PITCH[0] / 2, 'the field box holds it'
        if before < gate <= data.qpos[q]:
            speed_in = float(data.qvel[d])
        if before >= gate > data.qpos[q]:
            speed_out = -float(data.qvel[d])
            break
    assert speed_in > 5.0 and 0.2 < speed_out / speed_in < 0.8, (speed_in, speed_out)      # twice the 10% of ratio 1, or more


def test_the_pitch_can_be_larger():
    """Denys, 17 Dec: "it looks a field should be slightly bigger"; "I'd not make it much bigger yet, it'll slow down
    training, but slightly bigger should make a game more diverse". `pitch`: (length, width) between the lines; the
    goals, the field box and the players' walls move with the lines, the goal mouth stays."""
    model, _ = compiled(2, pitch=(16.0, 11.0))
    geoms = names(model, mujoco.mjtObj.mjOBJ_GEOM)
    at = lambda name: model.geom_pos[geoms.index(name)]
    assert at('box_pos_x_left')[0] == pytest.approx(8.1) and at('box_neg_x_top')[0] == pytest.approx(-8.1)
    assert at('goal_pos_back')[0] == pytest.approx(8.0 + sc.GOAL_DEPTH + 0.02) and at('goal_neg_left')[0] == pytest.approx(-8.0 - sc.GOAL_DEPTH / 2)
    assert at('wall_pos_x')[0] == pytest.approx(8.0 + sc.WALL_MARGIN + 0.1) and at('wall_neg_y')[1] == pytest.approx(-5.5 - sc.WALL_MARGIN - 0.1)
    side = [i for i, name in enumerate(geoms) if name.startswith('box_') and '_y' in name]
    assert side and all(abs(model.geom_pos[i][1]) == pytest.approx(5.6) for i in side if abs(model.geom_pos[i][1]) > 1.0)
    usual, _ = compiled(2)
    assert usual.geom_pos[names(usual, mujoco.mjtObj.mjOBJ_GEOM).index('box_pos_x_left')][0] == pytest.approx(sc.PITCH[0] / 2 + 0.1)
    for wrong in ((9.0, 10.0), (14.0, 5.0), (14.0,), (14.0, 10.0, 2.0)):
        with pytest.raises(ValueError, match='pitch'):
            sc.soccer_scene_cfg(1, 2, pitch=wrong)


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
        data.qpos[q:q + 3], data.qvel[d:d + 2] = (*start, sc.BALL_RADIUS), velocity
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


def test_the_broadcast_scene_changes_looks_only():
    """The scene dressed for a video (grass with lines, nets, a patterned ball, lights) is the same machine: the
    same bodies and joints, and every geom that can touch anything is as it was."""
    plain, _ = compiled(2)
    dressed, _ = compiled(2, broadcast=True)
    for count in ('nbody', 'nq', 'nv', 'nu', 'njnt'):
        assert getattr(dressed, count) == getattr(plain, count), count
    assert np.array_equal(dressed.body_mass, plain.body_mass) and np.array_equal(dressed.body_inertia, plain.body_inertia)
    touching = lambda model: [i for i in range(model.ngeom) if model.geom_contype[i] or model.geom_conaffinity[i]]
    a, b = touching(plain), touching(dressed)
    geoms_a, geoms_b = names(plain, mujoco.mjtObj.mjOBJ_GEOM), names(dressed, mujoco.mjtObj.mjOBJ_GEOM)
    assert [geoms_a[i] for i in a] == [geoms_b[i] for i in b]
    for field in ('geom_type', 'geom_size', 'geom_pos', 'geom_quat', 'geom_friction', 'geom_contype', 'geom_conaffinity', 'geom_condim',
                  'geom_solref', 'geom_solimp', 'geom_margin', 'geom_gap', 'geom_priority'):
        assert np.array_equal(getattr(plain, field)[a], getattr(dressed, field)[b]), field
    assert [plain.body(plain.geom_bodyid[i]).name for i in a] == [dressed.body(dressed.geom_bodyid[i]).name for i in b]
    added = [name for name in geoms_b if name not in geoms_a]
    assert any(name.startswith('look_net') for name in added) and any(name.startswith('look_post') for name in added)
    assert 'look_grass' in added and dressed.ntex > plain.ntex and dressed.nlight > plain.nlight
    ball = mujoco.mj_name2id(dressed, mujoco.mjtObj.mjOBJ_GEOM, 'ball/ball_geom')
    assert dressed.geom_matid[ball] >= 0 and dressed.mat_texid[dressed.geom_matid[ball]].max() >= 0, 'the ball has a pattern: it shows that it rolls'


def test_the_players_walls_can_stand_further_out():
    """A robot that is shown no pitch (the skills run) walks blind: its walls are moved out of its way."""
    model, data = compiled(0, wall_margin=60.0)
    half_x, half_y = sc.PITCH[0] / 2, sc.PITCH[1] / 2
    for start, direction in (((half_x + 0.5, 4, 0.5), (1, 0, 0)), ((3, -half_y - 0.5, 0.5), (0, -1, 0))):
        distance, hit = ray(model, data, start, direction)
        assert distance == pytest.approx(60.0 - 0.5, abs=1e-4) and hit.startswith('wall_'), (start, direction, distance, hit)
    with pytest.raises(ValueError, match='wall_margin'):
        sc.soccer_scene_cfg(1, 0, wall_margin=0.5)          # inside the goals


def test_the_turf_without_grain_is_one_colour_inside_a_stripe():
    """A film that is compressed wants an even turf (Denys, 17 Dec: the grain "jitters"); the simulator's own picture keeps its grain."""
    import numpy as np
    from rl_games.envs.mjlab_soccer import looks
    half = (9.5, 7.5)
    even = looks.grass_texture(sc.PITCH, half, pixels_per_metre=32, grain=0.0)
    grainy = looks.grass_texture(sc.PITCH, half, pixels_per_metre=32)
    rows, columns = slice(int(32 * (half[1] + 0.3)), int(32 * (half[1] + 0.7))), slice(int(32 * (half[0] + 2.2)), int(32 * (half[0] + 2.8)))
    patch = even[rows, columns].reshape(-1, 3)                                   # 2.2 to 2.8 m right of the centre: one mown stripe, no line
    assert (patch == patch[0]).all(), 'without grain a stripe is one colour'
    assert grainy[rows, columns].reshape(-1, 3).std(axis=0).max() > 0.5, 'the grain is there unless it is taken out'
    assert (even[:, :even.shape[1] // 2] == even[:, ::-1][:, :even.shape[1] // 2]).all(), 'the same from either end'


def test_the_film_s_cameras_follow_the_pitch(tmp_path):
    """A film of a larger pitch (the `pitch` setting): the main camera swings as far towards its ends as on the
    usual one, the picture from above shows all of it, and a kept match remembers its pitch."""
    import numpy as np
    from rl_games.envs.mjlab_soccer import broadcast as bc

    def settled(director, ball):
        for _ in range(400):
            aim = director.aim(ball)
        return aim

    usual = settled(bc.Director(0.02), (20.0, 20.0))
    larger = settled(bc.Director(0.02, pitch=(16.0, 11.0)), (20.0, 20.0))
    assert usual[:2] == pytest.approx((3.5, 2.5), abs=1e-3)                       # 14 x 10: as before
    assert larger[:2] == pytest.approx((4.5, 3.0), abs=1e-3)                      # the same 3.5 m and 2.5 m short of the lines

    assert bc.pitch_camera().distance == pytest.approx(20.5)                      # 14 x 10: as before
    assert bc.pitch_camera((16.0, 11.0)).distance == pytest.approx(20.5 * 16.0 / 14.0)
    assert bc.pitch_camera((14.0, 12.0)).distance == pytest.approx(20.5 * 12.0 / 10.0)

    frames = [(np.zeros(3), (0.0, 0.0, 0.4), (0, 0), 0.02, 0, None)]
    bc.save_match(tmp_path / 'larger.npz', frames, [], ('A', 'B'), 1.0, '', 50, pitch=(16.0, 11.0))
    bc.save_match(tmp_path / 'usual.npz', frames, [], ('A', 'B'), 1.0, '', 50)
    assert bc.match_pitch(tmp_path / 'larger.npz') == (16.0, 11.0)
    assert bc.match_pitch(tmp_path / 'usual.npz') == (14.0, 10.0)
    old = dict(np.load(tmp_path / 'usual.npz'))                                   # a match kept before 18 Dec has no pitch in it
    del old['pitch']
    np.savez_compressed(tmp_path / 'old.npz', **old)
    assert bc.match_pitch(tmp_path / 'old.npz') == (14.0, 10.0)
    assert len(bc.load_match(tmp_path / 'larger.npz')) == 6                       # what the Blender scripts read stays as it was
