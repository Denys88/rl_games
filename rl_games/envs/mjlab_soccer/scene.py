"""The scene of G1 soccer: a pitch with two goals, a ball and the players.

Round the field, on its lines, stands the field box (as dm_control's): walls that stop the ball and nothing
else, open at the goal mouths. The players walk through it; what stops them is the wall `WALL_MARGIN` further out.

Every scene (mjlab's "env") is a world of its own on the GPU, but all of them share one model, so the walls
and goals stand at the same coordinates in each: the scenes are not spread over a grid (`env_spacing` 0).
The x axis runs from the home goal (-x) to the away goal (+x).
"""

import functools
import copy

import mujoco

from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import EntityCfg
from mjlab.scene import SceneCfg
from mjlab.terrains import TerrainEntityCfg

from rl_games.envs.mjlab_soccer import looks

PITCH = (14.0, 10.0)            # m, between the lines: length (x) and width (y); the `pitch` setting moves the lines
PITCH_MIN = (10.0, 6.0)         # a pitch is no smaller: the players' places at rest and the goal mouth are inside
GOAL = (2.6, 1.2)               # m: the mouth's width and height
GOAL_DEPTH = 1.0                # the goal's sides run this far back from the goal line, to its back
BALL_ROLLING_FRICTION = 0.016   # m: a rolling ball loses about 1 m/s every second (0.008 and 0.5 m/s until 17 Dec: a kick crossed the pitch)
WALL_MARGIN = 2.5               # m: the players' walls stand this far outside the lines (`wall_margin` moves them)
WALL_HEIGHT = 1.0
BOX_HEIGHT = 2.0                # the field box; a ball that gets over it is put back (BALL_OUT)
BOX_BIT = 1 << 7                # the contact bit the field box and the ball share (dm_control's choice of bit)
BALL_OUT = 0.5                  # m: a ball this far outside the lines, and not in a goal, has left the field
BALL_RADIUS = 0.11              # a size 5 ball
BALL_MASS = 0.43
BALL_BOUNCE = 0.3               # the ball's contact damping ratio (MuJoCo's default 1 does not bounce; dm_control's humanoid ball 0.4):
                                # 0.6 m back from a 2 m drop. Under 0.2 a 5 ms step no longer resolves the contact (forum #323)
BALL_REST = (2.0, 0.0)          # where the model has the ball before anything is placed
PLAYER_REST = {0: ((0.0, 0.0),), 1: ((-3.0, 0.0), (3.0, 0.0)), 2: ((-3.0, -1.5), (-3.0, 1.5), (3.0, -1.5), (3.0, 1.5)),
               3: ((-3.0, -2.5), (-4.5, 0.0), (-3.0, 2.5), (3.0, -2.5), (4.5, 0.0), (3.0, 2.5))}
TEAM_COLOURS = {'home': (0.2, 0.4, 0.95, 1.0), 'away': (0.95, 0.25, 0.2, 1.0)}     # the G1's silver shell and the team's own goal in a match; looks only
SOLO_CONTACTS, SOLO_CONSTRAINTS = 120, 400      # room for one G1 thrashing on the floor with the ball against it (measured: 209 constraints at most)


def player_names(team_size):
    """The players' entity names, home first. `team_size` 0 is the solo stage: one player, nobody else."""
    if team_size == 0:
        return ('home_0',)
    if team_size not in PLAYER_REST:
        raise ValueError(f'team_size is 0 (one player alone) or one of {sorted(k for k in PLAYER_REST if k)}; got {team_size!r}')
    return tuple(f'{side}_{i}' for side in ('home', 'away') for i in range(team_size))


def sim_sizes(team_size):
    """The room for contacts and constraints one scene needs."""
    players = len(player_names(team_size))
    extra = 0 if players == 1 else 40 * players             # players against each other
    return {"nconmax": SOLO_CONTACTS * players + extra, "njmax": SOLO_CONSTRAINTS * players + extra}      # a pile of four used 353


def _ball_spec(broadcast=False, bounce=BALL_BOUNCE, rolling=BALL_ROLLING_FRICTION):
    """The ball. Its priority is above the feet's 1, so its own friction and bounce hold in every touch."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name='ball')
    body.add_freejoint(name='ball_joint')
    body.add_geom(name='ball_geom', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(BALL_RADIUS, 0.0, 0.0), mass=BALL_MASS,
                  contype=1 | BOX_BIT, conaffinity=1, condim=6, priority=2, friction=(0.7, 0.005, rolling),
                  solref=(0.02, bounce), rgba=(1.0, 1.0, 1.0, 1.0))
    if broadcast:
        looks.dress_ball(spec)
    return spec


def _player_cfg(xy, colour=None, broadcast=None):
    """`broadcast`: dressed for a video (`looks`), in the colours of this team ('' for a player alone)."""
    cfg = get_g1_robot_cfg()
    make = cfg.spec_fn

    def moved():                # the rest state too: the model goes to the GPU from it, and players piled up
        spec = make()           # at the origin there make over a thousand contacts
        root = next(body for body in spec.bodies if body.parent == spec.worldbody and body.name)
        root.pos[:2] = xy
        for tendon in list(spec.tendons):       # the push-rod ankle's joint limit of pitch and roll, in mjlab after
            spec.delete(tendon)                 # 1.6.2: our networks learned to walk and kick without it
        if colour is not None:
            for material in spec.materials:
                if material.name == 'silver':
                    material.rgba = colour
        if broadcast is not None:
            looks.dress_player(spec, broadcast or None)
        return spec

    cfg.spec_fn = moved
    cfg.init_state = copy.deepcopy(cfg.init_state)
    cfg.init_state.pos = (xy[0], xy[1], cfg.init_state.pos[2])
    return cfg


def checked_pitch(pitch):
    """`pitch` as (length, width) in metres; ValueError for anything else or a pitch under `PITCH_MIN`."""
    size = tuple(float(side) for side in pitch) if isinstance(pitch, (tuple, list)) else ()
    if len(size) != 2 or size[0] < PITCH_MIN[0] or size[1] < PITCH_MIN[1]:
        raise ValueError(f'pitch is (length, width) in metres, at least {PITCH_MIN}; got {pitch!r}')
    return size


def _add_pitch(spec, wall_margin=WALL_MARGIN, teams=False, broadcast=False, pitch=PITCH):
    """The players' walls, the two goals (sides and back; solid for everybody) and the field box on the lines.
    `teams`: each goal has the colour of the team that defends it (home at -x, away at +x); white without."""
    half_x, half_y = pitch[0] / 2 + wall_margin, pitch[1] / 2 + wall_margin
    thick, net = 0.1, 0.02

    def box(name, pos, size, rgba, bit=1):
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba,
                                contype=bit, conaffinity=bit, condim=3)

    grey, white, glass = (0.55, 0.6, 0.65, 1.0), (0.95, 0.95, 0.95, 1.0), (0.85, 0.92, 1.0, 0.12)
    line_x, line_y = pitch[0] / 2, pitch[1] / 2
    beside = (GOAL[0] / 2, line_y + 2 * thick)              # the goal line from the goal's side to the corner
    for sign, tag, team in ((1, 'pos', 'away'), (-1, 'neg', 'home')):
        goal = TEAM_COLOURS[team] if teams else white
        box(f'wall_{tag}_x', (sign * (half_x + thick), 0.0, WALL_HEIGHT / 2), (thick, half_y + 2 * thick, WALL_HEIGHT / 2), grey)
        box(f'wall_{tag}_y', (0.0, sign * (half_y + thick), WALL_HEIGHT / 2), (half_x + 2 * thick, thick, WALL_HEIGHT / 2), grey)
        for side, name in ((1, 'left'), (-1, 'right')):
            box(f'goal_{tag}_{name}', (sign * (line_x + GOAL_DEPTH / 2), side * (GOAL[0] / 2 + net), GOAL[1] / 2),
                (GOAL_DEPTH / 2, net, GOAL[1] / 2), goal)
            box(f'box_{tag}_x_{name}', (sign * (line_x + thick), side * sum(beside) / 2, BOX_HEIGHT / 2),
                (thick, (beside[1] - beside[0]) / 2, BOX_HEIGHT / 2), glass, BOX_BIT)
        box(f'goal_{tag}_back', (sign * (line_x + GOAL_DEPTH + net), 0.0, GOAL[1] / 2), (net, GOAL[0] / 2 + 2 * net, GOAL[1] / 2), goal)
        box(f'box_{tag}_x_top', (sign * (line_x + thick), 0.0, (GOAL[1] + BOX_HEIGHT) / 2), (thick, GOAL[0] / 2, (BOX_HEIGHT - GOAL[1]) / 2),
            glass, BOX_BIT)                                 # above the bar
        box(f'box_{tag}_y', (0.0, sign * (line_y + thick), BOX_HEIGHT / 2), (line_x + 2 * thick, thick, BOX_HEIGHT / 2), glass, BOX_BIT)
    if broadcast:
        looks.dress_pitch(spec, pitch, GOAL, GOAL_DEPTH, wall_margin, teams)


def soccer_scene_cfg(num_envs, team_size, wall_margin=WALL_MARGIN, broadcast=False, ball_bounce=BALL_BOUNCE, pitch=PITCH,
                     ball_rolling_friction=BALL_ROLLING_FRICTION):
    """mjlab's scene config: the floor, the players (`player_names`), the ball, and the pitch. `wall_margin`: how far
    outside the lines the players' walls stand; far out for players that are shown no pitch and walk blind. `broadcast`:
    dressed for a video (`looks`: grass, lines, nets, lights), which changes nothing that can touch anything.
    `ball_bounce`: the ball's contact damping ratio, 0.2 (lively) to 1 (dead); `ball_rolling_friction`: MuJoCo's rolling
    friction of the ball in metres, which brakes it by 9.81 x this / (1.4 x its radius) m/s2. `pitch`: (length, width) between the lines;
    the goals, the field box and the walls stand by the lines, the goal mouth keeps its size."""
    pitch, ball_rolling_friction = checked_pitch(pitch), float(ball_rolling_friction)
    if not 0.0 < ball_rolling_friction <= 0.1:
        raise ValueError(f'ball_rolling_friction is in metres, above 0 and at most 0.1 (0.016 brakes the ball at 1 m/s2); got {ball_rolling_friction}')
    wall_margin, ball_bounce = float(wall_margin), float(ball_bounce)
    if not 0.2 <= ball_bounce <= 1.0:
        raise ValueError(f'ball_bounce is a damping ratio from 0.2 (lively) to 1.0 (does not bounce); got {ball_bounce}')
    if wall_margin < GOAL_DEPTH + 0.5:
        raise ValueError(f'wall_margin is at least {GOAL_DEPTH + 0.5} m (the goals stand inside the walls); got {wall_margin}')
    names = player_names(team_size)
    entities = {name: _player_cfg(xy, TEAM_COLOURS[name.split('_')[0]] if team_size else None,
                                  (name.split('_')[0] if team_size else '') if broadcast else None)
                for name, xy in zip(names, PLAYER_REST[team_size])}
    entities['ball'] = EntityCfg(spec_fn=functools.partial(_ball_spec, broadcast=broadcast, bounce=ball_bounce, rolling=ball_rolling_friction), init_state=EntityCfg.InitialStateCfg(pos=(*BALL_REST, BALL_RADIUS)))
    return SceneCfg(num_envs=num_envs, env_spacing=0.0, terrain=TerrainEntityCfg(terrain_type='plane', env_spacing=0.0),
                    entities=entities, spec_fn=functools.partial(_add_pitch, wall_margin=wall_margin, teams=bool(team_size), broadcast=broadcast, pitch=pitch))
