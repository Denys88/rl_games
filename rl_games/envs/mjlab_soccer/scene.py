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

PITCH = (14.0, 10.0)            # m, between the lines: length (x) and width (y)
GOAL = (2.6, 1.2)               # m: the mouth's width and height
GOAL_DEPTH = 1.0                # the goal's sides run this far back from the goal line, to its back
BALL_ROLLING_FRICTION = 0.008   # m: a rolling ball loses about 0.5 m/s every second, as on grass
WALL_MARGIN = 2.5               # m: the players' walls stand this far outside the lines (`wall_margin` moves them)
WALL_HEIGHT = 1.0
BOX_HEIGHT = 2.0                # the field box; a ball that gets over it is put back (BALL_OUT)
BOX_BIT = 1 << 7                # the contact bit the field box and the ball share (dm_control's choice of bit)
BALL_OUT = 0.5                  # m: a ball this far outside the lines, and not in a goal, has left the field
BALL_RADIUS = 0.11              # a size 5 ball
BALL_MASS = 0.43
BALL_REST = (2.0, 0.0)          # where the model has the ball before anything is placed
PLAYER_REST = {0: ((0.0, 0.0),), 2: ((-3.0, -1.5), (-3.0, 1.5), (3.0, -1.5), (3.0, 1.5))}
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


def _ball_spec():
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name='ball')
    body.add_freejoint(name='ball_joint')
    body.add_geom(name='ball_geom', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(BALL_RADIUS, 0.0, 0.0), mass=BALL_MASS,
                  contype=1 | BOX_BIT, conaffinity=1, condim=6, friction=(0.7, 0.005, BALL_ROLLING_FRICTION), rgba=(1.0, 1.0, 1.0, 1.0))
    return spec


def _player_cfg(xy, colour=None):
    cfg = get_g1_robot_cfg()
    make = cfg.spec_fn

    def moved():                # the rest state too: the model goes to the GPU from it, and players piled up
        spec = make()           # at the origin there make over a thousand contacts
        root = next(body for body in spec.bodies if body.parent == spec.worldbody and body.name)
        root.pos[:2] = xy
        if colour is not None:
            for material in spec.materials:
                if material.name == 'silver':
                    material.rgba = colour
        return spec

    cfg.spec_fn = moved
    cfg.init_state = copy.deepcopy(cfg.init_state)
    cfg.init_state.pos = (xy[0], xy[1], cfg.init_state.pos[2])
    return cfg


def _add_pitch(spec, wall_margin=WALL_MARGIN, teams=False):
    """The players' walls, the two goals (sides and back; solid for everybody) and the field box on the lines.
    `teams`: each goal has the colour of the team that defends it (home at -x, away at +x); white without."""
    half_x, half_y = PITCH[0] / 2 + wall_margin, PITCH[1] / 2 + wall_margin
    thick, net = 0.1, 0.02

    def box(name, pos, size, rgba, bit=1):
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba,
                                contype=bit, conaffinity=bit, condim=3)

    grey, white, glass = (0.55, 0.6, 0.65, 1.0), (0.95, 0.95, 0.95, 1.0), (0.85, 0.92, 1.0, 0.12)
    line_x, line_y = PITCH[0] / 2, PITCH[1] / 2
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


def soccer_scene_cfg(num_envs, team_size, wall_margin=WALL_MARGIN):
    """mjlab's scene config: the floor, the players (`player_names`), the ball, and the pitch. `wall_margin`: how far
    outside the lines the players' walls stand; far out for players that are shown no pitch and walk blind."""
    wall_margin = float(wall_margin)
    if wall_margin < GOAL_DEPTH + 0.5:
        raise ValueError(f'wall_margin is at least {GOAL_DEPTH + 0.5} m (the goals stand inside the walls); got {wall_margin}')
    names = player_names(team_size)
    entities = {name: _player_cfg(xy, TEAM_COLOURS[name.split('_')[0]] if team_size else None)
                for name, xy in zip(names, PLAYER_REST[team_size])}
    entities['ball'] = EntityCfg(spec_fn=_ball_spec, init_state=EntityCfg.InitialStateCfg(pos=(*BALL_REST, BALL_RADIUS)))
    return SceneCfg(num_envs=num_envs, env_spacing=0.0, terrain=TerrainEntityCfg(terrain_type='plane', env_spacing=0.0),
                    entities=entities, spec_fn=functools.partial(_add_pitch, wall_margin=wall_margin, teams=bool(team_size)))
