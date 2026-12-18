"""dm_control soccer with CMU humanoids on the GPU: the physics in MuJoCo Warp, the game in torch.

The model is dm_control's own humanoid soccer (`soccer.load(walker_type=HUMANOID)`): the position-controlled
CMU humanoid, the regulation ball, the mini football goal, a pitch of 100 to 350 m2 a player, the field box
that keeps the ball in. It is stepped by the two physics backends of the BoxHead game
(`dmc_soccer_warp_sim.WarpPhysics`, `MujocoPhysics`).

The pitch is walled in for the players too (four planes 1.2 m beyond the field lines), so nobody leaves it.

What differs from the BoxHead game is who an episode belongs to. A match never ends. Each player has its own
episode: it ends when the player falls or reaches its time limit, and that player alone is put
back, on a frame of a reference motion clip (pose and velocities), at a new place and heading. A goal puts
the ball back at a random spot. So `step` only steps and reports; `respawn` places; the caller reads what it
needs of the old state in between:

    sim.step(actions)        # then sim.fallen, sim.timed_out, sim.scored, sim.broken; sim.amp_frame()
    sim.respawn(mask)        # the players in the mask, and the ball of every match that scored
    obs = sim.observe()

A control step is 0.03 s (6 physics steps), one motion capture frame. Actions are the 56 position targets of
dm_control's action spec, in [-1, 1] over each joint's range, in the model's actuator order.
"""

import math

import mujoco
import numpy as np
import torch

from rl_games.envs import dmc_soccer_motion as motion_lib
from rl_games.envs.dmc_soccer_warp_sim import (ARENA_KEYS, ARENA_SITES, MujocoPhysics, WarpPhysics, _id, _Ratios, _sensor,
                                               others_of, player_names)

PHYSICS_TIMESTEP = 0.005
CONTROL_TIMESTEP = 0.03
ACTION_DIM = 56
ROOT_Q, ROOT_D = 7 + ACTION_DIM, 6 + ACTION_DIM          # a player's slice of qpos and of qvel
APPENDAGE_BODIES = ('rradius', 'lradius', 'rfoot', 'lfoot', 'head')
END_EFFECTORS = ('rradius', 'lradius', 'rfoot', 'lfoot')
SPAWN_FRACTION = 0.8                # players and the ball are placed within this part of the field
PLAYER_CLEARANCE = 1.5              # a placed player's root from the other players' roots, when they collide
BALL_CLEARANCE = 0.6                # and from the ball
REACH_CLEARANCE = 4.0               # a ball that was reached is put at least this far from every player
REACH_MARGIN = 0.5                  # players and balls are placed this far beyond reach of each other
ASSIST_HEAD_FULL, ASSIST_HEAD_NONE = 0.5, 1.0      # m: where the recovery assist is whole and where it is gone
CLOCK_RESTART_STEPS = 10000         # float32 simulation time is set back to zero this often
BALL_DAMP_RATIO = 0.3               # the ball's default: about a quarter of a 2 m drop comes back (dm_control's 0.4: a sixth)
BALL_TIME_CONST = 0.02              # dm_control's ball: the time constant of its contacts (solref), seconds
BALL_HARDNESS = 0.008               # time constant x damping ratio of dm_control's regulation ball (0.02 s x 0.4)
MIN_BALL_DAMP_RATIO = 0.02          # tested down to here: every bounce lower than the one before


def ball_solref(ratio):
    """MuJoCo's (time constant, damping ratio) for the ball's contacts. From dm_control's 0.4 up the time constant
    stays 0.02 s, so 0.4 is the regulation ball as it comes. MuJoCo's contact stiffness goes with
    1 / (time constant x ratio)^2: lowering the ratio alone makes the contact stiffer, until it lasts fewer
    physics steps than it takes to resolve and the ball gains height on every bounce. So below 0.4 the time
    constant grows as the ratio falls: the contact keeps the regulation ball's hardness and loses only damping."""
    return (BALL_TIME_CONST, ratio) if ratio * BALL_TIME_CONST >= BALL_HARDNESS else (BALL_HARDNESS / ratio, ratio)


def obs_layout(team_size):
    """The policy input: (key, width) in order. The player's own appendages are in its root body's frame
    (the motion file's convention). The ball, the other players and the pitch's landmarks are in the frame
    the model's own soccer sensors use: the root body's inertial frame, a fixed turn and offset away."""
    layout = [('joints_pos', 56), ('joints_vel', 56), ('body_height', 1), ('world_zaxis', 3), ('appendages_pos', 15),
              ('sensors_gyro', 3), ('sensors_velocimeter', 3), ('prev_action', 56), ('ball_ego_position', 3),
              ('ball_ego_linear_velocity', 3), ('ball_ego_angular_velocity', 3)]
    layout += [(key, 3) for key in ARENA_KEYS]
    for kind, count in (('teammate', team_size - 1), ('opponent', team_size)):
        for i in range(count):
            layout += [(f'{kind}_{i}_ego_position', 3), (f'{kind}_{i}_ego_linear_velocity', 3),
                       (f'{kind}_{i}_ego_orientation', 9), (f'{kind}_{i}_ego_end_effectors_pos', 12),
                       (f'{kind}_{i}_end_effectors_pos', 12)]
    return layout


def build_humanoid_models(team_size=1, pitch_scale=1.0, pitch_grid=4, disable_walker_contacts=True, noslip_iterations=None,
                          impratio=None, ball_damp_ratio=BALL_DAMP_RATIO):
    """dm_control's humanoid soccer model compiled for every pitch size of the grid: a list of MjModel that
    differ only in the pitch, and each one's pitch half sizes. impratio overrides the model's own 1.0: MuJoCo's
    `opt.impratio`, the ratio of friction to normal contact impedance. ball_damp_ratio is the damping ratio of the
    ball's contacts with the ground, the walls and the players (the ball has contact priority 1, so its setting is
    the one used): lower is livelier, 0.4 is dm_control's regulation ball unchanged (see `ball_solref`)."""
    if impratio is not None and not float(impratio) > 0:
        raise ValueError(f'impratio: above 0, got {impratio!r}')
    if not float(ball_damp_ratio) >= MIN_BALL_DAMP_RATIO:
        raise ValueError(f'ball_damp_ratio: at least {MIN_BALL_DAMP_RATIO}, got {ball_damp_ratio!r}')
    from dm_control.locomotion import soccer
    from dm_control.locomotion.soccer import (MINI_FOOTBALL_GOAL_SIZE, MINI_FOOTBALL_MAX_AREA_PER_HUMANOID,
                                              MINI_FOOTBALL_MIN_AREA_PER_HUMANOID, RGBA_BLUE, RGBA_RED, Humanoid,
                                              MultiturnTask, RandomizedPitch, _area_to_size, regulation_soccer_ball)
    players = []
    for team, name, rgba in ((soccer.Team.HOME, 'home', RGBA_BLUE), (soccer.Team.AWAY, 'away', RGBA_RED)):
        for i in range(team_size):
            walker = Humanoid(name=f'{name}{i}', marker_rgba=rgba, walker_id=i, visual=Humanoid.Visual.JERSEY, initializer=None)
            players.append(soccer.Player(team, walker))
    count = 2 * team_size
    ratios = _Ratios()
    arena = RandomizedPitch(min_size=_area_to_size(MINI_FOOTBALL_MIN_AREA_PER_HUMANOID * count) * pitch_scale,
                            max_size=_area_to_size(MINI_FOOTBALL_MAX_AREA_PER_HUMANOID * count) * pitch_scale,
                            randomizer=ratios, keep_aspect_ratio=False, field_box=True, goal_size=MINI_FOOTBALL_GOAL_SIZE)
    ball = regulation_soccer_ball()
    ball.geom.solref = ball_solref(float(ball_damp_ratio))
    task = MultiturnTask(players=players, arena=arena, ball=ball, disable_walker_contacts=disable_walker_contacts)
    cells = [(i + 0.5) / pitch_grid for i in range(pitch_grid)]
    root = task.root_entity.mjcf_model
    models, sizes = [], []
    for values in [(rx, ry) for ry in cells for rx in cells]:
        ratios.values, ratios.calls = values, 0
        arena.initialize_episode_mjcf(np.random.RandomState(0))
        model = mujoco.MjModel.from_xml_string(root.to_xml_string(), root.get_assets())
        if noslip_iterations is not None:
            model.opt.noslip_iterations = noslip_iterations
        if impratio is not None:
            model.opt.impratio = float(impratio)
        models.append(model)
        sizes.append(arena._size)
    return models, np.asarray(sizes, dtype=np.float64)


class HumanoidLayout:
    """Where the game reads and writes in the model's arrays, as index tensors."""

    def __init__(self, model, team_size, device):
        obj = mujoco.mjtObj
        names, t = player_names(team_size), lambda x: torch.as_tensor(np.asarray(x), dtype=torch.long, device=device)
        q0, d0 = [], []
        for p, name in enumerate(names):
            joint = _id(model, obj.mjOBJ_JOINT, name)                    # the free root joint carries the walker's name
            assert model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE, name
            hinges = range(joint + 1, joint + 1 + ACTION_DIM)
            assert all(model.joint(j).name.startswith(name) and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in hinges)
            q0.append(int(model.jnt_qposadr[joint]))
            d0.append(int(model.jnt_dofadr[joint]))
            assert [int(model.jnt_qposadr[j]) for j in hinges] == list(range(q0[-1] + 7, q0[-1] + ROOT_Q)), name
            actuators = [a for a in range(model.nu) if model.actuator(a).name.startswith(name)]
            assert actuators == list(range(p * ACTION_DIM, (p + 1) * ACTION_DIM)), name
        assert model.nu == len(names) * ACTION_DIM
        # each actuator's joint (as its place among the player's 56) and the joint's range: the servo's target
        # is `mid + half * ctrl`
        first = _id(model, obj.mjOBJ_JOINT, names[0]) + 1
        joint = model.actuator_trnid[:ACTION_DIM, 0]
        self.actuator_joint = t(joint - first)
        self.range_mid = 0.5 * (model.jnt_range[joint, 0] + model.jnt_range[joint, 1])
        self.range_half = 0.5 * (model.jnt_range[joint, 1] - model.jnt_range[joint, 0])
        self.q_slice = t(q0)[:, None] + torch.arange(ROOT_Q, device=device)[None]              # (P, 63)
        self.d_slice = t(d0)[:, None] + torch.arange(ROOT_D, device=device)[None]              # (P, 62)
        body = lambda name: _id(model, obj.mjOBJ_BODY, name)
        self.root_body = t([body(p + 'root') for p in names])
        self.thorax_body = t([body(p + 'thorax') for p in names])            # the chest: where the recovery assist pulls
        self.appendage_body = t([[body(p + b) for b in APPENDAGE_BODIES] for p in names])      # (P, 5)
        self.head_body = self.appendage_body[:, 4]
        ball_joint = _id(model, obj.mjOBJ_JOINT, 'soccer_ball/')
        self.ball_q, self.ball_d = int(model.jnt_qposadr[ball_joint]), int(model.jnt_dofadr[ball_joint])
        self.ball_geom = _id(model, obj.mjOBJ_GEOM, 'soccer_ball/geom')
        self.ball_radius = float(model.geom_size[self.ball_geom, 0])
        self.ball_velocity = t(_sensor(model, 'soccer_ball/linear_velocity'))
        # the soccer sensors are measured in the root body's inertial frame: its place and turn in the body frame
        root = int(self.root_body[0])
        self.inertial_pos = model.body_ipos[root].copy()
        self.inertial_quat = model.body_iquat[root].copy()
        self.arena_sites = t([_id(model, obj.mjOBJ_SITE, name) for name in ARENA_SITES])
        self.goal_sites = t([[_id(model, obj.mjOBJ_SITE, f'{g}_goal/{c}') for c in ('lower', 'upper')] for g in ('home', 'away')])
        self.field_upper = _id(model, obj.mjOBJ_SITE, 'field/upper')
        own = lambda name: t([_sensor(model, p + name) for p in names])
        self.sensors = {'sensors_gyro': own('sensor_root_gyro'), 'sensors_velocimeter': own('sensor_root_veloc'),
                        'ball_ego_position': own('ball_ego_pos'), 'ball_ego_linear_velocity': own('ball_ego_linvel'),
                        'ball_ego_angular_velocity': own('ball_ego_angvel')}
        ends = torch.cat([own(f'{e}_end_effector') for e in END_EFFECTORS], dim=1)             # (P, 12)
        for kind, count in (('teammate', team_size - 1), ('opponent', team_size)):
            for i in range(count):
                key = f'{kind}_{i}'
                seen = [others_of(p, team_size)[kind == 'opponent'][i] for p in range(2 * team_size)]
                self.sensors[key + '_ego_position'] = own(key + '_ego_position')
                self.sensors[key + '_ego_linear_velocity'] = own(key + '_ego_linear_velocity')
                self.sensors[key + '_ego_orientation'] = torch.cat([own(f'{key}_ego_orientation_{a}') for a in 'xyz'], dim=1)
                self.sensors[key + '_ego_end_effectors_pos'] = torch.cat(
                    [own(f'{e}_{key}_end_effector') for e in END_EFFECTORS], dim=1)
                self.sensors[key + '_end_effectors_pos'] = ends[t(seen)]


class HumanoidSoccerSim:
    """`num_matches` matches of `team_size` humanoids a side, stepped together. See the module docstring.

    motion: a `MotionLibrary` on this sim's device and dtype, or the keyword arguments of one (None: its
    defaults). physics: 'warp' (the GPU) or 'mujoco' (the CPU reference, float64). nconmax and njmax: contact
    and constraint room per match on the GPU (default 32 and 100 a player). impratio: MuJoCo's `opt.impratio`
    for both kinds of physics (None: the model's 1.0); above 1 a planted foot slides less on the GPU, which has
    no noslip pass. ball_damp_ratio: the damping ratio of the ball's contacts, 0.3 by default (about a quarter of a
    2 m drop comes back); 0.4 is dm_control's regulation ball unchanged (about a sixth). See `ball_solref`."""

    def __init__(self, num_matches, motion=None, team_size=1, device='cuda:0', seed=0, pitch_scale=1.0, pitch_grid=4,
                 disable_walker_contacts=True, episode_seconds=10.0, fall_head_height=0.9, fall_root_height=0.55,
                 physics='warp', noslip_iterations=None, threads=1, nconmax=None, njmax=None, cuda_graph=True,
                 ball_reach_radius=0.0, fall_init_prob=0.0, recovery_episode_prob=0.0, recovery_steps=0, fall_bank_size=1024,
                 recovery_motion=None, recovery_init_prob=0.0, recovery_assist=0.0, impratio=None,
                 ball_damp_ratio=BALL_DAMP_RATIO):
        if physics not in ('warp', 'mujoco'):
            raise ValueError(f"physics: 'warp' or 'mujoco', got {physics!r}")
        for name, value in (('fall_init_prob', fall_init_prob), ('recovery_episode_prob', recovery_episode_prob),
                            ('recovery_init_prob', recovery_init_prob)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f'{name}: a probability, got {value!r}')
        if fall_init_prob + recovery_init_prob > 1.0:
            raise ValueError(f'fall_init_prob and recovery_init_prob are shares of the same starts: together more than 1 '
                             f'({fall_init_prob} + {recovery_init_prob})')
        if (fall_init_prob > 0 or recovery_episode_prob > 0 or recovery_init_prob > 0) and recovery_steps <= 0:
            raise ValueError('fall_init_prob, recovery_init_prob and recovery_episode_prob need recovery_steps: the steps '
                             'the fall rule is held off for a player that starts low')
        if recovery_assist < 0:
            raise ValueError(f'recovery_assist: a share of the weight, 0 or more, got {recovery_assist!r}')
        if recovery_assist > 0 and recovery_steps <= 0:
            raise ValueError('recovery_assist needs recovery_steps: it pushes players whose fall rule is held off')
        if recovery_init_prob > 0 and recovery_motion is None:
            raise ValueError('recovery_init_prob needs recovery_motion: the clips those starts are taken from')
        self.fall_init_prob, self.recovery_episode_prob = float(fall_init_prob), float(recovery_episode_prob)
        self.recovery_init_prob = float(recovery_init_prob)
        # an upward force on the chest of a player whose fall rule is held off, as a share of its weight: all of it
        # with the head at ASSIST_HEAD_FULL or lower, none from ASSIST_HEAD_NONE up. Set it to change it.
        self.recovery_assist, self._assisted = float(recovery_assist), False
        self.recovery_steps = int(recovery_steps)
        self.fall_bank = None                   # per-player states on the ground, see make_fall_bank
        if physics == 'warp' and noslip_iterations:
            raise ValueError('MuJoCo Warp has no noslip pass; noslip_iterations needs physics: mujoco')
        self.num_matches, self.team_size, self.players = num_matches, team_size, 2 * team_size
        self.walker_contacts = not disable_walker_contacts
        self.max_steps = int(math.ceil(episode_seconds / CONTROL_TIMESTEP - 1e-9))
        self.fall_head_height, self.fall_root_height = fall_head_height, fall_root_height
        self.ball_reach_radius = float(ball_reach_radius)
        self.ball_damp_ratio = float(ball_damp_ratio)
        # nobody is placed within reach of the ball, nor a ball within reach of a player
        self._ball_clearance = self.ball_reach_radius + REACH_MARGIN if self.ball_reach_radius > 0 else 0.0
        self.min_history = 0                    # frames a spawn frame must have before it in its clip
        substeps = round(CONTROL_TIMESTEP / PHYSICS_TIMESTEP)
        device = torch.device(device if physics == 'warp' else 'cpu')

        models, sizes = build_humanoid_models(team_size, pitch_scale, pitch_grid, disable_walker_contacts,
                                              0 if physics == 'warp' else noslip_iterations, impratio, ball_damp_ratio)
        self.mj_models, self.mj_model = models, models[0]
        self.layout = lay = HumanoidLayout(self.mj_model, team_size, device)
        self.player_weight = float(self.mj_model.body_subtreemass[int(lay.root_body[0])] * -self.mj_model.opt.gravity[2])    # N
        m, p = num_matches, self.players
        if physics == 'warp':
            self.physics = WarpPhysics(models, m, substeps, lay, device, nconmax or 32 * p, njmax or 100 * p, cuda_graph)
        else:
            self.physics = MujocoPhysics(models, m, substeps, lay, threads)
        ph = self.physics
        self.device, self.dtype = ph.device, ph.dtype
        if isinstance(motion, motion_lib.MotionLibrary):
            self.motion = motion
        else:
            self.motion = motion_lib.MotionLibrary(**(motion or {}), device=self.device, dtype=self.dtype)
        if self.motion.min_head_height <= fall_head_height or self.motion.min_root_height_seen <= fall_root_height:
            raise ValueError(f'the reference clips go as low as head {self.motion.min_head_height:.2f} m and root '
                             f'{self.motion.min_root_height_seen:.2f} m: below the fall thresholds '
                             f'({fall_head_height}, {fall_root_height})')
        # clips that go below the fall heights (getting up): a share of the starts is on their frames
        if recovery_motion is None or isinstance(recovery_motion, motion_lib.MotionLibrary):
            self.recovery_motion = recovery_motion
        else:
            self.recovery_motion = motion_lib.MotionLibrary(**recovery_motion, device=self.device, dtype=self.dtype)
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        real = lambda x: torch.as_tensor(np.asarray(x), dtype=self.dtype, device=self.device)
        self.pitch_sizes = real(sizes)                                                  # (B, 2) half sizes
        site_pos = real(np.stack([mm.site_pos for mm in models]))                       # (B, nsite, 3)
        self.bank_arena = site_pos[:, lay.arena_sites]                                  # (B, 8, 3)
        self.bank_field = site_pos[:, lay.field_upper]                                  # (B, 3) field half sizes
        self.qpos0 = real(self.mj_model.qpos0)
        self._sensor_pos = real(lay.inertial_pos)
        self._range_mid, self._range_half = real(lay.range_mid), real(lay.range_half)
        self._sensor_rot = motion_lib.quat_to_mat(real(lay.inertial_quat))
        self.qpos, self.qvel, self.ctrl, self.sensordata = ph.qpos, ph.qvel, ph.ctrl, ph.sensordata
        self.xpos, self.xmat, self.warmstart, self.goals = ph.xpos, ph.xmat, ph.warmstart, ph.goals

        flags = lambda *shape: torch.zeros(*shape, dtype=torch.bool, device=self.device)
        self.pitch = torch.zeros(m, dtype=torch.long, device=self.device)               # each match's pitch in the bank
        self.player_steps = torch.zeros(m, p, dtype=torch.long, device=self.device)     # since the player was placed
        self.spawn_frame = torch.zeros(m, p, dtype=torch.long, device=self.device)      # the library frame it was placed on
        self.spawn_source = torch.zeros(m, p, dtype=torch.long, device=self.device)     # 0: `motion`, 1: the fall bank, 2: `recovery_motion`
        self.fallen, self.timed_out, self.left_lying = flags(m, p), flags(m, p), flags(m, p)
        self.recovery = torch.zeros(m, p, dtype=torch.long, device=self.device)         # steps the fall rule still spares the player
        self.scored, self.broken, self.reached = flags(m, 2), flags(m), flags(m)
        self.prev_action = torch.zeros(m, p, ACTION_DIM, dtype=self.dtype, device=self.device)     # the controls applied
        self.rest_action = torch.zeros(ACTION_DIM, dtype=self.dtype, device=self.device)           # and those of a placed player
        self.diverged, self.total_steps = 0, 0                                          # matches re-placed after non-finite physics
        self.home = torch.arange(p, device=self.device) < team_size                     # (P,) bool
        self._upright = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=self.dtype, device=self.device)
        self._rows = torch.arange(m, device=self.device)
        self.reset()
        if physics == 'warp':
            ph.capture()
            self.reset()
        if self.fall_init_prob > 0:
            self.make_fall_bank(int(fall_bank_size))

    # --- placing -------------------------------------------------------------------------------------------

    def _uniform(self, *shape, low=-1.0, high=1.0):
        return torch.rand(*shape, generator=self.rng, dtype=self.dtype, device=self.device) * (high - low) + low

    def _place_ball(self, rows, clearance=0.0):
        """Put the ball of the matches `rows` at rest on a random spot; with a `clearance`, at least that far
        from every player (twenty draws, then the farthest of them stands)."""
        lay = self.layout
        half = SPAWN_FRACTION * self.bank_field[self.pitch[rows], :2]
        xy = self._uniform(rows.numel(), 2) * half
        if clearance > 0:
            roots = self.qpos[rows[:, None], lay.q_slice[:, :2].reshape(-1)[None]].reshape(rows.numel(), self.players, 2)
            xy_gap = lambda at: (at[:, None] - roots).norm(dim=-1).amin(dim=1)
            gap = xy_gap(xy)
            for _ in range(20):
                if (gap >= clearance).all():
                    break
                other = self._uniform(rows.numel(), 2) * half
                other_gap = xy_gap(other)
                better = (gap < clearance) & (other_gap > gap)
                xy, gap = torch.where(better[:, None], other, xy), torch.where(better, other_gap, gap)
        self.qpos[rows, lay.ball_q:lay.ball_q + 2] = xy
        self.qpos[rows, lay.ball_q + 2] = 0.02              # the ball's body origin is its lowest point
        self.qpos[rows, lay.ball_q + 3:lay.ball_q + 7] = self._upright
        self.qvel[rows, lay.ball_d:lay.ball_d + 6] = 0.0

    def _spot(self, rows, player):
        """(n, 2) a place for `player` of the matches `rows`: out of reach of the ball when reaching it moves it,
        and when walkers collide clear of the other players and the ball (twenty draws, then the last one
        stands)."""
        half = SPAWN_FRACTION * self.bank_field[self.pitch[rows], :2]
        xy = self._uniform(rows.numel(), 2) * half
        from_ball = max(self._ball_clearance, BALL_CLEARANCE if self.walker_contacts else 0.0)
        if not self.walker_contacts and from_ball == 0:
            return xy
        lay = self.layout
        others = [q for q in range(self.players) if q != player]
        taken = self.qpos[rows[:, None], lay.q_slice[others, :2].reshape(-1)[None]].reshape(rows.numel(), len(others), 2)
        ball = self.qpos[rows, lay.ball_q:lay.ball_q + 2]       # its body origin: within a radius of its centre
        for _ in range(20):
            near = (xy - ball).norm(dim=-1) < from_ball
            if self.walker_contacts:
                near |= (xy[:, None] - taken).norm(dim=-1).amin(dim=1) < PLAYER_CLEARANCE
            if not near.any():
                break
            xy = torch.where(near[:, None], self._uniform(rows.numel(), 2) * half, xy)
        return xy

    def _place_players(self, mask):
        """Put the players in `mask` (M, P) on reference frames; positions and velocities only."""
        lay, lib = self.layout, self.motion
        for player in range(self.players):
            rows = mask[:, player].nonzero().squeeze(1)
            n = rows.numel()
            if n == 0:
                continue
            frame = lib.sample_frames(n, self.rng, min_history=self.min_history)
            turn = self._uniform(n, low=-math.pi, high=math.pi) - motion_lib.heading_of(lib.root_quat[frame])
            pose = torch.cat([lib.root_pos[frame, 2:3], lib.root_quat[frame], lib.joints[frame]], dim=1)     # z, quat, joints
            vel = torch.cat([lib.lin_vel[frame], lib.ang_vel[frame], lib.joints_vel[frame]], dim=1)
            on_ground = in_clip = torch.zeros(n, dtype=torch.bool, device=self.device)
            bank = self.fall_bank is not None and self.fall_init_prob > 0
            clips = self.recovery_init_prob > 0
            if bank or clips:
                kind = self._uniform(n, low=0.0, high=1.0)
            if bank:
                on_ground = kind < self.fall_init_prob
                state = torch.randint(len(self.fall_bank['qpos']), (n,), generator=self.rng, device=self.device)
                pose = torch.where(on_ground[:, None], self.fall_bank['qpos'][state, 2:], pose)
                vel = torch.where(on_ground[:, None], self.fall_bank['qvel'][state], vel)
                turn = torch.where(on_ground, self._uniform(n, low=-math.pi, high=math.pi), turn)
            if clips:
                low, rec = self.fall_init_prob, self.recovery_motion
                in_clip = (kind >= low) & (kind < low + self.recovery_init_prob)
                other = rec.sample_frames(n, self.rng, min_history=self.min_history)
                pose = torch.where(in_clip[:, None], torch.cat([rec.root_pos[other, 2:3], rec.root_quat[other], rec.joints[other]], dim=1), pose)
                vel = torch.where(in_clip[:, None], torch.cat([rec.lin_vel[other], rec.ang_vel[other], rec.joints_vel[other]], dim=1), vel)
                turn = torch.where(in_clip, self._uniform(n, low=-math.pi, high=math.pi) - motion_lib.heading_of(rec.root_quat[other]), turn)
                frame = torch.where(in_clip, other, frame)
            c, s = turn.cos(), turn.sin()
            xy = self._spot(rows, player)
            q = torch.cat([xy, pose[:, :1], motion_lib.quat_mul(motion_lib.yaw_quat(turn), pose[:, 1:5]), pose[:, 5:]], dim=1)
            d = torch.cat([c[:, None] * vel[:, :1] - s[:, None] * vel[:, 1:2], s[:, None] * vel[:, :1] + c[:, None] * vel[:, 1:2],
                           vel[:, 2:]], dim=1)
            self.qpos[rows[:, None], lay.q_slice[player][None]] = q
            self.qvel[rows[:, None], lay.d_slice[player][None]] = d
            self.warmstart[rows[:, None], lay.d_slice[player][None]] = 0.0
            self.player_steps[rows, player] = 0
            self.spawn_frame[rows, player] = torch.where(on_ground, torch.full_like(frame, -1), frame)
            self.spawn_source[rows, player] = on_ground.long() + 2 * in_clip.long()
            self.recovery[rows, player] = (on_ground | in_clip).long() * self.recovery_steps
            self.prev_action[rows, player] = self.rest_action

    def _restart(self, rows):
        """The matches `rows` from nothing: the model's rest state, a ball, every player on a reference frame."""
        self.qpos[rows], self.qvel[rows] = self.qpos0, 0.0
        self.ctrl[rows], self.warmstart[rows] = 0.0, 0.0
        self.goals[rows] = 0
        self._place_ball(rows)
        mask = torch.zeros(self.num_matches, self.players, dtype=torch.bool, device=self.device)
        mask[rows] = True
        self._place_players(mask)

    @torch.no_grad()
    def reset(self):
        """Start every match anew, each on a pitch size drawn from the grid. Returns the observations."""
        index = torch.randint(len(self.mj_models), (self.num_matches,), generator=self.rng, device=self.device)
        self.pitch[:] = index
        self.physics.set_pitch(self._rows, index)
        self.physics.restart(self._rows)
        self._restart(self._rows)
        for flag in (self.fallen, self.timed_out, self.left_lying, self.scored, self.broken, self.reached):
            flag[:] = False
        self.physics.refresh()
        return self.observe()

    @torch.no_grad()
    def make_fall_bank(self, size, steps=150):
        """Fill `fall_bank` with up to `size` states of a player on the ground, as ASE makes them: every player
        is dropped from 1 m with a random orientation under one random action held for `steps` control steps,
        and those that end down and at rest are kept (`qpos` (N, 63) with x = y = 0, `qvel` (N, 62)). Ends
        with a fresh `reset()`."""
        lay, m, p = self.layout, self.num_matches, self.players
        kept_q, kept_d, count = [], [], 0
        self.fall_bank = None
        clip_share, self.recovery_init_prob = self.recovery_init_prob, 0.0      # dropped from the placing clips' poses
        for _ in range(8):
            self.reset()                                    # reference poses at clear spots
            quat = torch.randn(m, p, 4, generator=self.rng, dtype=self.dtype, device=self.device)
            self.qpos[:, lay.q_slice[:, 2]] = 1.0
            self.qpos[:, lay.q_slice[:, 3:7]] = quat / quat.norm(dim=-1, keepdim=True)
            self.qvel[:, lay.d_slice] = 0.0
            self.ctrl[:] = self._uniform(m, self.ctrl.shape[1], low=-0.5, high=0.5)
            self.physics.refresh()
            for _ in range(steps):
                self.physics.substeps()
            q, d = self.qpos[:, lay.q_slice], self.qvel[:, lay.d_slice]                # (M, P, 63), (M, P, 62)
            keep = self.down() & (d[..., :3].norm(dim=-1) < 0.5) & ~self._bad_states()[:, None]
            kept_q.append(q[keep].clone())
            kept_d.append(d[keep].clone())
            count += int(keep.sum())
            if count >= size:
                break
        if count == 0:
            raise RuntimeError(f'no dropped player came to rest on the ground in 8 passes of {steps} steps')
        qpos, qvel = torch.cat(kept_q)[:size], torch.cat(kept_d)[:size]
        qpos[:, :2] = 0.0
        self.fall_bank = {'qpos': qpos, 'qvel': qvel}
        self.recovery_init_prob = clip_share
        self.physics.restart(self._rows)
        self.reset()

    @torch.no_grad()
    def respawn(self, mask):
        """Put the players in `mask` (M, P) back on reference frames, and the ball back on the field in every
        match that scored on the last step or whose ball was reached (`ball_reach_radius`): far from the players
        in the second case. Returns nothing; `spawn_frame` holds the frames used."""
        mask = mask.to(self.device)
        goal = (self.scored.any(dim=1) & ~self.reached).nonzero().squeeze(1)
        reached = self.reached.nonzero().squeeze(1)
        if mask.any():
            self._place_players(mask)
        if goal.numel():
            self._place_ball(goal, self._ball_clearance)
        if reached.numel():
            self._place_ball(reached, REACH_CLEARANCE)
        self.scored[:] = False
        self.reached[:] = False
        if goal.numel() or reached.numel() or mask.any():
            self.physics.refresh()

    # --- stepping ------------------------------------------------------------------------------------------

    @torch.no_grad()
    def step(self, actions):
        """actions: (M, P, 56) in [-1, 1], home players first. Steps the physics and sets `fallen` (the
        player's episode ended by a fall), `left_lying` (those of them that are not to be put back: do not
        pass them to `respawn`) and `timed_out` (M, P), `scored` (M, 2: the ball in the home goal, in the away goal), `reached` (M,: a
        player's root came within `ball_reach_radius` of the ball, over the ground) and `broken`
        (M,: the match's physics went non-finite; it has been restarted and its players stand on new frames)."""
        actions = actions.to(self.dtype)
        self.ctrl[:] = actions.reshape(self.num_matches, -1)
        self.prev_action[:] = actions
        if self.recovery_assist > 0 or self._assisted:
            fade = ((ASSIST_HEAD_NONE - self.head_height()) / (ASSIST_HEAD_NONE - ASSIST_HEAD_FULL)).clamp(0.0, 1.0)
            lift = self.recovery_assist * self.player_weight * fade * (self.recovery > 0)
            self.physics.xfrc[:, self.layout.thorax_body, 2] = lift.to(self.physics.xfrc.dtype)
            self._assisted = self.recovery_assist > 0
        self.goals.zero_()
        self.physics.substeps()
        self.physics.off_court.zero_()
        self.player_steps += 1
        self.total_steps += 1
        self.recovery.sub_(1).clamp_(min=0)
        if self.total_steps % CLOCK_RESTART_STEPS == 0:
            self.physics.restart(self._rows)

        self.broken = self._bad_states()
        if self.broken.any():
            rows = self.broken.nonzero().squeeze(1)
            self.diverged += rows.numel()
            self._restart(rows)
            self.physics.refresh()
        self.scored = (self.goals != 0) & ~self.broken[:, None]
        root = self.root_position()
        # a player on the ground whom the fall rule is not sparing has fallen: its episode ends. As in ASE, some
        # of them are left where they lie: their next episode starts there, with a new clock and the rule held off
        self.fallen = self.down() & (self.recovery == 0) & ~self.broken[:, None]
        self.left_lying = torch.zeros_like(self.fallen)
        if self.recovery_episode_prob > 0 and self.fallen.any():
            self.left_lying = self.fallen & (self._uniform(*self.fallen.shape, low=0.0, high=1.0) < self.recovery_episode_prob)
            self.recovery[self.left_lying] = self.recovery_steps
            self.player_steps[self.left_lying] = 0
        self.timed_out = (self.player_steps >= self.max_steps) & ~self.fallen & ~self.broken[:, None]
        if self.ball_reach_radius > 0:
            gap = (self.ball_position()[:, None, :2] - root[..., :2]).norm(dim=-1)                # (M, P)
            self.reached = (gap < self.ball_reach_radius).any(dim=1) & ~self.broken

    def _bad_states(self):
        """(M,) bool: the match's state is not finite or moves absurdly fast."""
        bad = ~(torch.isfinite(self.qpos).all(dim=1) & torch.isfinite(self.qvel).all(dim=1)) | (self.qvel.abs().amax(dim=1) > 1e4)
        for w, data in enumerate(getattr(self.physics, 'datas', ())):
            # on the CPU MuJoCo itself resets such a state to the model's rest pose and leaves a warning
            for kind in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC):
                if data.warning[kind].number:
                    bad[w], data.warning[kind].number = True, 0
        return bad

    def health(self, clear=True):
        """What went wrong in the physics since the last call: `diverged`, the matches restarted after a
        non-finite state (a running total), and per kind of overflow the number of matches it hit. `nefc`,
        `broadphase` and `narrowphase` mean dropped constraints or contacts (raise njmax or nconmax)."""
        flags = self.physics.overflow
        report = {'diverged': self.diverged}
        for name, bit in self.physics.overflow_flags.items():
            count = int(((flags & bit) != 0).sum())
            if count:
                report[name] = count
        if clear:
            flags.zero_()
        return report

    # --- reading -------------------------------------------------------------------------------------------

    def pose_to_ctrl(self, joints):
        """(..., 56) the controls, in actuator order, whose servo targets are the joint angles `joints` (in the
        model's joint order, as the motion library has them)."""
        return (joints[..., self.layout.actuator_joint] - self._range_mid) / self._range_half

    def root_position(self):
        return self.xpos[:, self.layout.root_body]                                       # (M, P, 3)

    def down(self):
        """(M, P) bool: the player's head or root is below its fall height."""
        return (self.head_height() < self.fall_head_height) | (self.root_position()[..., 2] < self.fall_root_height)

    def root_velocity(self):
        """(M, P, 3) the roots' linear velocity in the world."""
        return self.qvel[:, self.layout.d_slice[:, :3]]

    def head_height(self):
        return self.xpos[:, self.layout.head_body, 2]                                    # (M, P)

    def ball_position(self):
        return self.physics.geom_xpos[:, self.layout.ball_geom]                          # (M, 3)

    def ball_velocity(self):
        return self.sensordata[:, self.layout.ball_velocity]                             # (M, 3)

    def _appendages(self, root, frame):
        offset = self.xpos[:, self.layout.appendage_body] - root[:, :, None]             # (M, P, 5, 3)
        return torch.einsum('mpki,mpij->mpkj', offset, frame).reshape(self.num_matches, self.players, 15)

    def amp_frame(self):
        """(M, P, 140) the discriminator's frame of every player's present state."""
        lay = self.layout
        root, frame = self.xpos[:, lay.root_body], self.xmat[:, lay.root_body]
        q, d = self.qpos[:, lay.q_slice], self.qvel[:, lay.d_slice]
        return motion_lib.amp_frame_from_mat(root[..., 2], frame, d[..., :3], d[..., 3:6], q[..., 7:], d[..., 6:],
                                             self._appendages(root, frame))

    def observe(self):
        """The per-player observations as (M, P, d) tensors, the keys of `obs_layout`."""
        lay, sd = self.layout, self.sensordata
        obs = {key: sd[:, slots] for key, slots in lay.sensors.items()}
        root, frame = self.xpos[:, lay.root_body], self.xmat[:, lay.root_body]            # (M, P, 3), (M, P, 3, 3)
        obs['joints_pos'] = self.qpos[:, lay.q_slice[:, 7:]]
        obs['joints_vel'] = self.qvel[:, lay.d_slice[:, 6:]]
        obs['body_height'] = root[..., 2:]
        obs['world_zaxis'] = frame[..., 2, :]
        obs['appendages_pos'] = self._appendages(root, frame)
        obs['prev_action'] = self.prev_action - self.rest_action
        # the pitch's landmarks in each player's frame; away players see the mirrored set
        sites = self.bank_arena[self.pitch]                                                         # (M, 8, 3)
        order = torch.arange(8, device=self.device)
        index = torch.where(self.home[:, None], order[None], (order[None] + 4) % 8)                 # (P, 8)
        ego = torch.einsum('mpki,mpij->mpkj', sites[:, index] - root[:, :, None], frame)
        ego = (ego - self._sensor_pos) @ self._sensor_rot                                           # as the sensors
        for k, key in enumerate(ARENA_KEYS):
            obs[key] = ego[:, :, k]
        return obs
