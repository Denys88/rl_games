"""dm_control BoxHead soccer on the GPU: the physics in MuJoCo Warp, the game in torch.

It plays the game of envpool's native soccer (envpool/mujoco/locomotion/soccer.cc and soccer_scene.cc,
themselves a port of dm_control.locomotion.soccer) with the options the self-play recipe uses: team size,
`pitch_scale`, `enable_field_box`, `player_margin`, `kickoff_prob`, `kickoff_ball_radius`,
`terminate_on_goal`, `max_episode_steps`. One world is one match of `2 * team_size` players, home team first.

The model is built by dm_control itself (the walker, the ball, the pitch, the sensors), compiled on the CPU
for a grid of pitch sizes, and stepped for all matches at once by MuJoCo Warp. Spawns, goals, throw-ins,
rewards and observations are torch code on the same device, so nothing leaves the GPU.

The physics sits behind a small interface with two implementations. `WarpPhysics` is the one to train
with. `MujocoPhysics` steps the same matches on the CPU with MuJoCo itself and can run the model's noslip
pass: it is the reference the GPU game is measured against, and what the tests run on.

`step` keeps envpool's contract: per-player observations and rewards, per-match `terminated` and
`truncated`, and next-step autoreset (the step after a match ends ignores its actions and returns the new
episode's first observation with a zero reward).

Where it differs from envpool, all measured or argued in docs/DMC_SOCCER_WARP.md:
  * on the GPU no noslip pass (MuJoCo Warp has none; the model asks for 5 iterations) and float32 physics;
  * the pitch size of an episode is drawn from a `pitch_grid` x `pitch_grid` grid over the size range, not
    from the continuous range;
  * a spawn is rejected on distances between the players, the ball and the goal posts, not on the contacts
    of the spawned pose, and the ball is always spawned upright;
  * a throw-in on a reduced pitch does not lift the ball over a player standing on the spot.
"""

import math
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import torch

PHYSICS_TIMESTEP = 0.005
CONTROL_TIMESTEP = 0.025
BALL_RADIUS = 0.35
ACTION_DIM = 3                      # roll, steer, kick
PLAYER_CLEARANCE = 1.7              # two spawned players' roots are at least this far apart
BALL_CLEARANCE = 1.2                # a spawned ball's centre from a player's root
POST_CLEARANCE = (1.15, 0.6)        # a player's root, the ball's centre, from a goal post
MAX_VELOCITY = 1.0e4               # no generalized velocity of real play comes near it: beyond, the match blew up

# model fields that depend on the pitch size and matter to the physics; each world carries its own
PITCH_FIELDS = ('geom_pos', 'geom_quat', 'geom_size', 'geom_rbound', 'geom_aabb', 'site_pos')
# the sites the arena observations read, home players' order; away players see them shifted by four
ARENA_SITES = ('home_goal/lower', 'home_goal/mid', 'home_goal/upper', 'field/upper',
               'away_goal/upper', 'away_goal/mid', 'away_goal/lower', 'field/lower')
ARENA_KEYS = ('team_goal_back_right', 'team_goal_mid', 'team_goal_front_left', 'field_front_left',
              'opponent_goal_back_left', 'opponent_goal_mid', 'opponent_goal_front_right', 'field_back_right')


class _Ratios:
    """The pitch's randomizer, pinned to the size wanted: called for the length, then for the width."""

    def __init__(self):
        self.values, self.calls = (0.5, 0.5), 0

    def __call__(self, random_state=None):
        self.calls += 1
        return self.values[(self.calls - 1) % 2]


def margin_walls(size, goal, margin):
    """(position, half sizes) of the ten boxes that stop the players `margin` beyond the field lines, as
    envpool's soccer_scene.cc places them. The goal mouths stay open."""
    thick, tall = 1.0, 10.0
    field = (size[0] - 2 * goal[0], size[1] - 2 * goal[0])
    reach_x, reach_y = field[0] + margin, field[1] + margin
    post = 0.07 * (goal[0] + goal[2] + goal[1]) / 3
    mouth = goal[1] + 2 * post
    beside, behind = 0.5 * (reach_y - mouth), 0.5 * (size[0] - reach_x)
    if beside <= 0 or behind <= 0:
        raise ValueError(f'player_margin {margin} leaves no room for the walls beside or behind the goals')
    walls = []
    for sign in (-1, 1):
        walls.append(((0, sign * (reach_y + thick), tall), (reach_x + 2 * thick, thick, tall)))
        for side in (-1, 1):
            walls.append(((sign * (reach_x + thick), side * (mouth + beside), tall), (thick, beside, tall)))
            walls.append(((sign * (reach_x + behind), side * (mouth + thick), tall), (behind, thick, tall)))
    return walls


def build_models(team_size=2, pitch_scale=1.0, field_box=False, player_margin=-1.0, pitch_grid=8,
                 keep_aspect_ratio=False, disable_walker_contacts=False, noslip_iterations=None):
    """The soccer model compiled for every pitch size of the grid: a list of MjModel that differ only in the
    pitch (same bodies, joints, geoms, sensors, in the same order), and each one's pitch half sizes.
    noslip_iterations overrides the model's own 5."""
    from dm_control.locomotion.soccer import MultiturnTask, RandomizedPitch, SoccerBall, WalkerType, _make_players

    ratios = _Ratios()
    arena = RandomizedPitch(min_size=(32 * pitch_scale, 24 * pitch_scale), max_size=(48 * pitch_scale, 36 * pitch_scale),
                            randomizer=ratios, keep_aspect_ratio=keep_aspect_ratio, field_box=field_box)
    task = MultiturnTask(players=_make_players(team_size, WalkerType.BOXHEAD), arena=arena, ball=SoccerBall(),
                         disable_walker_contacts=disable_walker_contacts)
    walls = []
    if player_margin >= 0:
        walls = [arena.mjcf_model.worldbody.add('geom', type='box', pos=(0, 0, 0), size=(1, 1, 1), rgba=(.3, .3, .3, 0))
                 for _ in range(10)]
    cells = [(i + 0.5) / pitch_grid for i in range(pitch_grid)]
    grid = [(r, r) for r in cells] if keep_aspect_ratio else [(rx, ry) for ry in cells for rx in cells]
    root = task.root_entity.mjcf_model
    models, sizes = [], []
    for values in grid:
        ratios.values, ratios.calls = values, 0
        arena.initialize_episode_mjcf(np.random.RandomState(0))
        size, goal = arena._size, arena._get_goal_size()
        for geom, (pos, half) in zip(walls, margin_walls(size, goal, player_margin) if walls else ()):
            geom.pos, geom.size = pos, half
        model = mujoco.MjModel.from_xml_string(root.to_xml_string(), root.get_assets())
        if noslip_iterations is not None:
            model.opt.noslip_iterations = noslip_iterations
        models.append(model)
        sizes.append(size)
    return models, np.asarray(sizes, dtype=np.float64)


def _id(model, kind, name):
    index = mujoco.mj_name2id(model, kind, name)
    if index < 0:
        raise KeyError(f'the soccer model has no {kind.name[6:].lower()} named {name!r}')
    return index


def _sensor(model, name):
    index = _id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    return list(range(model.sensor_adr[index], model.sensor_adr[index] + model.sensor_dim[index]))


def player_names(team_size):
    return [f'{team}{i}/' for team in ('home', 'away') for i in range(team_size)]


def others_of(player, team_size):
    """The players `player` observes as teammate_0.. and opponent_0.., in that order."""
    team = player // team_size
    mates = [team * team_size + i for i in range(team_size) if team * team_size + i != player]
    return mates, [(1 - team) * team_size + i for i in range(team_size)]


class Layout:
    """Where the game reads and writes in the model's arrays, as index tensors."""

    def __init__(self, model, team_size, device):
        obj = mujoco.mjtObj
        names, t = player_names(team_size), lambda x: torch.as_tensor(np.asarray(x), dtype=torch.long, device=device)
        joint = lambda name: _id(model, obj.mjOBJ_JOINT, name)
        qadr = lambda suffix: t([model.jnt_qposadr[joint(p + suffix)] for p in names])
        dadr = lambda suffix: t([model.jnt_dofadr[joint(p + suffix)] for p in names])
        self.root_q = torch.stack([qadr('root_x/'), qadr('root_y/'), qadr('root_z/'), qadr('steer')], dim=1)    # (P, 4)
        self.root_d = torch.stack([dadr('root_x/'), dadr('root_y/'), dadr('root_z/'), dadr('steer')], dim=1)
        self.limb_q = torch.stack([qadr('kick'), qadr('roll')], dim=1)                                           # (P, 2)
        self.limb_d = torch.stack([dadr('kick'), dadr('roll')], dim=1)
        self.limb_q0 = torch.as_tensor(model.qpos0[self.limb_q.cpu().numpy()], dtype=torch.float32, device=device)
        self.root_body = t([_id(model, obj.mjOBJ_BODY, p + 'head_body') for p in names])
        ball_joint = joint('soccer_ball/')
        self.ball_q, self.ball_d = int(model.jnt_qposadr[ball_joint]), int(model.jnt_dofadr[ball_joint])
        self.ball_geom = _id(model, obj.mjOBJ_GEOM, 'soccer_ball/geom')
        self.ball_velocity = t(_sensor(model, 'soccer_ball/linear_velocity'))
        self.arena_sites = t([_id(model, obj.mjOBJ_SITE, name) for name in ARENA_SITES])
        self.goal_sites = t([[_id(model, obj.mjOBJ_SITE, f'{g}_goal/{c}') for c in ('lower', 'upper')] for g in ('home', 'away')])
        self.field_upper = _id(model, obj.mjOBJ_SITE, 'field/upper')
        # the actuators of a player are its actions in order: roll, steer, kick
        actuators = [_id(model, obj.mjOBJ_ACTUATOR, p + a) for p in names for a in ('roll', 'steer', 'kick')]
        assert actuators == list(range(len(actuators))) and model.nu == len(actuators), actuators
        # sensor slots of every observation that is a sensor, (P, d) each
        own = lambda name: t([_sensor(model, p + name) for p in names])
        self.sensors = {'end_effectors_pos': own('head_body_end_effector'), 'sensors_velocimeter': own('sensor_torso_vel'),
                        'sensors_gyro': own('sensor_torso_gyro'), 'sensors_accelerometer': own('sensor_torso_accel'),
                        'ball_ego_position': own('ball_ego_pos'), 'ball_ego_linear_velocity': own('ball_ego_linvel'),
                        'ball_ego_angular_velocity': own('ball_ego_angvel')}
        for kind, count in (('teammate', team_size - 1), ('opponent', team_size)):
            for i in range(count):
                key = f'{kind}_{i}'
                seen = [others_of(p, team_size)[kind == 'opponent'][i] for p in range(2 * team_size)]
                self.sensors[key + '_ego_position'] = own(key + '_ego_position')
                self.sensors[key + '_ego_linear_velocity'] = own(key + '_ego_linear_velocity')
                self.sensors[key + '_ego_end_effectors_pos'] = own(f'head_body_{key}_end_effector')
                self.sensors[key + '_ego_orientation'] = torch.cat([own(f'{key}_ego_orientation_{a}') for a in 'xyz'], dim=1)
                # the other player's own end effector, in the other player's frame
                self.sensors[key + '_end_effectors_pos'] = self.sensors['end_effectors_pos'][t(seen)]


def spawn_accelerometer(model, layout):
    """What a player's accelerometer reads on a spawn: at rest on the ground, as mj_forward with actuation
    disabled gives it. The same for every player and every heading."""
    data = mujoco.MjData(model)
    for p, adr in enumerate(layout.root_q.cpu().numpy()):
        data.qpos[adr[0]] = 4.0 * p
    data.qpos[layout.ball_q:layout.ball_q + 3] = (0.0, 6.0, 0.5)
    flags = model.opt.disableflags
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    mujoco.mj_forward(model, data)
    model.opt.disableflags = flags
    return data.sensordata[layout.sensors['sensors_accelerometer'][0].cpu().numpy()].copy()


class MujocoPhysics:
    """The matches stepped on the CPU by MuJoCo itself, one MjData per match, float64. The state lives in the
    tensors below (views of numpy arrays); it is copied into MuJoCo before each call and read back after."""

    STATE = ('qpos', 'qvel', 'ctrl', 'sensordata', 'qacc_warmstart', 'xfrc_applied')
    DERIVED = ('xpos', 'xmat', 'cvel', 'geom_xpos')

    def __init__(self, models, num_matches, substeps, layout, threads=1):
        self.models, self.num_matches, self.substeps_count, self.ball_geom = models, num_matches, substeps, layout.ball_geom
        self.device, self.dtype = torch.device('cpu'), torch.float64
        self.datas = [mujoco.MjData(models[0]) for _ in range(num_matches)]
        self.pitch = np.zeros(num_matches, dtype=np.int64)
        self._np = {name: np.stack([getattr(d, name) for d in self.datas]) for name in self.STATE + self.DERIVED}
        self._np['xmat'] = self._np['xmat'].reshape(num_matches, -1, 3, 3)
        view = lambda name: torch.from_numpy(self._np[name])
        self.qpos, self.qvel, self.ctrl, self.sensordata = view('qpos'), view('qvel'), view('ctrl'), view('sensordata')
        self.warmstart, self.xpos, self.xmat = view('qacc_warmstart'), view('xpos'), view('xmat')
        self.xfrc = view('xfrc_applied')            # (M, bodies, 6): a force and a torque on each body, world frame
        self.cvel, self.geom_xpos = view('cvel'), view('geom_xpos')
        self.goals = torch.zeros(num_matches, 2, dtype=torch.int32)
        self.off_court = torch.zeros(num_matches, dtype=torch.int32)
        self.overflow = torch.zeros(num_matches, dtype=torch.int32)      # MuJoCo grows its buffers: never set
        self.overflow_flags = {}
        sites = lambda index: np.stack([m.site_pos[index] for m in models])
        self._goal_lower, self._goal_upper = sites(layout.goal_sites[:, 0].numpy()), sites(layout.goal_sites[:, 1].numpy())
        self._field = sites(layout.field_upper)
        self._pool = ThreadPoolExecutor(threads) if threads > 1 else None

    def set_pitch(self, rows, index):
        self.pitch[rows.numpy()] = index.numpy()

    def restart(self, rows):
        for w in rows.tolist():
            self.datas[w].time = 0.0

    def contacts(self):
        """(contacts in use, room for them)."""
        return sum(d.ncon for d in self.datas), None

    def _each(self, fn):
        chunks = np.array_split(np.arange(self.num_matches), self._pool._max_workers if self._pool else 1)
        work = lambda chunk: [fn(int(w)) for w in chunk]
        if self._pool:
            list(self._pool.map(work, chunks))        # MuJoCo releases the GIL while it steps
        else:
            work(chunks[0])

    def _push(self, w):
        data = self.datas[w]
        for name in self.STATE:
            getattr(data, name)[:] = self._np[name][w]

    def _pull(self, w):
        data = self.datas[w]
        for name in self.STATE + self.DERIVED:
            self._np[name][w] = getattr(data, name).reshape(self._np[name].shape[1:])

    def _detect(self, w):
        ball, k = self.datas[w].geom_xpos[self.ball_geom], self.pitch[w]
        for g in range(2):
            if np.all(self._goal_lower[k, g] < ball) and np.all(ball < self._goal_upper[k, g]):
                self.goals[w, g] = 1
        self.off_court[w] = 0 if np.all(np.abs(ball[:2]) < self._field[k, :2]) else 1

    def refresh(self):
        def one(w):
            self._push(w)
            mujoco.mj_step1(self.models[self.pitch[w]], self.datas[w])
            self._pull(w)
        self._each(one)

    def substeps(self):
        def one(w):
            model, data = self.models[self.pitch[w]], self.datas[w]
            self._push(w)
            for _ in range(self.substeps_count):
                mujoco.mj_step2(model, data)
                mujoco.mj_step1(model, data)
                self._detect(w)
            self._pull(w)
        self._each(one)


class WarpPhysics:
    """The matches stepped together by MuJoCo Warp. The tensors are views of its arrays on the device."""

    def __init__(self, models, num_matches, substeps, layout, device, nconmax, njmax, cuda_graph=True):
        import mujoco_warp as mjw
        import warp as wp
        self._wp, self._mjw = wp, mjw
        self.num_matches, self.substeps_count, self.ball_geom = num_matches, substeps, layout.ball_geom
        self.device, self.dtype = torch.device(device), torch.float32
        f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)
        m = num_matches
        with wp.ScopedDevice(str(self.device)):
            self.model = mjw.put_model(models[0])
            self.data = mjw.make_data(models[0], nworld=m, nconmax=nconmax, njmax=njmax)
            self.bank, self.model_fields = {}, {}
            for name in PITCH_FIELDS:                 # one copy of the pitch per world
                one = getattr(self.model, name)
                per_world = wp.zeros((m, *one.shape[1:]), dtype=one.dtype)
                setattr(self.model, name, per_world)
                self.model_fields[name] = wp.to_torch(per_world)
                self.bank[name] = f32(np.stack([getattr(mm, name) for mm in models])).reshape(
                    len(models), *self.model_fields[name].shape[1:])
            self._goal_lower, self._goal_upper = wp.zeros((m, 2), dtype=wp.vec3), wp.zeros((m, 2), dtype=wp.vec3)
            self._field_upper = wp.zeros(m, dtype=wp.vec3)
            self._goals, self._off_court = wp.zeros((m, 2), dtype=wp.int32), wp.zeros(m, dtype=wp.int32)
        site_pos = f32(np.stack([mm.site_pos for mm in models]))
        self._bank_lower, self._bank_upper = site_pos[:, layout.goal_sites[:, 0]], site_pos[:, layout.goal_sites[:, 1]]
        self._bank_field = site_pos[:, layout.field_upper]
        # MuJoCo Warp places the geoms welded to the world once, when the data is made, and never again:
        # their world poses are part of the pitch and are written with it
        base = models[0]
        static = np.flatnonzero(base.body_weldid[base.geom_bodyid] == 0)
        poses = []
        for mm in models:
            rest = mujoco.MjData(mm)
            mujoco.mj_kinematics(mm, rest)
            poses.append((rest.geom_xpos[static].copy(), rest.geom_xmat[static].reshape(-1, 3, 3).copy()))
        self._static = torch.as_tensor(static, dtype=torch.long, device=self.device)
        self._bank_xpos, self._bank_xmat = f32(np.stack([x for x, _ in poses])), f32(np.stack([x for _, x in poses]))
        d = self.data
        self._geom_xmat = wp.to_torch(d.geom_xmat)
        self.qpos, self.qvel, self.ctrl = wp.to_torch(d.qpos), wp.to_torch(d.qvel), wp.to_torch(d.ctrl)
        self.sensordata, self.xpos, self.xmat = wp.to_torch(d.sensordata), wp.to_torch(d.xpos), wp.to_torch(d.xmat)
        self.cvel, self.geom_xpos, self.warmstart = wp.to_torch(d.cvel), wp.to_torch(d.geom_xpos), wp.to_torch(d.qacc_warmstart)
        self.xfrc = wp.to_torch(d.xfrc_applied)     # (M, bodies, 6): a force and a torque on each body, world frame
        self.goals, self.off_court = wp.to_torch(self._goals), wp.to_torch(self._off_court)
        # per match, the buffers that overflowed and the solver limits that were hit since the flags were cleared
        self.overflow, self.time = wp.to_torch(d.overflow), wp.to_torch(d.time)
        self.overflow_flags = {flag.name.lower(): int(flag) for flag in mjw.OverflowType}
        self._kernel = _detect_kernel(wp)
        self._graphs, self._cuda_graph = None, cuda_graph and self.device.type == 'cuda'

    def set_pitch(self, rows, index):
        wp = self._wp
        for name, view in self.model_fields.items():
            view[rows] = self.bank[name][index]
        self.geom_xpos[rows[:, None], self._static[None]] = self._bank_xpos[index]
        self._geom_xmat[rows[:, None], self._static[None]] = self._bank_xmat[index]
        wp.to_torch(self._goal_lower)[rows], wp.to_torch(self._goal_upper)[rows] = self._bank_lower[index], self._bank_upper[index]
        wp.to_torch(self._field_upper)[rows] = self._bank_field[index]

    def restart(self, rows):
        self.time[rows] = 0.0            # float32: an unbounded clock would stop advancing after some hours

    def contacts(self):
        """(contacts in use, room for them), over all matches."""
        return int(self.data.nacon.numpy()[0]), int(self.data.naconmax)

    def _refresh(self):
        """mj_step1 without its clearing of the sensors: positions, contacts, velocities and their sensors
        for the state as it stands. The acceleration sensors keep the last solve's values, as in MuJoCo."""
        mjw, m, d = self._mjw, self.model, self.data
        mjw.fwd_position(m, d)
        mjw.sensor_pos(m, d)
        mjw.fwd_velocity(m, d)
        mjw.sensor_vel(m, d)

    def _substeps(self):
        """One control step, in envpool's order: solve and integrate (mj_step2), refresh (mj_step1), detect."""
        wp, mjw, m, d = self._wp, self._mjw, self.model, self.data
        for _ in range(self.substeps_count):
            mjw.step2(m, d)
            self._refresh()
            wp.launch(self._kernel, dim=self.num_matches, device=str(self.device),
                      inputs=[d.geom_xpos, self.ball_geom, self._goal_lower, self._goal_upper, self._field_upper],
                      outputs=[self._goals, self._off_court])

    def capture(self):
        """Record both passes as CUDA graphs. The state must be a valid one: the passes run once here."""
        if not self._cuda_graph:
            return
        wp = self._wp
        with wp.ScopedDevice(str(self.device)):
            self._substeps()                           # compile and allocate before the capture
            self._refresh()
            with wp.ScopedCapture() as steps:
                self._substeps()
            with wp.ScopedCapture() as refresh:
                self._refresh()
            self._graphs = (steps.graph, refresh.graph)

    def _run(self, which):
        wp = self._wp
        with wp.ScopedDevice(str(self.device)):
            if self._graphs is not None:
                wp.capture_launch(self._graphs[which])
            else:
                (self._substeps, self._refresh)[which]()

    def substeps(self):
        self._run(0)

    def refresh(self):
        self._run(1)


_KERNEL = []


def _detect_kernel(wp):
    """After a substep: the goal boxes that hold the ball's centre (accumulated over the control step), and
    whether the ball is outside the field lines (the last substep's answer stands)."""
    if _KERNEL:
        return _KERNEL[0]

    @wp.kernel
    def detect(geom_xpos: wp.array2d(dtype=wp.vec3), ball_geom: int, goal_lower: wp.array2d(dtype=wp.vec3),
               goal_upper: wp.array2d(dtype=wp.vec3), field_upper: wp.array(dtype=wp.vec3),
               goals: wp.array2d(dtype=wp.int32), off_court: wp.array(dtype=wp.int32)):
        world = wp.tid()
        ball = geom_xpos[world, ball_geom]
        for g in range(2):
            lo = goal_lower[world, g]
            hi = goal_upper[world, g]
            if lo[0] < ball[0] and ball[0] < hi[0] and lo[1] < ball[1] and ball[1] < hi[1] and lo[2] < ball[2] and ball[2] < hi[2]:
                goals[world, g] = 1
        f = field_upper[world]
        if -f[0] < ball[0] and ball[0] < f[0] and -f[1] < ball[1] and ball[1] < f[1]:
            off_court[world] = 0
        else:
            off_court[world] = 1

    _KERNEL.append(detect)
    return detect


class SoccerWarpSim:
    """`num_matches` soccer matches stepped together. See the module docstring for the contract.

    physics: 'warp' (the GPU, MuJoCo Warp) or 'mujoco' (the CPU reference; `noslip_iterations` then defaults
    to the model's own 5 and `threads` steps the matches in parallel)."""

    def __init__(self, num_matches, team_size=2, device='cuda:0', seed=0, pitch_scale=1.0, enable_field_box=False,
                 player_margin=-1.0, kickoff_prob=0.0, kickoff_ball_radius=0.0, terminate_on_goal=True,
                 max_episode_steps=1800, time_limit=45.0, keep_aspect_ratio=False, disable_walker_contacts=False,
                 pitch_grid=8, physics='warp', noslip_iterations=None, threads=1, nconmax=None, njmax=None,
                 cuda_graph=True):
        if not 0 <= kickoff_prob <= 1:
            raise ValueError('kickoff_prob must be between 0 and 1')
        if physics not in ('warp', 'mujoco'):
            raise ValueError(f"physics: 'warp' or 'mujoco', got {physics!r}")
        if physics == 'warp' and noslip_iterations:
            raise ValueError('MuJoCo Warp has no noslip pass; noslip_iterations needs physics: mujoco')
        self.num_matches, self.team_size, self.players = num_matches, team_size, 2 * team_size
        self.field_box, self.terminate_on_goal = bool(enable_field_box), bool(terminate_on_goal)
        self.kickoff_prob, self.kickoff_ball_radius, self.pitch_scale = kickoff_prob, kickoff_ball_radius, pitch_scale
        self.max_steps = min(int(max_episode_steps), int(math.ceil(time_limit / CONTROL_TIMESTEP - 1e-9)))
        substeps = round(CONTROL_TIMESTEP / PHYSICS_TIMESTEP)
        device = torch.device(device if physics == 'warp' else 'cpu')

        models, sizes = build_models(team_size, pitch_scale, enable_field_box, player_margin, pitch_grid, keep_aspect_ratio,
                                     disable_walker_contacts, 0 if physics == 'warp' else noslip_iterations)
        self.mj_models, self.mj_model = models, models[0]
        self.layout = lay = Layout(self.mj_model, team_size, device)
        m, p = num_matches, self.players
        if physics == 'warp':
            self.physics = WarpPhysics(models, m, substeps, lay, device, nconmax or 12 * p, njmax or 40 * p, cuda_graph)
        else:
            self.physics = MujocoPhysics(models, m, substeps, lay, threads)
        ph = self.physics
        self.device, self.dtype = ph.device, ph.dtype
        lay.limb_q0 = lay.limb_q0.to(self.dtype)
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        real = lambda x: torch.as_tensor(np.asarray(x), dtype=self.dtype, device=self.device)
        self.pitch_sizes = real(sizes)                                                  # (B, 2) half sizes
        site_pos = real(np.stack([mm.site_pos for mm in models]))                       # (B, nsite, 3)
        self.bank_arena = site_pos[:, lay.arena_sites]                                  # (B, 8, 3)
        self.bank_field = site_pos[:, lay.field_upper]                                  # (B, 3) field half sizes
        self.bank_goal_width = site_pos[:, lay.goal_sites[0, 1], 1]                     # (B,) goal half width
        field = self.pitch_sizes - 2 * (32.0 / 12)                                      # the goals are 32/12 deep
        self.bank_kickoff = torch.minimum(0.6 * self.pitch_sizes, field - BALL_RADIUS)  # (B, 2) spawn half sizes
        self.accelerometer = real(spawn_accelerometer(self.mj_model, lay))
        self.qpos0 = real(self.mj_model.qpos0)
        self.qpos, self.qvel, self.ctrl, self.sensordata = ph.qpos, ph.qvel, ph.ctrl, ph.sensordata
        self.xpos, self.xmat, self.cvel, self.geom_xpos = ph.xpos, ph.xmat, ph.cvel, ph.geom_xpos
        self.warmstart, self.goals, self.off_court = ph.warmstart, ph.goals, ph.off_court

        self.pitch = torch.zeros(m, dtype=torch.long, device=self.device)               # each match's pitch in the bank
        self.steps = torch.zeros(m, dtype=torch.long, device=self.device)
        self.done = torch.zeros(m, dtype=torch.bool, device=self.device)                # ended on the last step
        self.broken = torch.zeros(m, dtype=torch.bool, device=self.device)              # cut short by a blow-up on the last step
        self.kickoff_spawn = torch.zeros(m, dtype=torch.bool, device=self.device)
        self.prev_action = torch.zeros(m, p, ACTION_DIM, dtype=self.dtype, device=self.device)
        self.diverged = 0                                                               # matches cut short by a blow-up
        self.home = torch.arange(p, device=self.device) < team_size                     # (P,) bool
        self.side = torch.where(self.home, -1.0, 1.0).to(self.dtype)                    # a kick-off's own half
        self._upright = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=self.dtype, device=self.device)
        self.reset()
        if physics == 'warp':
            ph.capture()
            self.reset()

    # --- the game ------------------------------------------------------------------------------------------

    def _uniform(self, *shape, low=-1.0, high=1.0):
        return torch.rand(*shape, generator=self.rng, dtype=self.dtype, device=self.device) * (high - low) + low

    def _set_pitch(self, rows):
        """Draw a pitch size for the matches `rows` and write its geometry into their model."""
        index = torch.randint(len(self.mj_models), (rows.numel(),), generator=self.rng, device=self.device)
        self.pitch[rows] = index
        self.physics.set_pitch(rows, index)

    def _clear(self, ball, xy, pitch):
        """(n,) bool: a drawn spawn keeps the players apart from each other, the ball and the goal posts."""
        gap = torch.cdist(xy, xy) + torch.eye(self.players, dtype=self.dtype, device=self.device) * 1e3
        ok = gap.amin(dim=(1, 2)) > PLAYER_CLEARANCE
        ok &= (xy - ball[:, None]).norm(dim=-1).amin(dim=1) > BALL_CLEARANCE
        post = torch.stack([self.bank_field[pitch, 0], self.bank_goal_width[pitch]], dim=1)      # (n, 2), mirrored
        ok &= (xy.abs() - post[:, None]).norm(dim=-1).amin(dim=1) > POST_CLEARANCE[0]
        ok &= (ball.abs() - post).norm(dim=-1) > POST_CLEARANCE[1]
        return ok

    def _spawn(self, rows):
        """Place the ball and the players of the matches `rows`: a kick-off with probability `kickoff_prob`
        (the ball on or near the centre spot, each team in its own half facing the spot), otherwise all
        uniform over the spawn range with uniform headings. Sets positions only; returns the kick-off mask."""
        n, p, lay = rows.numel(), self.players, self.layout
        pitch = self.pitch[rows]
        half = self.bank_kickoff[pitch]
        kickoff = torch.full((n,), self.kickoff_prob >= 1, dtype=torch.bool, device=self.device)
        if 0 < self.kickoff_prob < 1:
            kickoff = self._uniform(n, low=0.0) < self.kickoff_prob
        spot = torch.zeros(n, 2, dtype=self.dtype, device=self.device)
        if self.kickoff_ball_radius > 0:
            radius = self.kickoff_ball_radius * self._uniform(n, low=0.0).sqrt()
            angle = self._uniform(n, low=-math.pi, high=math.pi)
            spot = torch.stack([radius * angle.cos(), radius * angle.sin()], dim=1)
        zeros = lambda *shape: torch.zeros(*shape, dtype=self.dtype, device=self.device)
        ball, xy, heading = zeros(n, 2), zeros(n, p, 2), zeros(n, p)
        pending = torch.arange(n, device=self.device)
        for attempt in range(101):
            k, h, kick = pending.numel(), half[pending], kickoff[pending]
            b = torch.where(kick[:, None], spot[pending], self._uniform(k, 2) * h)
            x, y = self._uniform(k, p) * h[:, :1], self._uniform(k, p) * h[:, 1:]
            turn = self._uniform(k, p, low=-math.pi, high=math.pi)
            own_half = self.side * (0.25 * h[:, :1] + 0.75 * x.abs())
            x = torch.where(kick[:, None], own_half, x)
            # BoxHead's steer hinge turns clockwise and its forward axis is a quarter turn from the hinge zero
            turn = torch.where(kick[:, None], -torch.atan2(-y, -x) - math.pi / 2, turn)
            placed = torch.stack([x, y], dim=-1)
            ok = self._clear(b, placed, pitch[pending])
            if attempt == 100:
                ok[:] = True                    # envpool raises here; a crowded draw is kept instead
            took = pending[ok]
            ball[took], xy[took], heading[took] = b[ok], placed[ok], turn[ok]
            pending = pending[~ok]
            if pending.numel() == 0:
                break
        q = self.qpos
        q[rows, lay.ball_q:lay.ball_q + 2] = ball
        q[rows, lay.ball_q + 2] = 0.5
        q[rows, lay.ball_q + 3:lay.ball_q + 7] = self._upright
        root = torch.stack([xy[..., 0], xy[..., 1], torch.zeros_like(heading),
                            torch.atan2(heading.sin(), heading.cos())], dim=-1)             # (n, P, 4)
        q[rows[:, None, None], lay.root_q[None]] = root
        q[rows[:, None, None], lay.limb_q[None]] = lay.limb_q0[None].expand(n, -1, -1)
        v = self.qvel
        v[rows, lay.ball_d:lay.ball_d + 6] = 0.0
        v[rows[:, None, None], lay.root_d[None]] = 0.0
        return kickoff

    def _throw_in(self, rows):
        """The ball left the field: it comes back 70 to 90% of the way out from the centre, half a metre up."""
        lay = self.layout
        centre = self.geom_xpos[rows, lay.ball_geom, :2]
        if self.pitch_scale < 1:
            limit = self.bank_field[self.pitch[rows], :2]
            centre = torch.maximum(torch.minimum(centre, limit), -limit)
        self.qpos[rows, lay.ball_q:lay.ball_q + 2] = centre * self._uniform(rows.numel(), 2, low=0.7, high=0.9)
        self.qpos[rows, lay.ball_q + 2] = 0.5
        self.qpos[rows, lay.ball_q + 3:lay.ball_q + 7] = self._upright
        self.qvel[rows, lay.ball_d:lay.ball_d + 6] = 0.0

    def _after_placement(self, rows):
        """The placed state's positions, velocities and sensors; a resting accelerometer for the placed."""
        self.physics.refresh()
        slots = self.layout.sensors['sensors_accelerometer']
        self.sensordata[rows[:, None, None], slots[None]] = self.accelerometer
        self.warmstart[rows] = 0.0

    @torch.no_grad()
    def reset(self):
        """Start every match anew. Returns the observation dict, (M, P, d) per key."""
        rows = torch.arange(self.num_matches, device=self.device)
        self._restart(rows)
        self.done[:] = False
        self._after_placement(rows)
        return self.observe()

    def _restart(self, rows):
        """A new episode for the matches `rows`: a new pitch, the model's rest state, a spawn."""
        self._set_pitch(rows)
        self.physics.restart(rows)
        self.qpos[rows], self.qvel[rows] = self.qpos0, 0.0
        self.steps[rows] = 0
        self.prev_action[rows] = 0.0
        self.goals[rows], self.off_court[rows] = 0, 0
        self.kickoff_spawn[rows] = self._spawn(rows)

    @torch.no_grad()
    def step(self, actions):
        """actions: (M, P, 3) in [-1, 1], home players first. Returns (obs, reward (M, P), terminated (M,),
        truncated (M,)); reward is +1 for the scoring team's players and -1 for the others on a goal."""
        m, lay = self.num_matches, self.layout
        resetting = self.done.clone()
        actions = actions.to(self.dtype)
        self.ctrl[:] = actions.reshape(m, -1)
        self.prev_action[:] = actions
        # the ball left the field on the last step (never with the field box, which skips that detector);
        # a ball just placed by a kick-off is left where it is
        throw_in = (self.off_court != 0) & ~self.kickoff_spawn & ~resetting
        self.kickoff_spawn[:] = False
        if not self.field_box and throw_in.any():
            self._throw_in(throw_in.nonzero().squeeze(1))
            self.physics.refresh()
        self.goals.zero_()
        self.physics.substeps()
        if self.field_box:
            self.off_court.zero_()
        self.steps += 1

        # a blow-up: a state that is not finite, or a velocity no play reaches (the ball spins at a few hundred
        # rad/s at most). The match is cut short and nothing in it counts: its sensors can read anything.
        broken = ~(torch.isfinite(self.qpos).all(dim=1) & torch.isfinite(self.qvel).all(dim=1)) | (self.qvel.abs().amax(dim=1) > MAX_VELOCITY)
        self.broken = broken & ~resetting
        conceded_home, conceded_away = self.goals[:, 0] != 0, self.goals[:, 1] != 0
        scored = (conceded_home | conceded_away) & ~resetting & ~self.broken
        home_scored = ~conceded_home                                  # the home goal is checked first, as upstream
        sign = torch.where(self.home[None] == home_scored[:, None], 1.0, -1.0).to(self.dtype)
        reward = sign * scored[:, None]
        terminated = scored & self.terminate_on_goal
        truncated = (self.steps >= self.max_steps) & ~resetting
        if self.broken.any():
            self.diverged += int(self.broken.sum())
            truncated |= self.broken
        self.done = terminated | truncated

        respawn = (scored & ~terminated).nonzero().squeeze(1)
        restart = resetting.nonzero().squeeze(1)
        if respawn.numel():
            self.kickoff_spawn[respawn] = self._spawn(respawn)
        if restart.numel():
            self._restart(restart)
        placed = torch.cat([respawn, restart])
        if placed.numel():
            self._after_placement(placed)
        return self.observe(), reward, terminated, truncated

    def health(self, clear=True):
        """What went wrong in the physics since the last call: `diverged`, the matches cut short by a
        non-finite state (a running total), and per kind of overflow the number of matches it hit. `nefc`,
        `broadphase` and `narrowphase` mean dropped constraints or contacts (raise njmax or nconmax);
        `iterations` and `ls_iterations` mean a solve stopped at its iteration limit."""
        flags = self.physics.overflow
        report = {'diverged': self.diverged}
        for name, bit in self.physics.overflow_flags.items():
            count = int(((flags & bit) != 0).sum())
            if count:
                report[name] = count
        if clear:
            flags.zero_()
        return report

    # --- observations --------------------------------------------------------------------------------------

    def observe(self):
        """envpool's per-player observations as (M, P, d) tensors: the keys a policy reads and the two
        `stats_*` keys the reward shaping reads."""
        lay, sd = self.layout, self.sensordata
        root = lay.root_body
        obs = {key: sd[:, slots] for key, slots in lay.sensors.items()}
        obs['joints_pos'] = self.qpos[:, lay.limb_q[:, :1]]
        obs['joints_vel'] = self.qvel[:, lay.limb_d[:, :1]]
        origin, frame = self.xpos[:, root], self.xmat[:, root]                    # (M, P, 3), (M, P, 3, 3)
        obs['body_height'] = origin[..., 2:]
        obs['world_zaxis'] = frame[..., 2, :]
        obs['prev_action'] = self.prev_action
        # the pitch's landmarks in each player's frame; away players see the mirrored set
        sites = self.bank_arena[self.pitch]                                                         # (M, 8, 3)
        order = torch.arange(8, device=self.device)
        index = torch.where(self.home[:, None], order[None], (order[None] + 4) % 8)               # (P, 8)
        offset = sites[:, index] - origin[:, :, None]                                               # (M, P, 8, 3)
        ego3 = torch.einsum('mpki,mpij->mpkj', offset, frame)
        ego2 = torch.einsum('mpki,mpij->mpkj', offset[..., :2], frame[..., :2, :2])
        for k, key in enumerate(ARENA_KEYS):
            obs[key] = ego3[:, :, k] if k in (1, 5) else ego2[:, :, k]
        ball = self.geom_xpos[:, lay.ball_geom]                                                    # (M, 3)
        ball_velocity = sd[:, lay.ball_velocity]
        target = torch.where(self.home[None, :, None], sites[:, 5:6], sites[:, 1:2])               # the goal to score in
        to_goal = target - ball[:, None]
        to_goal = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        obs['stats_vel_ball_to_goal'] = (to_goal * ball_velocity[:, None]).sum(-1, keepdim=True)
        to_ball = ball[:, None] - origin                                                           # (M, P, 3)
        distance = to_ball.norm(dim=-1).reshape(-1, 2, self.team_size)
        nearest = torch.nn.functional.one_hot(distance.argmin(dim=-1), self.team_size).reshape(-1, self.players)
        heading = to_ball[..., :2] / (to_ball[..., :2].norm(dim=-1, keepdim=True) + 1e-7)
        speed = (heading * self.cvel[:, root, 3:5]).sum(-1)
        obs['stats_closest_vel_to_ball'] = (speed * nearest).unsqueeze(-1)
        return obs
