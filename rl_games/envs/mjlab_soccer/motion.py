"""Reference motion for the G1: the LAFAN1 clips Unitree retargeted to it, as the AMP discriminator sees them.

A clip file is a CSV at 30 frames a second: root position (3), root quaternion (x, y, z, w), 29 joint angles in
the order of mjlab's G1 model. Clips are resampled to the control rate (50 Hz), velocities come from central
differences, and the positions of the key bodies from forward kinematics on mjlab's G1 model.

The discriminator's frame (`amp_frame`, 86 numbers) follows MimicKit: root height (1), the root's orientation
with its heading taken out (its x and y axes, 6), the root's linear and angular velocity in the heading frame
(3 + 3), joint angles (29), joint speeds (29), the key bodies relative to the root in the heading frame (15).
The heading is the direction of the pelvis' x axis on the floor.

Clips belong to sets (`locomotion`, `get_up`). A set may ask for a minimum root height: frames below it are
cut out and the clip falls into pieces; a window never spans two pieces.
"""

import glob
import hashlib
import os

import numpy as np
import torch

from rl_games.envs.dmc_soccer_motion import quat_to_mat

DEFAULT_DIRECTORY = '/mnt/d/ubuntu/git/supermimic_ref/data/lafan1_retarget/g1'
DEFAULT_SETS = {'locomotion': ('walk', 'run', 'sprint'), 'get_up': ('fallAndGetUp',)}
DEFAULT_MIN_ROOT_HEIGHT = {'locomotion': 0.6}        # three walk clips go down to the floor
SOURCE_FPS = 30
JOINTS = 29
KEY_BODIES = ('left_ankle_roll_link', 'right_ankle_roll_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link', 'torso_link')
AMP_FRAME_DIM = 1 + 6 + 3 + 3 + JOINTS + JOINTS + 3 * len(KEY_BODIES)
MIN_PIECE_FRAMES = 50
CACHE = os.path.expanduser('~/.cache/rl_games_g1_motion')


def heading_vector(rot):
    """(..., 2) where a pelvis with rotation matrix `rot` is heading, on the floor (not normalised): its x axis
    less that axis' vertical part times its z axis. Upright that is where it faces; lying on its front, where its
    head points; on its back, where its feet point. So the heading does not flip as a player goes down or
    wobbles on the floor, which the x axis alone does whenever it passes the vertical."""
    x, z = rot[..., :, 0], rot[..., :, 2]
    return (x - x[..., 2:3] * z)[..., :2]


def heading_of(root_quat):
    """The heading angle about the world's z of a root with this wxyz quaternion (see `heading_vector`)."""
    vector = heading_vector(quat_to_mat(root_quat))
    return torch.atan2(vector[..., 1], vector[..., 0])


def _to_heading(heading):
    c, s = heading.cos(), heading.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([c, s, zero, -s, c, zero, zero, zero, one], dim=-1).reshape(*c.shape, 3, 3)


def amp_frame(root_pos, root_quat, lin_vel_w, ang_vel_w, joint_pos, joint_vel, key_pos_w):
    """The discriminator's frame (..., 86) of a G1 state. Velocities and `key_pos_w` (..., 5, 3) are in the
    world; the quaternion is w, x, y, z."""
    rot = quat_to_mat(root_quat)
    vector = heading_vector(rot)
    to_heading = _to_heading(torch.atan2(vector[..., 1], vector[..., 0]))
    local = to_heading @ rot
    turn = lambda v: (to_heading @ v.unsqueeze(-1)).squeeze(-1)
    key = (to_heading.unsqueeze(-3) @ (key_pos_w - root_pos.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    return torch.cat([root_pos[..., 2:3], local[..., :, 0], local[..., :, 1], turn(lin_vel_w), turn(ang_vel_w),
                      joint_pos, joint_vel, key.reshape(*key.shape[:-2], 3 * len(KEY_BODIES))], dim=-1)


def _slerp(a, b, t):
    """Between unit quaternions `a` and `b` (n, 4) at fractions `t` (n,)."""
    dot = (a * b).sum(axis=1)
    b = np.where(dot[:, None] < 0, -b, b)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    angle = np.arccos(dot)
    near = angle < 1e-6
    sin = np.where(near, 1.0, np.sin(angle))
    wa = np.where(near, 1.0 - t, np.sin((1.0 - t) * angle) / sin)
    wb = np.where(near, t, np.sin(t * angle) / sin)
    out = wa[:, None] * a + wb[:, None] * b
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def _quat_mul(a, b):
    aw, ax, ay, az = a.T
    bw, bx, by, bz = b.T
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=1)


def _angular_velocity(quat, dt):
    """World angular velocity (n, 3) of a quaternion track (n, 4; wxyz) by central differences."""
    ahead, behind = np.concatenate([quat[1:], quat[-1:]]), np.concatenate([quat[:1], quat[:-1]])
    span = np.full(len(quat), 2 * dt)
    span[0] = span[-1] = dt
    delta = _quat_mul(ahead, behind * np.array([1.0, -1.0, -1.0, -1.0]))
    delta = np.where(delta[:, :1] < 0, -delta, delta)
    norm = np.linalg.norm(delta[:, 1:], axis=1)
    angle = 2 * np.arctan2(norm, delta[:, 0])
    axis = delta[:, 1:] / np.maximum(norm, 1e-12)[:, None]
    return axis * (angle / span)[:, None]


def _key_positions(root_pos, root_quat, joint_pos):
    """(n, 5, 3) the key bodies in the world, by forward kinematics on mjlab's G1."""
    import mujoco
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec
    model = get_spec().compile()
    data = mujoco.MjData(model)
    bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in KEY_BODIES]
    if model.nq != 7 + JOINTS or min(bodies) < 0:
        raise ValueError('mjlab\'s G1 is not the 29-joint model the clips were retargeted to')
    qpos = np.concatenate([root_pos, root_quat, joint_pos], axis=1)
    out = np.empty((len(qpos), len(bodies), 3))
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        out[i] = data.xpos[bodies]
    return out


def load_clip(path, fps=50.0):
    """One clip at `fps`, as a dict of arrays: root_pos, root_quat (wxyz), joint_pos, lin_vel, ang_vel (world),
    joint_vel, key_pos. Cached on disk."""
    stat = os.stat(path)
    tag = hashlib.sha1(f'{os.path.abspath(path)}|{stat.st_mtime_ns}|{stat.st_size}|{fps}|{KEY_BODIES}'.encode()).hexdigest()[:16]
    cached = os.path.join(CACHE, f'{os.path.splitext(os.path.basename(path))[0]}_{tag}.npz')
    if os.path.exists(cached):
        with np.load(cached) as data:
            return {key: data[key] for key in data.files}
    rows = np.loadtxt(path, delimiter=',')
    if rows.ndim != 2 or rows.shape[1] != 7 + JOINTS:
        raise ValueError(f'{path}: expected {7 + JOINTS} columns (root position, quaternion x y z w, {JOINTS} joints), got {rows.shape}')
    ratio = SOURCE_FPS / fps
    count = int(np.floor((len(rows) - 1) / ratio + 1e-9)) + 1
    at = np.arange(count) * ratio
    low = np.minimum(np.floor(at + 1e-9).astype(int), len(rows) - 2)
    part = np.clip(at - low, 0.0, 1.0)
    quat = rows[:, [6, 3, 4, 5]] / np.linalg.norm(rows[:, 3:7], axis=1, keepdims=True)
    mix = lambda track: (1.0 - part)[:, None] * track[low] + part[:, None] * track[low + 1]
    root_pos, joint_pos, root_quat = mix(rows[:, :3]), mix(rows[:, 7:]), _slerp(quat[low], quat[low + 1], part)
    dt = 1.0 / fps
    clip = {'root_pos': root_pos, 'root_quat': root_quat, 'joint_pos': joint_pos,
            'lin_vel': np.gradient(root_pos, dt, axis=0), 'ang_vel': _angular_velocity(root_quat, dt),
            'joint_vel': np.gradient(joint_pos, dt, axis=0), 'key_pos': _key_positions(root_pos, root_quat, joint_pos)}
    clip = {key: value.astype(np.float32) for key, value in clip.items()}
    os.makedirs(CACHE, exist_ok=True)
    np.savez(cached + '.tmp.npz', **clip)
    os.replace(cached + '.tmp.npz', cached)
    return clip


UPRIGHT_HEIGHT = 0.6            # root height from which a frame counts as standing (`min_upright_speed`)


class G1Motion:
    """The clips of `directory`, grouped into `sets` (name -> prefixes of clip file names).

    `min_root_height`: set -> metres; frames of that set below it are cut out. `min_forward_speed`: set -> m/s;
    frames of that set are cut out where the root's speed the way it is heading, averaged over a second, is
    below it (standing, turning on the spot, backing, stepping sideways). `min_upright_speed`: set -> m/s;
    frames of that set are cut out where the root is at least `UPRIGHT_HEIGHT` up and its speed over the
    ground, averaged over a second, is below it (standing about; lying and rising stay). `trim`: clip name -> (start,
    end) in seconds to keep. `weights`: clip-name prefix -> how much more often its frames are drawn.
    Per frame: `frames` (F, 86), `root_pos`, `root_quat`, `joint_pos`, `lin_vel`, `ang_vel`, `joint_vel`,
    `key_pos` (F, 5, 3), `clip_of`, `set_of`, `piece_of` (F,).
    """

    FIELDS = ('root_pos', 'root_quat', 'joint_pos', 'lin_vel', 'ang_vel', 'joint_vel', 'key_pos')

    def __init__(self, directory=DEFAULT_DIRECTORY, sets=None, device='cpu', fps=50.0, trim=None, min_root_height=None, weights=None,
                 min_forward_speed=None, min_upright_speed=None):
        sets = dict(DEFAULT_SETS if sets is None else sets)
        heights = dict(DEFAULT_MIN_ROOT_HEIGHT if min_root_height is None else min_root_height)
        trim, weights, forward_speeds = dict(trim or {}), dict(weights or {}), dict(min_forward_speed or {})
        upright_speeds = dict(min_upright_speed or {})
        files = {os.path.splitext(os.path.basename(path))[0]: path for path in sorted(glob.glob(os.path.join(directory, '*.csv')))}
        self.set_names, self.clip_names, self.fps, self.device = tuple(sets), [], float(fps), torch.device(device)
        parts = {key: [] for key in self.FIELDS + ('clip_of', 'set_of', 'piece_of', 'piece_start', 'weight')}
        pieces = total = 0
        for set_index, (set_name, prefixes) in enumerate(sets.items()):
            for prefix in prefixes:
                names = [name for name in files if name.startswith(prefix)]
                if not names:
                    raise ValueError(f'no clip in {directory} starts with {prefix!r} (set {set_name!r})')
                for name in names:
                    clip = load_clip(files[name], fps)
                    keep = np.ones(len(clip['root_pos']), dtype=bool)
                    if name in trim:
                        index = np.arange(len(keep))
                        keep &= (index >= round(trim[name][0] * fps)) & (index <= round(trim[name][1] * fps))
                    if set_name in heights:
                        keep &= clip['root_pos'][:, 2] >= heights[set_name]
                    if set_name in forward_speeds:
                        heading = heading_of(torch.as_tensor(clip['root_quat'])).numpy()
                        forward = np.cos(heading) * clip['lin_vel'][:, 0] + np.sin(heading) * clip['lin_vel'][:, 1]
                        span = int(round(fps))
                        keep &= np.convolve(forward, np.ones(span) / span, mode='same') >= forward_speeds[set_name]
                    if set_name in upright_speeds:
                        span = int(round(fps))
                        speed = np.convolve(np.linalg.norm(clip['lin_vel'][:, :2], axis=-1), np.ones(span) / span, mode='same')
                        keep &= ~((clip['root_pos'][:, 2] >= UPRIGHT_HEIGHT) & (speed < upright_speeds[set_name]))
                    edges = np.flatnonzero(np.diff(np.concatenate([[False], keep, [False]]).astype(int)))
                    weight = max([w for p, w in weights.items() if name.startswith(p)], default=1.0)
                    clip_index = len(self.clip_names)
                    self.clip_names.append(name)
                    for start, stop in zip(edges[::2], edges[1::2]):
                        if stop - start < min(MIN_PIECE_FRAMES, keep.sum()):
                            continue
                        n = stop - start
                        for key in self.FIELDS:
                            parts[key].append(clip[key][start:stop])
                        parts['clip_of'].append(np.full(n, clip_index))
                        parts['set_of'].append(np.full(n, set_index))
                        parts['piece_of'].append(np.full(n, pieces))
                        parts['piece_start'].append(np.full(n, total))
                        parts['weight'].append(np.full(n, weight))
                        pieces, total = pieces + 1, total + n
        if total == 0:
            raise ValueError(f'no frames left of the clips in {directory}')
        for key in self.FIELDS:
            setattr(self, key, torch.as_tensor(np.concatenate(parts[key]), dtype=torch.float32, device=self.device))
        for key in ('clip_of', 'set_of', 'piece_of', 'piece_start'):
            setattr(self, key, torch.as_tensor(np.concatenate(parts[key]), dtype=torch.long, device=self.device))
        self._weight = torch.as_tensor(np.concatenate(parts['weight']), dtype=torch.float64)
        self.frames = amp_frame(self.root_pos, self.root_quat, self.lin_vel, self.ang_vel, self.joint_pos, self.joint_vel, self.key_pos)
        self._draws = {}

    def __len__(self):
        return len(self.frames)

    def _draw(self, set_name, history):
        key = (set_name, history)
        if key not in self._draws:
            index = torch.arange(len(self), device='cpu')
            ok = (index - self.piece_start.cpu()) >= history - 1
            if set_name is not None:
                if set_name not in self.set_names:
                    raise ValueError(f'no set {set_name!r}; there are {self.set_names}')
                ok &= self.set_of.cpu() == self.set_names.index(set_name)
            if not ok.any():
                raise ValueError(f'no frame of set {set_name!r} has {history} frames of its piece behind it')
            index = index[ok]
            cdf = self._weight[ok].cumsum(0)
            self._draws[key] = (index, cdf / cdf[-1])
        return self._draws[key]

    def sample_states(self, n, generator, set_name=None, history=1):
        """(n,) frame indices of `set_name` (any set if None), each with `history - 1` frames of its piece before it."""
        index, cdf = self._draw(set_name, history)
        u = torch.rand(n, generator=generator, device=generator.device, dtype=torch.float64).cpu()
        return index[torch.searchsorted(cdf, u).clamp_max(len(index) - 1)].to(self.device)

    def windows_ending(self, index, steps):
        """(n, steps * 86): the `steps` frames that end at each of `index`, oldest first."""
        at = index[:, None] + torch.arange(1 - steps, 1, device=self.device)
        return self.frames[at].reshape(len(index), steps * AMP_FRAME_DIM)

    def sample_windows(self, n, steps, generator, set_name=None):
        return self.windows_ending(self.sample_states(n, generator, set_name, history=steps), steps)
