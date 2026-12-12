"""Reference motion for the soccer humanoid: clips of dm_control's CMU 2019 motion capture file, and the
per-frame observation the AMP discriminator reads.

The file was made for the very model the soccer humanoid is (`CMUHumanoidPositionControlled`), so a frame is a
state of that model: root position and quaternion, 56 joint angles in the model's joint order, and their
velocities (world linear velocity, angular velocity in the root's own frame, as MuJoCo's free joint has them).
Clips are sampled at 0.03 s.

The root body's axes: x sideways, y up, z forward. The heading is the direction of the z axis on the ground.

`amp_frame` is the one function that turns a state into the discriminator's frame, for the library and for
the simulator alike. A frame is 140 numbers, none of which depends on where the humanoid stands or faces:

    root height (1) | root rotation, heading removed, first two columns (6) | root linear velocity (3) and
    angular velocity (3) in the heading frame | joint angles (56) | joint velocities (56) | the positions of
    rradius, lradius, rfoot, lfoot, head relative to the root, in the heading frame (15)
"""

import torch

JOINTS = 56
APPENDAGES = 5                       # rradius, lradius, rfoot, lfoot, head
AMP_FRAME_DIM = 1 + 6 + 3 + 3 + JOINTS + JOINTS + 3 * APPENDAGES
MOTION_DT = 0.03
MIN_CLIP_FRAMES = 20


def default_path():
    from dm_control.locomotion.mocap import cmu_mocap_data
    return cmu_mocap_data.get_path_for_cmu(version='2019')


def quat_mul(a, b):
    """Hamilton product of wxyz quaternions."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], dim=-1)


def yaw_quat(angle):
    """The wxyz quaternion of a turn by `angle` about the world's z axis."""
    zero = torch.zeros_like(angle)
    return torch.stack([(0.5 * angle).cos(), zero, zero, (0.5 * angle).sin()], dim=-1)


def quat_to_mat(q):
    """(..., 3, 3) rotation matrix of a wxyz quaternion; its columns are the body's axes in the world."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1).reshape(*q.shape[:-1], 3, 3)


def heading_of_mat(rot):
    """The angle about world z of the root's forward (z) axis, from its rotation matrix."""
    return torch.atan2(rot[..., 1, 2], rot[..., 0, 2])


def heading_of(root_quat):
    return heading_of_mat(quat_to_mat(root_quat))


def amp_frame_from_mat(height, rot, lin_vel_world, ang_vel_local, joints, joints_vel, appendages_root):
    """As `amp_frame`, from the root's height and rotation matrix."""
    heading = heading_of_mat(rot)
    c, s = heading.cos(), heading.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    to_heading = torch.stack([c, s, zero, -s, c, zero, zero, zero, one], dim=-1).reshape(*c.shape, 3, 3)    # Rh^T
    local = to_heading @ rot                                                     # root axes in the heading frame
    lead = local.shape[:-2]
    appendages = appendages_root.reshape(*lead, APPENDAGES, 3)
    return torch.cat([height.unsqueeze(-1),
                      local[..., :, 0], local[..., :, 1],
                      (to_heading @ lin_vel_world.unsqueeze(-1)).squeeze(-1),
                      (local @ ang_vel_local.unsqueeze(-1)).squeeze(-1),
                      joints, joints_vel,
                      (appendages @ local.transpose(-1, -2)).reshape(*lead, 3 * APPENDAGES)], dim=-1)


def amp_frame(root_pos, root_quat, lin_vel_world, ang_vel_local, joints, joints_vel, appendages_root):
    """The discriminator's frame (..., 140) of a humanoid state; see the module docstring. `appendages_root`
    is (..., 15): the five appendages relative to the root, in the root's own frame."""
    return amp_frame_from_mat(root_pos[..., 2], quat_to_mat(root_quat), lin_vel_world, ang_vel_local, joints,
                              joints_vel, appendages_root)


class MotionLibrary:
    """Clips of the CMU file as tensors, frame after frame, clip after clip.

    `clips` names them outright; otherwise the rule keeps every clip of `subjects` that moves (mean horizontal
    root speed at least `min_mean_speed`), stays upright (root never below `min_root_height`) and has at least
    20 frames."""

    FIELDS = ('position', 'quaternion', 'velocity', 'angular_velocity', 'joints', 'joints_velocity', 'appendages')

    def __init__(self, subjects=('009', '016', '035', '127'), clips=None, min_mean_speed=0.7, min_root_height=0.7,
                 path=None, device='cpu', dtype=torch.float32):
        import h5py
        import numpy as np
        self.path, self.dt = path or default_path(), MOTION_DT
        names, parts = [], []
        if clips is None and not all(isinstance(subject, str) for subject in subjects):
            raise ValueError(f'subjects are names such as "016": quote them in YAML, where 016 is the number 14; got {list(subjects)}')
        with h5py.File(self.path, 'r') as file:
            if clips is None:
                found = {name.split('_')[1] for name in file.keys()}
                unknown = [subject for subject in subjects if subject not in found]
                if unknown:
                    raise ValueError(f'the motion file has no clip of the subjects {unknown}')
            if clips is not None:
                missing = [name for name in clips if name not in file]
                if missing:
                    raise ValueError(f'the motion file has no clip named {missing}')
            wanted = list(clips) if clips is not None else sorted(
                name for name in file.keys() if name.split('_')[1] in set(subjects))
            for name in wanted:
                walker = file[name]['walkers']['walker_0']
                clip = {field: np.asarray(walker[field], dtype=np.float64).T for field in self.FIELDS}
                if clips is None:
                    speed = np.linalg.norm(clip['velocity'][:, :2], axis=1).mean()
                    if (len(clip['position']) < MIN_CLIP_FRAMES or speed < min_mean_speed
                            or clip['position'][:, 2].min() < min_root_height):
                        continue
                names.append(name)
                parts.append(clip)
        if not names:
            raise ValueError(f'the rule selects no clip: subjects {tuple(subjects)}, min_mean_speed {min_mean_speed}, '
                             f'min_root_height {min_root_height}')
        self.names = names
        device = torch.device(device)
        whole = {field: torch.as_tensor(np.concatenate([p[field] for p in parts]), dtype=torch.float64) for field in self.FIELDS}
        frames = amp_frame(whole['position'], whole['quaternion'], whole['velocity'], whole['angular_velocity'],
                           whole['joints'], whole['joints_velocity'], whole['appendages'])
        rot = quat_to_mat(whole['quaternion'])
        head = whole['position'][:, 2] + (rot @ whole['appendages'].reshape(-1, APPENDAGES, 3)[:, 4, :, None])[:, 2, 0]
        self.min_head_height, self.min_root_height_seen = float(head.min()), float(whole['position'][:, 2].min())
        to = lambda x: x.to(device=device, dtype=dtype)
        self.root_pos, self.root_quat = to(whole['position']), to(whole['quaternion'])
        self.lin_vel, self.ang_vel = to(whole['velocity']), to(whole['angular_velocity'])
        self.joints, self.joints_vel, self.appendages = to(whole['joints']), to(whole['joints_velocity']), to(whole['appendages'])
        self.frames = to(frames)
        lengths = torch.tensor([len(p['position']) for p in parts], dtype=torch.long)
        self.clip_length = lengths.to(device)
        self.clip_start = (torch.cumsum(lengths, 0) - lengths).to(device)
        self.frame_clip = torch.repeat_interleave(torch.arange(len(names)), lengths).to(device)
        self.device, self.dtype = device, dtype

    def __len__(self):
        return self.frames.shape[0]

    def sample_frames(self, n, generator, min_history=0):
        """(n,) frame indices: a clip drawn uniformly, then one of its frames that has at least `min_history`
        frames before it in the clip."""
        room = self.clip_length - min_history
        if int(room.min()) <= 0:
            short = self.names[int(room.argmin())]
            raise ValueError(f'clip {short} ({int(self.clip_length.min())} frames) is shorter than a history of '
                             f'{min_history} frames plus one')
        where = generator.device
        clip = torch.randint(len(self.names), (n,), generator=generator, device=where).to(self.device)
        u = torch.rand(n, generator=generator, device=where, dtype=torch.float64).to(self.device)
        offset = (u * room[clip]).long().clamp(max=room[clip] - 1) + min_history
        return self.clip_start[clip] + offset

    def windows(self, frame_index, steps):
        """(n, steps * 140): for each index the `steps` consecutive frames that end at it, oldest first."""
        frame_index = frame_index.to(self.device)
        offset = frame_index - self.clip_start[self.frame_clip[frame_index]]
        bad = offset < steps - 1
        if bad.any():
            first = int(bad.nonzero()[0])
            raise ValueError(f'frame {int(offset[first])} of clip {self.names[int(self.frame_clip[frame_index[first]])]} '
                             f'has fewer than {steps - 1} frames before it')
        span = torch.arange(1 - steps, 1, device=self.device)
        return self.frames[frame_index[:, None] + span[None]].reshape(frame_index.shape[0], steps * AMP_FRAME_DIM)

    def sample_windows(self, n, steps, generator):
        return self.windows(self.sample_frames(n, generator, min_history=steps - 1), steps)
