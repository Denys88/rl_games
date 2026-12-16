"""The G1 reference motion: LAFAN1 clips at 50 Hz, forward kinematics, the discriminator's frames."""
import math
import os

import numpy as np
import pytest
import torch

mjlab = pytest.importorskip('mjlab')
from importlib.metadata import version
if tuple(int(v) for v in version('mjlab').split('.')[:2]) < (1, 6):
    pytest.skip('the G1 soccer task needs mjlab 1.6 or newer', allow_module_level=True)

from rl_games.envs.dmc_soccer_motion import quat_mul, yaw_quat
from rl_games.envs.mjlab_soccer import motion as mo

CLIPS = mo.DEFAULT_DIRECTORY
if not os.path.isdir(CLIPS):
    pytest.skip(f'no LAFAN1 G1 clips in {CLIPS}', allow_module_level=True)


@pytest.fixture(scope='module')
def run_clip():
    return mo.G1Motion(CLIPS, {'one': ('run1_subject2',)}, 'cpu', min_root_height={})


@pytest.fixture(scope='module')
def library():
    return mo.G1Motion(CLIPS, None, 'cpu')


def test_clips_are_resampled_to_50_hz(run_clip):
    rows = np.loadtxt(os.path.join(CLIPS, 'run1_subject2.csv'), delimiter=',')
    assert len(rows) == 7135
    assert len(run_clip.frames) == math.floor((len(rows) - 1) / 30 * 50) + 1 == 11891
    assert run_clip.frames.shape[1] == mo.AMP_FRAME_DIM == 86
    for second in (1, 17, 100):                     # whole seconds fall on a row of both rates
        assert torch.allclose(run_clip.joint_pos[second * 50], torch.tensor(rows[second * 30, 7:], dtype=torch.float32), atol=1e-5)
        assert torch.allclose(run_clip.root_pos[second * 50], torch.tensor(rows[second * 30, :3], dtype=torch.float32), atol=1e-5)


def test_velocities_match_finite_differences(run_clip):
    # central differences summed over a second: the midpoints of the two ends, exactly
    start = 2000
    mid = lambda track, i: 0.5 * (track[i] + track[i - 1])
    walked = run_clip.lin_vel[start:start + 50].sum(dim=0) / 50
    assert (walked - (mid(run_clip.root_pos, start + 50) - mid(run_clip.root_pos, start))).norm() < 1e-3
    assert walked[:2].norm() > 0.5, 'a run clip: it moves in that second'
    turned = run_clip.joint_vel[start:start + 50].sum(dim=0) / 50
    assert (turned - (mid(run_clip.joint_pos, start + 50) - mid(run_clip.joint_pos, start))).abs().max() < 1e-3
    # the angular velocity: a root turned by it for one step lands on the next frame's orientation
    q0, q1, w = run_clip.root_quat[start], run_clip.root_quat[start + 1], run_clip.ang_vel[start]
    angle = w.norm() / 50
    step = torch.cat([angle.cos().reshape(1) if False else (angle / 2).cos().reshape(1), (angle / 2).sin() * w / w.norm()])
    assert (quat_mul(step[None], q0[None])[0] - q1).abs().max() < 0.01 or (quat_mul(step[None], q0[None])[0] + q1).abs().max() < 0.01


def test_csv_quaternion_order(library):
    walk = library.set_of == library.set_names.index('locomotion')
    up = mo.quat_to_mat(library.root_quat[walk])[:, 2, 2]             # the pelvis z axis against the world's
    assert (up > math.cos(math.radians(40))).float().mean() > 0.99, 'x, y, z, w in the file: read otherwise nobody is upright'


def test_amp_frame_is_heading_invariant(run_clip):
    i = torch.tensor([300, 4000, 9000])
    key = run_clip.key_pos[i]
    args = [run_clip.root_pos[i], run_clip.root_quat[i], run_clip.lin_vel[i], run_clip.ang_vel[i], run_clip.joint_pos[i], run_clip.joint_vel[i], key]
    frame = mo.amp_frame(*args)
    assert torch.allclose(frame, run_clip.frames[i], atol=1e-5)
    angle = torch.full((3,), 1.3)
    turn = yaw_quat(angle)
    rot = mo.quat_to_mat(turn)
    spin = lambda v: (rot @ v.unsqueeze(-1)).squeeze(-1)
    turned = mo.amp_frame(spin(args[0]), quat_mul(turn, args[1]), spin(args[2]), spin(args[3]), args[4], args[5],
                          (rot[:, None] @ key.unsqueeze(-1)).squeeze(-1))
    assert torch.allclose(turned, frame, atol=1e-4)
    raised = mo.amp_frame(args[0] + torch.tensor([0.0, 0.0, 0.1]), *args[1:6], key + torch.tensor([0.0, 0.0, 0.1]))
    assert torch.allclose(raised[:, 1:], frame[:, 1:], atol=1e-5) and torch.allclose(raised[:, 0], frame[:, 0] + 0.1)


def test_key_bodies_from_forward_kinematics(library):
    assert mo.KEY_BODIES == ('left_ankle_roll_link', 'right_ankle_roll_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link', 'torso_link')
    walk = library.set_of == library.set_names.index('locomotion')
    ankles = library.key_pos[walk][:, :2, 2]
    below = library.root_pos[walk][:, 2:3] - ankles
    assert ((below > 0.4) & (below < 0.9)).float().mean() > 0.98
    lowest = ankles.amin(dim=1)
    assert ((lowest > -0.03) & (lowest < 0.2)).float().mean() > 0.98, 'a foot on the floor: the joints are in the model\'s order'


def test_sets(library):
    assert library.set_names == ('locomotion', 'get_up')
    names = [library.clip_names[c] for c in library.clip_of.unique().tolist()]
    assert sum(n.startswith('walk') for n in names) == 12 and sum(n.startswith('run') for n in names) == 4
    assert sum(n.startswith('sprint') for n in names) == 2 and sum(n.startswith('fallAndGetUp') for n in names) == 6
    assert len(names) == 24
    loco = library.set_of == 0
    assert library.root_pos[loco][:, 2].min() >= 0.6, 'the walk clips that go to the floor are cut there'
    assert library.root_pos[~loco][:, 2].min() < 0.3, 'the get-up clips do lie down'


def test_windows_stay_inside_one_piece(library):
    g = torch.Generator().manual_seed(3)
    for name in ('locomotion', 'get_up', None):
        index = library.sample_states(4096, g, name, history=10)
        steps = index[:, None] + torch.arange(-9, 1)
        assert (library.piece_of[steps] == library.piece_of[index][:, None]).all()
        if name:
            assert (library.set_of[index] == library.set_names.index(name)).all()
        windows = library.windows_ending(index, 10)
        assert windows.shape == (4096, 860) and torch.equal(windows[:, -86:], library.frames[index])
        assert torch.equal(windows[:, :86], library.frames[index - 9])
    sampled = library.sample_windows(256, 10, g, 'get_up')
    assert sampled.shape == (256, 860) and torch.isfinite(sampled).all()


def test_weights_and_trim():
    heavy = mo.G1Motion(CLIPS, {'locomotion': ('walk1_subject1', 'sprint1_subject2')}, 'cpu', weights={'sprint': 9.0})
    g = torch.Generator().manual_seed(0)
    index = heavy.sample_states(20000, g, 'locomotion')
    share = (torch.tensor([heavy.clip_names[c].startswith('sprint') for c in heavy.clip_of[index].tolist()])).float().mean()
    plain = (torch.tensor([n.startswith('sprint') for n in [heavy.clip_names[c] for c in heavy.clip_of.tolist()]])).float().mean()
    assert share > plain + 0.2
    cut = mo.G1Motion(CLIPS, {'one': ('run1_subject2',)}, 'cpu', min_root_height={}, trim={'run1_subject2': (10.0, 20.0)})
    assert len(cut.frames) == 501
    with pytest.raises(ValueError, match='no clip'):
        mo.G1Motion(CLIPS, {'one': ('no_such_clip',)}, 'cpu')


def test_heading_does_not_flip_when_the_player_goes_down():
    """Falling on its front or on its back, and rolling a little over, the heading stays where it was."""
    from rl_games.envs.dmc_soccer_motion import quat_mul, yaw_quat
    yaw = 0.7
    for sign in (1.0, -1.0):
        pitch = sign * torch.linspace(0.0, math.radians(110.0), 111)
        about_y = torch.stack([(pitch / 2).cos(), torch.zeros_like(pitch), (pitch / 2).sin(), torch.zeros_like(pitch)], dim=-1)
        heading = mo.heading_of(quat_mul(yaw_quat(torch.full_like(pitch, yaw)), about_y))
        assert (heading - yaw).abs().max() < 1e-4, (sign, heading)


def test_heading_of_an_upright_player_is_where_it_faces(run_clip):
    from rl_games.envs.dmc_soccer_motion import quat_to_mat
    rot = quat_to_mat(run_clip.root_quat)
    facing = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
    gap = (mo.heading_of(run_clip.root_quat) - facing + math.pi) % (2 * math.pi) - math.pi
    assert gap.abs().mean() < 0.03 and gap.abs().max() < 0.3


def test_min_forward_speed_keeps_only_frames_that_go_forward(library):
    """Half of the walk clips is standing, turning and backing; a set can be cut down to going forward."""
    moving = mo.G1Motion(CLIPS, None, 'cpu', min_forward_speed={'locomotion': 0.3})

    def forward(lib):
        sel = lib.set_of == 0
        heading = mo.heading_of(lib.root_quat[sel])
        return heading.cos() * lib.lin_vel[sel, 0] + heading.sin() * lib.lin_vel[sel, 1]

    assert (forward(library) < 0.3).float().mean() > 0.4, 'the uncut clips idle or back up much of the time'
    kept = forward(moving)
    assert (kept < 0.0).float().mean() < 0.03 and kept.mean() > 1.0
    assert 0.25 * (library.set_of == 0).sum() < len(kept) < 0.7 * (library.set_of == 0).sum()
    assert (moving.set_of == 1).sum() == (library.set_of == 1).sum(), 'the other sets are as they were'
    windows = moving.sample_windows(256, 10, torch.Generator().manual_seed(0), 'locomotion')
    assert windows.shape == (256, 10 * mo.AMP_FRAME_DIM)


def test_min_upright_speed_cuts_standing_about_but_keeps_the_floor(library):
    """The get-up clips also stand about between falls; cut, standing still is in no clip (as in MimicKit's
    single walking clip), while lying, rising and walking stay."""
    cut = mo.G1Motion(CLIPS, None, 'cpu', min_forward_speed={'locomotion': 0.3}, min_upright_speed={'get_up': 0.3})

    def idle_upright(lib):
        return (lib.root_pos[:, 2] >= 0.6) & (lib.lin_vel[:, :2].norm(dim=-1) < 0.15)

    def floor(lib):
        return ((lib.set_of == 1) & (lib.root_pos[:, 2] < 0.3)).sum()

    assert idle_upright(library).float().mean() > 0.1, 'the uncut clips stand still much of the time'
    assert idle_upright(cut).float().mean() < 0.02
    assert floor(cut) == floor(library), 'every frame on the floor is still there'
    assert (cut.set_of == 1).sum() < 0.9 * (library.set_of == 1).sum()
    assert cut.sample_windows(64, 10, torch.Generator().manual_seed(0), 'get_up').shape == (64, 10 * mo.AMP_FRAME_DIM)
