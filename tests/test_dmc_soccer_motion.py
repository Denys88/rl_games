"""The CMU motion library and the discriminator's frame observation."""

import math
import os

import pytest
import torch

pytest.importorskip('h5py')
pytest.importorskip('dm_control')

from rl_games.envs import dmc_soccer_motion as motion_module                   # noqa: E402
from rl_games.envs.dmc_soccer_motion import AMP_FRAME_DIM, MotionLibrary, amp_frame, quat_mul, yaw_quat   # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(motion_module.default_path()), reason='needs the CMU 2019 mocap file')


@pytest.fixture(scope='module')
def library():
    return MotionLibrary(subjects=('009', '016'), dtype=torch.float64)


def test_rule_keeps_runs_and_drops_standing(library):
    assert 'CMU_009_01' in library.names and 'CMU_016_45' in library.names
    assert 'CMU_016_01' not in library.names                  # a jump on the spot
    assert int(library.clip_length.min()) >= 20
    assert library.frames.shape == (int(library.clip_length.sum()), AMP_FRAME_DIM)
    assert library.min_head_height > 1.1 and library.min_root_height_seen >= 0.7


def test_frame_layout(library):
    i = int(library.clip_start[library.names.index('CMU_009_01')]) + 10
    frame = library.frames[i]
    assert frame.shape == (140,)
    assert frame[0] == library.root_pos[i, 2]
    assert frame[7] > 2.5 and frame[8].abs() < 1.0             # runs forward in its own heading frame
    assert torch.equal(frame[13:69], library.joints[i])
    assert torch.equal(frame[69:125], library.joints_vel[i])
    head = frame[125:140].reshape(5, 3)[4]
    assert 0.3 < head[2] < 0.8                                 # the head is above the root


def test_frame_does_not_depend_on_heading_or_place(library):
    i = torch.arange(0, 200, 7)
    g = torch.Generator().manual_seed(0)
    angle = (torch.rand(len(i), generator=g, dtype=torch.float64) * 2 - 1) * math.pi
    turn = yaw_quat(angle)
    c, s = angle.cos(), angle.sin()
    v = library.lin_vel[i]
    turned_v = torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], dim=1)
    moved = library.root_pos[i] + torch.tensor([3.0, -7.0, 0.0], dtype=torch.float64)
    out = amp_frame(moved, quat_mul(turn, library.root_quat[i]), turned_v, library.ang_vel[i], library.joints[i],
                    library.joints_vel[i], library.appendages[i])
    assert torch.allclose(out, library.frames[i], atol=1e-9)


def test_windows_end_at_the_frame_and_stay_in_the_clip(library):
    g = torch.Generator().manual_seed(1)
    index = library.sample_frames(4000, g, min_history=9)
    offset = index - library.clip_start[library.frame_clip[index]]
    assert int(offset.min()) == 9                              # never closer than 9 frames to the clip's start...
    assert (offset < library.clip_length[library.frame_clip[index]]).all()
    assert len(torch.unique(library.frame_clip[index])) == len(library.names)      # ...and every clip is drawn
    windows = library.windows(index[:50], 10)
    assert windows.shape == (50, 1400)
    for k in range(10):
        assert torch.equal(windows[:, 140 * k:140 * (k + 1)], library.frames[index[:50] - 9 + k])
    assert library.sample_windows(64, 10, g).shape == (64, 1400)


def test_clips_are_drawn_evenly_not_frames(library):
    g = torch.Generator().manual_seed(2)
    counts = torch.bincount(library.frame_clip[library.sample_frames(20000, g)], minlength=len(library.names)).double()
    assert counts.max() / counts.min() < 1.6                   # the 530-frame walk is not drawn 15 times more often


def test_short_clip_and_empty_rule_raise(library):
    with pytest.raises(ValueError, match='no clip'):
        MotionLibrary(subjects=('009',), min_mean_speed=50.0)
    start = int(library.clip_start[3])
    with pytest.raises(ValueError, match=library.names[3]):
        library.windows(torch.tensor([start + 4]), 10)
    with pytest.raises(ValueError, match='shorter'):
        library.sample_frames(4, torch.Generator().manual_seed(0), min_history=10000)


def test_subjects_that_are_not_names_or_match_nothing_raise():
    with pytest.raises(ValueError, match='quote'):
        MotionLibrary(subjects=['009', 14])                   # YAML reads an unquoted 016 as the number 14
    with pytest.raises(ValueError, match='999'):
        MotionLibrary(subjects=('009', '999'))
