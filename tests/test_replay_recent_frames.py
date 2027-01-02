"""`replay_recent_frames` of the memory-efficient replay: newer transitions are sampled more often."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_sac_asymmetric_critic import TwoViews, trained_agent

from rl_games.common.experience import MemoryEfficientReplayBuffer


def filled(num_envs, steps, capacity, recent_frames, n_step=3):
    """obs = the env step, action = the env."""
    replay = MemoryEfficientReplayBuffer((1,), (1,), capacity, 'cpu', num_envs, n_step=n_step, recent_frames=recent_frames)
    zeros = torch.zeros(num_envs, 1)
    for step in range(steps):
        replay.add(torch.full((num_envs, 1), float(step)), torch.arange(num_envs).float().unsqueeze(1), zeros,
                   torch.full((num_envs, 1), step + 1.0), zeros, zeros)
    return replay


@pytest.mark.parametrize('num_envs, steps, capacity, recent_frames', [
    (64, 300, 64 * 1000, 64 * 500),   # not yet full, younger than the window
    (64, 1700, 64 * 1000, 64 * 200),  # full ring, most rows older than the window
    (50, 400, 50 * 90 + 7, 50 * 30),  # the ring's end cuts an env step in two
    (4096, 9, 4096 * 20, 2_000_000),  # right after the start of a large run
])
def test_the_weight_falls_with_age_to_a_tenth(num_envs, steps, capacity, recent_frames):
    torch.manual_seed(0)
    replay = filled(num_envs, steps, capacity, recent_frames)
    draws = [replay.sample_batch(100_000) for _ in range(20)]
    step, next_step, env = (torch.cat([d[k][:, 0] for d in draws]).long().numpy() for k in ('obs', 'next_obs', 'action'))
    assert (next_step - step == 3).all()

    # the formula, row by row: 1 for the newest, falling in a straight line to 0.1, where it stays
    rows = replay.size - 3 * num_envs
    weight = np.maximum(0.1, 1 - (np.arange(rows) + 0.5) / recent_frames)
    newest = step.max()
    of_step = np.add.reduceat(weight, np.arange(0, rows, num_envs))
    want = of_step / of_step.sum()
    got = np.bincount(newest - step, minlength=len(want)) / len(step)
    assert len(got) == len(want)
    sigma = np.sqrt(want * (1 - want) / len(step))
    assert (np.abs(got - want) < 5 * sigma).all(), np.abs(got - want).max()
    share = np.bincount(env, minlength=num_envs) / len(env) * num_envs
    assert abs(share - 1).max() < 6 * np.sqrt(num_envs / len(env)) + 2 / (rows / num_envs)


def test_zero_is_uniform_and_the_default():
    replay = filled(64, 200, 64 * 1000, 0)
    torch.manual_seed(0)
    got = replay.sample_batch(1000)['obs']
    torch.manual_seed(0)
    rows = torch.randint(0, replay.size - 3 * 64, (1000,))
    torch.testing.assert_close(got[:, 0], (rows // 64).float())


def test_the_config_key_reaches_the_replay(tmp_path):
    agent = trained_agent(tmp_path, TwoViews(6), 'flash', replay_memory_efficient=True, replay_recent_frames=100)
    assert agent.replay_buffer.recent_frames == 100
    with pytest.raises(ValueError, match='replay_recent_frames needs replay_memory_efficient'):
        trained_agent(tmp_path, TwoViews(6), 'flash', replay_recent_frames=100)
    with pytest.raises(ValueError, match='replay_recent_frames must be >= 0'):
        trained_agent(tmp_path, TwoViews(6), 'flash', replay_memory_efficient=True, replay_recent_frames=-100)
