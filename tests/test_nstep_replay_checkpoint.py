import io

import pytest
import torch

from rl_games.common.experience import VectorizedReplayBuffer


def make_buffer(n_step=3, gamma=0.5):
    return VectorizedReplayBuffer((2,), (1,), 8, 'cpu', num_heads=2,
                                  n_step=n_step, gamma=gamma)


def add_step(buffer, step):
    env = torch.arange(3, dtype=torch.float32)
    obs = torch.stack((torch.full_like(env, step), env), dim=-1)
    reward = torch.stack((env + step + 1, 2 * env - step), dim=-1)
    terminated = torch.tensor([step == 1, False, step == 5])
    truncated = torch.tensor([False, step == 2, False])
    next_obs = obs + torch.tensor([1, 0])
    next_obs[truncated, 0] = step + 0.5
    live = torch.tensor([step != 2, step != 3, True])
    if buffer.n_step == 1:
        terminated = terminated.unsqueeze(-1)
        truncated = truncated.unsqueeze(-1)
    buffer.add(obs, env.unsqueeze(-1) + step, reward, next_obs,
               terminated, truncated, live=live if buffer.n_step > 1 else None)


def checkpoint(buffer):
    stream = io.BytesIO()
    torch.save(buffer.state_dict(), stream)
    stream.seek(0)
    return torch.load(stream, weights_only=True)


def assert_same_transitions(actual, expected):
    assert actual.idx == expected.idx
    assert actual.full == expected.full
    end = actual.capacity if actual.full else actual.idx
    for name in ('obses', 'next_obses', 'actions', 'rewards', 'dones', 'truncated', 'discounts'):
        left, right = getattr(actual, name), getattr(expected, name)
        if left is not None:
            torch.testing.assert_close(left[:end], right[:end], rtol=0, atol=0)


@pytest.mark.parametrize('saved_after', [1, 2, 4, 6])
def test_nstep_checkpoint_continues_the_same_transition_stream(saved_after):
    uninterrupted = make_buffer()
    for step in range(saved_after):
        add_step(uninterrupted, step)
    restored = make_buffer()
    restored.load_state_dict(checkpoint(uninterrupted))

    for step in range(saved_after, saved_after + 4):
        add_step(uninterrupted, step)
        add_step(restored, step)
        assert_same_transitions(restored, uninterrupted)


def test_restoring_replaces_the_pending_window_of_an_existing_buffer():
    original = make_buffer()
    add_step(original, 0)
    saved = checkpoint(original)
    add_step(original, 1)
    add_step(original, 2)

    original.load_state_dict(saved)
    expected = make_buffer()
    for step in range(3):
        add_step(expected, step)
        if step:
            add_step(original, step)
    assert_same_transitions(original, expected)


def test_loading_a_legacy_checkpoint_discards_unsaved_pending_steps():
    one = make_buffer(n_step=1)
    add_step(one, 0)
    saved = checkpoint(one)
    restored = make_buffer()
    add_step(restored, 9)
    add_step(restored, 10)

    restored.load_state_dict(saved)
    fresh = make_buffer()
    fresh.load_state_dict(saved)
    for step in range(1, 4):
        add_step(restored, step)
        add_step(fresh, step)
        assert_same_transitions(restored, fresh)


@pytest.mark.parametrize(('n_step', 'gamma'), [(1, 0.5), (2, 0.5), (3, 0.9)])
def test_pending_checkpoint_rejects_incompatible_return_parameters(n_step, gamma):
    original = make_buffer()
    add_step(original, 0)
    restored = make_buffer(n_step=n_step, gamma=gamma)
    with pytest.raises(ValueError, match='n_step.*gamma'):
        restored.load_state_dict(checkpoint(original))
    assert not restored.can_sample()
