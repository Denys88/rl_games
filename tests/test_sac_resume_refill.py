"""SAC resumed from a checkpoint without a replay buffer: the restored policy first collects
`resume_refill_frames` frames (default: the warm-up length) and no update runs meanwhile.

Before, the first update ran on the first stored step: warm-up is keyed on the epoch number,
which the checkpoint restores."""

import pytest

from tests.test_critical_fixes import make_sac_pendulum_agent

ACTORS = 2          # frames per epoch (num_steps_per_episode is 1)
WARMUP_EPOCHS = 2   # num_warmup_frames 4


def trained_state(tmp_path, epochs=5, **config):
    """The full checkpoint state of a short run."""
    agent = make_sac_pendulum_agent(num_actors=ACTORS, num_warmup_frames=WARMUP_EPOCHS * ACTORS, max_epochs=epochs,
                                    train_dir=str(tmp_path / "first"), **config)
    agent.train()
    assert agent.epoch_num == epochs
    return agent.get_full_state_weights()


def resumed(tmp_path, state, epochs, **config):
    """A new agent restored from `state` and trained to `epochs`. Returns (agent, the epochs with
    an update, the epochs in which the policy acted, the stored rows at the first update)."""
    agent = make_sac_pendulum_agent(num_actors=ACTORS, num_warmup_frames=WARMUP_EPOCHS * ACTORS, max_epochs=epochs,
                                    train_dir=str(tmp_path / "second"), **config)
    agent.set_full_state_weights(state)
    updated, acted, stored = [], [], []
    update, act = agent.update, agent.act

    def counting_update(*args, **kwargs):
        if not updated:
            stored.append(agent.replay_buffer.idx)
        updated.append(agent.epoch_num)
        return update(*args, **kwargs)

    def counting_act(*args, **kwargs):
        acted.append(agent.epoch_num)
        return act(*args, **kwargs)

    agent.update, agent.act = counting_update, counting_act
    agent.train()
    return agent, sorted(set(updated)), sorted(set(acted)), stored


def test_a_resume_without_a_buffer_collects_the_warmup_length_first(tmp_path, capsys):
    state = trained_state(tmp_path)
    assert "replay_buffer" not in state
    capsys.readouterr()
    _, updated, acted, stored = resumed(tmp_path, state, epochs=9)
    assert updated == [8, 9], "epochs 6 and 7 refill the buffer (4 frames, the warm-up length)"
    assert acted == [6, 7, 8, 9], "the restored policy acts during the refill, not random actions"
    assert stored[0] >= WARMUP_EPOCHS * ACTORS
    assert "resume_refill_frames" in capsys.readouterr().out


def test_resume_refill_frames_sets_the_length(tmp_path):
    _, updated, _, _ = resumed(tmp_path, trained_state(tmp_path), epochs=10, resume_refill_frames=6)
    assert updated == [9, 10]


def test_zero_updates_from_the_first_stored_step_as_before(tmp_path):
    _, updated, _, _ = resumed(tmp_path, trained_state(tmp_path), epochs=7, resume_refill_frames=0)
    assert updated == [6, 7]


def test_a_checkpoint_with_its_buffer_is_not_refilled(tmp_path):
    state = trained_state(tmp_path, save_replay_buffer=True)
    assert "replay_buffer" in state
    _, updated, _, _ = resumed(tmp_path, state, epochs=7, save_replay_buffer=True)
    assert updated == [6, 7]


def test_a_fresh_run_updates_right_after_its_warmup(tmp_path):
    agent = make_sac_pendulum_agent(num_actors=ACTORS, num_warmup_frames=WARMUP_EPOCHS * ACTORS, max_epochs=4,
                                    train_dir=str(tmp_path))
    updated, update = [], agent.update

    def counting_update(*args, **kwargs):
        updated.append(agent.epoch_num)
        return update(*args, **kwargs)

    agent.update = counting_update
    agent.train()
    assert sorted(set(updated)) == [3, 4]


def test_a_negative_length_is_refused(tmp_path):
    with pytest.raises(ValueError, match="resume_refill_frames"):
        make_sac_pendulum_agent(resume_refill_frames=-1, train_dir=str(tmp_path))
