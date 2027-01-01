"""Frame and step counts written with an exponent in a YAML config.

PyYAML reads `1e5`, `1.0e5` and `1e+5` as strings; only `1.0e+5` is a float. The counts below
were used as they came, so `max_frames: 1e7` or `resume_refill_frames: 1e5` failed with a
TypeError that did not name the key. They are read as whole numbers now, and a value that is not
a whole number is refused with the key in the message.
"""

import math

import pytest
import yaml

from rl_games.common.config_counts import config_count
from tests.test_critical_fixes import make_cartpole_agent, make_sac_pendulum_agent


def as_yaml(text):
    """The value a config file with `key: <text>` gives."""
    return yaml.safe_load(f"key: {text}")["key"]


def test_yaml_reads_exponents_without_a_dot_and_sign_as_strings():
    """The premise of this file. If PyYAML changes it, the string cases below lose their reason."""
    assert as_yaml("1e5") == "1e5" and as_yaml("1.0e5") == "1.0e5" and as_yaml("1e+5") == "1e+5"
    assert as_yaml("1.0e+5") == 100000.0 and type(as_yaml("1.0e+5")) is float


@pytest.mark.parametrize("text", ["1e5", "1.0e5", "1e+5", "1.0e+5", "100000", "100_000", "'100000'", "1E5"])
def test_a_count_is_read_from_every_way_of_writing_it(text):
    count = config_count({"max_frames": as_yaml(text)}, "max_frames")

    assert count == 100000 and type(count) is int


@pytest.mark.parametrize("value", ["2.5", 2.5, "1e-1", "ten", "", True, False, [1], {"a": 1},
                                   math.inf, math.nan, "inf", "nan"])
def test_a_value_that_is_not_a_whole_number_is_refused_with_its_key(value):
    with pytest.raises(ValueError, match="replay_buffer_size") as error:
        config_count({"replay_buffer_size": value}, "replay_buffer_size")

    assert repr(value) in str(error.value), "the message does not show the value"


def test_a_missing_or_null_key_gives_the_default():
    assert config_count({}, "max_frames", -1) == -1
    assert config_count({"max_frames": None}, "max_frames", -1) == -1
    assert config_count({}, "resume_refill_frames") is None


def test_negative_counts_pass_unless_a_minimum_is_given():
    assert config_count({"max_frames": -1}, "max_frames", -1) == -1
    assert config_count({"resume_refill_frames": 0}, "resume_refill_frames", minimum=0) == 0
    with pytest.raises(ValueError, match="resume_refill_frames must be >= 0"):
        config_count({"resume_refill_frames": "-1e2"}, "resume_refill_frames", minimum=0)


# ---------------------------------------------------------------------------------------------
# the learners

def test_sac_reads_its_counts_from_exponent_strings(tmp_path):
    agent = make_sac_pendulum_agent(
        num_actors=2, train_dir=str(tmp_path),
        num_warmup_frames=as_yaml("1e1"), resume_refill_frames=as_yaml("1e5"),
        replay_buffer_size=as_yaml("2e3"), max_frames=as_yaml("1e3"), max_epochs=as_yaml("3e0"))

    assert agent.num_warmup_steps == 5          # 10 frames in epochs of 2 frames
    assert agent.resume_refill_frames == 100000 and type(agent.resume_refill_frames) is int
    assert agent.replay_buffer_size == 2000 and agent.replay_buffer.capacity == 2000
    assert agent.max_frames == 1000 and agent.max_epochs == 3


def test_sac_resume_refill_defaults_to_the_warmup_length_from_an_exponent_string(tmp_path):
    agent = make_sac_pendulum_agent(num_actors=2, train_dir=str(tmp_path), num_warmup_frames=as_yaml("1e1"))

    assert agent.resume_refill_frames == 10


def test_sac_trains_to_a_frame_limit_written_with_an_exponent(tmp_path):
    agent = make_sac_pendulum_agent(num_actors=2, train_dir=str(tmp_path), max_epochs=-1,
                                    max_frames=as_yaml("1e1"), num_warmup_frames=2)

    agent.train()

    assert agent.frame == 10


@pytest.mark.parametrize("key", ["num_warmup_frames", "resume_refill_frames", "replay_buffer_size",
                                 "max_frames", "max_epochs"])
def test_sac_names_the_key_of_a_value_it_cannot_read(tmp_path, key):
    with pytest.raises(ValueError, match=key):
        make_sac_pendulum_agent(train_dir=str(tmp_path), **{key: "1e5 frames"})


def test_ppo_reads_its_limits_from_exponent_strings():
    agent = make_cartpole_agent(max_frames=as_yaml("1e3"), max_epochs=as_yaml("2e1"))

    assert agent.max_frames == 1000 and agent.max_epochs == 20


def test_ppo_takes_the_larger_of_max_frames_and_max_steps():
    assert make_cartpole_agent(max_frames=as_yaml("1e3"), max_steps=as_yaml("5e3")).max_frames == 5000
    assert make_cartpole_agent(max_steps=as_yaml("1e3")).max_frames == 1000
    assert make_cartpole_agent().max_frames == -1


@pytest.mark.parametrize("key", ["max_frames", "max_steps", "max_epochs"])
def test_ppo_names_the_key_of_a_value_it_cannot_read(key):
    with pytest.raises(ValueError, match=key):
        make_cartpole_agent(**{key: "1e5 frames"})
