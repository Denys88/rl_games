"""Numbers written with an exponent in a YAML config.

PyYAML reads `1e5`, `1.0e5` and `1e+5` as strings; only `1.0e+5` is a float. `entropy_coef: 1e-3` or
`max_frames: 1e7` then failed with a TypeError that did not name the key. The Runner converts them in the
whole config. The learners read their counts through `config_count` as well, for configs that do not
come through the Runner, and refuse a value that is not a whole number with the key in the message.
"""

import math

import pytest
import torch
import yaml

from rl_games.common.config_counts import config_count, read_exponents
from rl_games.torch_runner import Runner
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
# the whole config

@pytest.mark.parametrize("text, value", [
    ("1e-3", 0.001), ("-1e-6", -1e-6), ("2.5e3", 2500), ("1e2", 100), ("1.e-2", 0.01), (".5e1", 5), ("1e300", 1e300)])
def test_every_exponent_number_is_read_as_a_number(text, value):
    number = read_exponents(as_yaml(text))

    assert number == value and type(number) is type(value)


@pytest.mark.parametrize("text", ["12e4567", "e5", "1e", "1e5x", "relu", "2024-12-01", "None", ""])
def test_other_text_stays_text(text):
    assert read_exponents(text) == text


def test_exponents_are_read_at_every_level_and_names_are_left_alone():
    params = yaml.safe_load("""
        seed: 1e1
        network: {name: 1e5, mlp: {units: [1e2, 64], initializer: {name: default, scale: 2e-2}}}
        config: {name: 7e3, full_experiment_name: 2e4, env_name: 3e1, gamma: 99e-2, normalize_input: True,
                 reward_shaper: {scale_value: 1e-1}, env_config: {frames: 4, limits: [[-1e1, 1e1]]},
                 player: {dir_to_monitor: 1e5}}
    """)

    assert read_exponents(params) == {
        "seed": 10,
        "network": {"name": "1e5", "mlp": {"units": [100, 64], "initializer": {"name": "default", "scale": 0.02}}},
        "config": {"name": "7e3", "full_experiment_name": "2e4", "env_name": "3e1", "gamma": 0.99,
                   "normalize_input": True, "reward_shaper": {"scale_value": 0.1},
                   "env_config": {"frames": 4, "limits": [[-10, 10]]},
                   "player": {"dir_to_monitor": "1e5"}}}


def test_names_paths_and_ids_stay_text_in_the_env_config_too():
    # an env of the user reads these; quotes in the YAML are gone by the time the config gets here
    env_config = yaml.safe_load("{model_file: '7e3', asset_path: 1e2, log_dir: 2e2, task_id: '1e5', map_name: 3e1, "
                                "7: 1e1, dt: 1e-3}")

    assert read_exponents({"env_config": env_config}) == {"env_config": {
        "model_file": "7e3", "asset_path": "1e2", "log_dir": "2e2", "task_id": "1e5", "map_name": "3e1",
        7: 10, "dt": 0.001}}


def test_ppo_trains_with_every_number_written_as_an_exponent(tmp_path):
    with open("rl_games/configs/ppo_cartpole.yaml") as f:
        doc = yaml.safe_load(f)
    config = doc["params"]["config"]
    exponents = {"learning_rate": "3e-4", "entropy_coef": "1e-3", "e_clip": "2e-1", "gamma": "99e-2", "tau": "95e-2",
                 "critic_coef": "5e-1", "grad_norm": "1e0", "kl_threshold": "8e-3", "horizon_length": "1e1",
                 "minibatch_size": "2e1", "mini_epochs": "2e0", "num_actors": "2e0", "max_epochs": "2e0"}
    config.update({key: as_yaml(text) for key, text in exponents.items()})
    assert all(isinstance(config[key], str) for key in exponents), "the premise: PyYAML left them as text"
    config.update(train_dir=str(tmp_path), device="cpu", device_name="cpu", env_config={"use_async": False})
    config.pop("minibatch_size_per_env", None)

    runner = Runner()
    runner.load(doc)
    runner.run({"train": True})

    checkpoint = next(tmp_path.rglob("*.pth"))
    assert torch.load(checkpoint, weights_only=False)["epoch"] == 2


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
