"""A model with normalization builds on a torch without ``torch.jit.script``.

torch 2.16 removed ``torch.jit.script``. models.py scripted its normalizers
with it, so every model with ``normalize_input`` or ``normalize_value`` raised
AttributeError at construction there. Without scripting the model uses the
plain modules, which compute the same statistics.
"""

import pytest
import torch

from rl_games.algos_torch.models import BaseModelNetwork
from rl_games.algos_torch.running_mean_std import RunningMeanStd, RunningMeanStdObs


@pytest.fixture
def torch_without_jit_script(monkeypatch):
    """The state of torch 2.16 and later, also when the installed torch is older."""
    monkeypatch.delattr(torch.jit, 'script', raising=False)


def test_a_model_with_normalization_builds_without_jit_script(torch_without_jit_script):
    torch.manual_seed(3)
    net = BaseModelNetwork(obs_shape=(4,), normalize_value=True, normalize_input=True, value_size=1)
    expected_obs, expected_value = RunningMeanStd((4,)), RunningMeanStd((1,))
    obs, value = torch.randn(256, 4) * 3 + 2, torch.randn(256, 1) * 5 - 1

    net.train()
    normed_obs, normed_value = net.norm_obs(obs), net.value_mean_std(value)

    torch.testing.assert_close(normed_obs, expected_obs(obs))
    torch.testing.assert_close(normed_value, expected_value(value))
    for key, expected in expected_obs.state_dict().items():
        torch.testing.assert_close(net.running_mean_std.state_dict()[key], expected)
    net.eval()
    torch.testing.assert_close(net.denorm_value(net.value_mean_std(value)), value, atol=1e-4, rtol=1e-4)


def test_a_dict_observation_model_builds_without_jit_script(torch_without_jit_script):
    torch.manual_seed(5)
    shapes = {'proprio': (4,), 'camera': (8,)}
    net = BaseModelNetwork(obs_shape=shapes, normalize_value=False, normalize_input=True, value_size=1)
    expected = RunningMeanStdObs(shapes)
    obs = {'proprio': torch.randn(64, 4) + 3, 'camera': torch.randn(64, 8) * 2 - 1}

    net.train()
    normed = net.norm_obs(obs)

    want = expected(obs)
    assert set(normed) == set(shapes)
    for key in shapes:
        torch.testing.assert_close(normed[key], want[key])


@pytest.mark.skipif(not hasattr(torch.jit, 'script'), reason='this torch has no torch.jit.script')
def test_the_state_dict_keys_are_the_same_with_and_without_jit_script(monkeypatch):
    """A checkpoint saved on one torch loads on the other."""
    kwargs = dict(obs_shape=(4,), normalize_value=True, normalize_input=True, value_size=1)
    scripted = BaseModelNetwork(**kwargs)
    monkeypatch.delattr(torch.jit, 'script')
    plain = BaseModelNetwork(**kwargs)

    assert list(plain.state_dict()) == list(scripted.state_dict())
    plain.load_state_dict(scripted.state_dict())
