"""A model's normalizers are plain modules on every torch.

models.py scripted its normalizers with ``torch.jit.script``. torch 2.16 removed it, and where it
exists a scripted normalizer is no faster in a training epoch and keeps ``torch.compile`` from
compiling it together with the model. The plain modules have the same state dict keys, so
checkpoints of scripted normalizers load.
"""

import pytest
import torch

from rl_games.algos_torch.models import BaseModelNetwork
from rl_games.algos_torch.running_mean_std import RunningMeanStd, RunningMeanStdObs

DICT_SHAPES = {'proprio': (4,), 'camera': (8,)}

needs_torchscript = pytest.mark.skipif(not hasattr(torch.jit, 'script'),
                                       reason='torch 2.16 removed torch.jit.script')


def _dict_obs(n=64):
    return {'proprio': torch.randn(n, 4) + 3, 'camera': torch.randn(n, 8) * 2 - 1}


@pytest.fixture
def torch_without_jit_script(monkeypatch):
    """The state of torch 2.16 and later, also when the installed torch is older."""
    monkeypatch.delattr(torch.jit, 'script', raising=False)


@pytest.mark.parametrize('obs_shape', [(4,), DICT_SHAPES], ids=['flat', 'dict'])
def test_a_model_builds_plain_normalizers(obs_shape):
    net = BaseModelNetwork(obs_shape=obs_shape, normalize_value=True, normalize_input=True, value_size=1)

    for name in ('running_mean_std', 'value_mean_std'):
        module = getattr(net, name)
        assert not isinstance(module, torch.jit.ScriptModule), f'{name} is a scripted module'
    assert type(net.value_mean_std) is RunningMeanStd
    assert type(net.running_mean_std) is (RunningMeanStdObs if isinstance(obs_shape, dict) else RunningMeanStd)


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
    net = BaseModelNetwork(obs_shape=DICT_SHAPES, normalize_value=False, normalize_input=True, value_size=1)
    expected = RunningMeanStdObs(DICT_SHAPES)
    obs = _dict_obs()

    net.train()
    normed = net.norm_obs(obs)

    want = expected(obs)
    assert set(normed) == set(DICT_SHAPES)
    for key in DICT_SHAPES:
        torch.testing.assert_close(normed[key], want[key])


@needs_torchscript
@pytest.mark.parametrize('obs_shape', [(4,), DICT_SHAPES], ids=['flat', 'dict'])
def test_a_checkpoint_of_scripted_normalizers_loads_and_gives_the_same_output(obs_shape):
    """Checkpoints written before this change hold the state of scripted normalizers."""
    torch.manual_seed(11)
    is_dict = isinstance(obs_shape, dict)
    scripted_obs = torch.jit.script(RunningMeanStdObs(obs_shape) if is_dict else RunningMeanStd(obs_shape))
    scripted_value = torch.jit.script(RunningMeanStd((1,)))
    obs = _dict_obs(256) if is_dict else torch.randn(256, 4) * 3 + 2
    value = torch.randn(256, 1) * 5 - 1
    scripted_obs.train(), scripted_value.train()
    scripted_obs(obs), scripted_value(value)
    scripted_obs.eval(), scripted_value.eval()
    old_state = {f'running_mean_std.{k}': v for k, v in scripted_obs.state_dict().items()}
    old_state.update({f'value_mean_std.{k}': v for k, v in scripted_value.state_dict().items()})

    net = BaseModelNetwork(obs_shape=obs_shape, normalize_value=True, normalize_input=True, value_size=1)
    assert sorted(net.state_dict()) == sorted(old_state)
    net.load_state_dict(old_state, strict=True)
    net.eval()

    got, want = net.norm_obs(obs), scripted_obs(obs)
    for key in (obs_shape if is_dict else [None]):
        assert torch.equal(got[key] if is_dict else got, want[key] if is_dict else want)
    assert torch.equal(net.value_mean_std(value), scripted_value(value))
    # and back: a scripted normalizer takes the state of a plain one
    scripted_obs.load_state_dict(net.running_mean_std.state_dict(), strict=True)
