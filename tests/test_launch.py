"""runner.py --seed with every config, and playing a checkpoint on a machine without the GPU that wrote it."""

import os
import runpy
import sys

import pytest
import torch
import yaml

import rl_games.torch_runner
from rl_games.algos_torch import torch_ext
from rl_games.torch_runner import Runner

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


@pytest.mark.parametrize('env_config, expected', [
    ('absent', {'seed': 7}), (None, {'seed': 7}), ({'frames': 4, 'seed': 1}, {'frames': 4, 'seed': 7})])
def test_the_seed_option_reaches_the_env(env_config, expected, tmp_path, monkeypatch):
    config = {'num_actors': 1} if env_config == 'absent' else {'num_actors': 1, 'env_config': env_config}
    (tmp_path / 'config.yaml').write_text(yaml.safe_dump({'params': {'seed': 1, 'config': config}}))
    loaded = {}

    class FakeRunner:
        def load(self, config):
            loaded.update(config)

        def run(self, args):
            pass

    monkeypatch.setattr(rl_games.torch_runner, 'Runner', FakeRunner)
    monkeypatch.setattr(sys, 'argv', ['runner.py', '--train', '--seed', '7', '--file', 'config.yaml'])
    monkeypatch.chdir(tmp_path)   # it makes nn/ and runs/ here
    runpy.run_path(os.path.join(ROOT, 'runner.py'), run_name='__main__')

    assert loaded['params']['seed'] == 7
    assert loaded['params']['config']['env_config'] == expected


@pytest.fixture
def saved_on_a_gpu(monkeypatch):
    """torch.save() marks every tensor as one of this GPU's."""
    def mark(device):
        monkeypatch.setattr(torch.serialization, 'location_tag', lambda storage: device)
    return mark


@pytest.mark.parametrize('device, gpus', [('cuda:0', 0), ('cuda:3', 1), ('mps', 0)])
def test_a_checkpoint_of_a_missing_gpu_loads_on_the_cpu(device, gpus, saved_on_a_gpu, tmp_path, monkeypatch):
    saved_on_a_gpu(device)
    torch.save({'weight': torch.arange(3)}, tmp_path / 'gpu.pth')
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: gpus)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)

    weight = torch_ext.load_checkpoint(str(tmp_path / 'gpu.pth'))['weight']

    assert weight.device.type == 'cpu' and weight.tolist() == [0, 1, 2]


def test_a_gpu_that_exists_keeps_its_tensors(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    storage = torch.zeros(1).untyped_storage()
    # None: torch.load() restores the tensor where it was
    assert torch_ext.missing_gpu_to_cpu(storage, 'cuda:1') is None
    assert torch_ext.missing_gpu_to_cpu(storage, 'cpu') is None


@pytest.mark.parametrize('evaluation', [False, True])
def test_a_gpu_checkpoint_plays_without_a_gpu(evaluation, saved_on_a_gpu, tmp_path, monkeypatch, capsys):
    with open(os.path.join(ROOT, 'rl_games', 'configs', 'ppo_cartpole.yaml')) as f:
        doc = yaml.safe_load(f)
    config = doc['params']['config']
    config.update(train_dir=str(tmp_path), device='cpu', max_epochs=1, num_actors=2, horizon_length=8,
                  minibatch_size=16, env_config={'use_async': False}, player={'games_num': 2, 'render': False})
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 0)
    saved_on_a_gpu('cuda:0')
    runner = Runner()
    runner.load(doc)
    runner.run({'train': True})
    checkpoint = str(next(tmp_path.rglob('*.pth')))

    if evaluation:   # the worker that follows a training run's checkpoints
        player = runner.create_player()
        player.checkpoint_to_load = checkpoint
        player.maybe_load_new_checkpoint()
        assert 'corrupted' not in capsys.readouterr().out
    else:
        runner.run({'train': False, 'play': True, 'checkpoint': checkpoint})
        assert 'av reward' in capsys.readouterr().out
