"""Starting rl_games must not start the compiler: that costs every run a second or more."""
import subprocess
import sys

CHECK = """
import torch

def compiled(*args, **kwargs):
    raise AssertionError('torch.compile was called while rl_games was imported')

torch.compile = compiled
from rl_games.torch_runner import Runner
import rl_games.envs
Runner()
"""


def test_importing_rl_games_compiles_nothing():
    result = subprocess.run([sys.executable, '-c', CHECK], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
