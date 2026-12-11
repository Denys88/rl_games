"""Restoring a PPO checkpoint into an agent that has a central value network."""

import copy

import pytest
import torch

from rl_games.torch_runner import Runner
from tests.test_central_value_bootstrap import HORIZON, NUM_ENVS, _CentralValueEnv
from tests.test_ppo_masking import _ppo_params


class _CheckpointEnv(_CentralValueEnv):
    """The env state hooks a full checkpoint save and restore call."""

    def get_env_state(self):
        return None

    def set_env_state(self, env_state):
        pass


def _make_agent(tmp_path, central_value, seed):
    env = _CheckpointEnv(discrete=False, episode_boundaries=False)
    params = _ppo_params(
        num_envs=NUM_ENVS, env_info=env.get_env_info(),
        horizon_length=HORIZON, minibatch_size=HORIZON * NUM_ENVS,
        seq_length=2, torch_compile=False, train_dir=str(tmp_path),
    )
    params['seed'] = seed
    if central_value:
        critic_network = copy.deepcopy(params['network'])
        critic_network.pop('space')
        critic_network['central_value'] = True
        params['config']['central_value_config'] = {
            'network': critic_network, 'minibatch_size': HORIZON * NUM_ENVS,
            'mini_epochs': 1, 'learning_rate': 1e-3, 'clip_value': False,
            'normalize_input': False, 'truncate_grads': False,
        }
    runner = Runner()
    runner.load({'params': params})
    runner.params['config']['vec_env'] = env
    agent = runner.algo_factory.create(
        runner.algo_name, base_name='central_value_restore', params=runner.params)
    agent.init_tensors()
    agent.obs = agent.env_reset()
    return agent


@pytest.fixture
def make_agent(tmp_path):
    agents = []

    def create(central_value, seed):
        agent = _make_agent(tmp_path, central_value, seed)
        agents.append(agent)
        return agent

    yield create
    for agent in agents:
        agent.writer.close()


def _state(module):
    return {key: value.clone() for key, value in module.state_dict().items()}


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)


def test_checkpoint_without_central_value_net_restores_the_actor(make_agent, tmp_path):
    # a policy trained without central_value_config continues with one: the
    # actor, its optimizer and the counters come from the checkpoint, the
    # central value network keeps its fresh initialization, and a warning says so
    plain = make_agent(central_value=False, seed=7)
    plain.epoch_num, plain.frame = 12, 3456
    path = str(tmp_path / 'plain')
    plain.save(path)

    agent = make_agent(central_value=True, seed=8)
    assert not _same(_state(agent.model), _state(plain.model))
    fresh_critic = _state(agent.central_value_net)

    with pytest.warns(UserWarning, match='central value'):
        agent.restore(path + '.pth')

    assert _same(_state(agent.model), _state(plain.model))
    assert _same(_state(agent.central_value_net), fresh_critic)
    assert (agent.epoch_num, agent.frame) == (12, 3456)


def test_checkpoint_with_central_value_net_restores_it(make_agent, tmp_path, recwarn):
    saved = make_agent(central_value=True, seed=7)
    path = str(tmp_path / 'with_critic')
    saved.save(path)

    agent = make_agent(central_value=True, seed=8)
    assert not _same(_state(agent.central_value_net), _state(saved.central_value_net))

    agent.restore(path + '.pth')

    assert _same(_state(agent.central_value_net), _state(saved.central_value_net))
    assert _same(_state(agent.model), _state(saved.model))
    assert not [w for w in recwarn if 'central value' in str(w.message)]
