"""PBT with SAC members whose update is a captured CUDA graph (update_cuda_graph): what PBT changes
in a running learner has to reach the replayed update. A learning rate is a device tensor the graph
reads; critic_tau is a constant of the graph, and a loaded checkpoint brings new optimizer state
tensors, so both need a new capture. Needs a CUDA device."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_pbt_sac import decisions, member
from test_sac_cuda_graph import _restore, _snapshot, _state
from test_sac_flash import FLASH_CONFIG, flash_network, make_agent

from rl_games.envs.test.point_mass_tracking import PointMassTracking
from rl_games.torch_runner import Runner

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')

BRANCHES = (False, True)  # without and with the actor and temperature step


def captured(seed=3, **config):
    """A flash SAC learner on the GPU that has trained until both branches of its update are captured."""
    torch.manual_seed(seed)
    env = PointMassTracking(64, num_groups=2, seed=seed, device='cuda')
    agent = make_agent(env, flash_network(actor_units=32, critic_units=64, blocks=2), seed=seed, device='cuda',
                       update_cuda_graph=True, batch_size=128, max_epochs=2, **config)
    agent.train()
    assert set(agent.graph_step.graphs) == set(BRANCHES)
    agent.set_train()
    return agent


def sample(agent):
    batch = agent.replay_buffer.sample_batch(agent.batch_size)
    return {'obs': batch['obs'], 'action': batch['action'], 'reward': agent.reward_scaler.scale(batch['reward']),
            'next_obs': batch['next_obs'], 'done': batch['done'], 'discount': batch['discount']}


def capture_again(agent, batch):
    """Updates until both branches are captured again: the eager warm-up calls, then the capture."""
    for _ in range(agent.graph_step.warmup + 1):
        for branch in BRANCHES:
            agent.graph_step(batch, branch)
    assert set(agent.graph_step.graphs) == set(BRANCHES)


def assert_replay_matches_eager(agent, batch):
    """A replayed update leaves the learner (networks, temperature, optimizer states) where the same
    update run eagerly from the same state leaves it: the graph works on the learner's current
    tensors and with its current hyperparameters."""
    for branch in BRANCHES:
        snap = _snapshot(agent)
        agent.graph_step(batch, branch)
        after_graph = [t.detach().clone() for t in _state(agent)]
        _restore(agent, snap)
        agent._update_step(batch, branch)
        differ = [i for i, (a, b) in enumerate(zip(after_graph, _state(agent)))
                  if not torch.allclose(a.float(), b.float(), rtol=1e-5, atol=1e-6)]
        assert not differ, f"{len(differ)} of {len(after_graph)} tensors differ after the replayed update " \
                           f"(actor step: {branch})"


def replayed_step(agent, batch, optimizer):
    """The largest change of one of the optimizer's parameters in a replayed update with the actor
    step. The learner is put back afterwards."""
    snap = _snapshot(agent)
    before = [p.detach().clone() for group in optimizer.param_groups for p in group['params']]
    agent.graph_step(batch, True)
    after = [p for group in optimizer.param_groups for p in group['params']]
    step = max(float((x - y).abs().max()) for x, y in zip(before, after))
    _restore(agent, snap)
    return step


@pytest.mark.parametrize('key', ['actor_lr', 'critic_lr', 'alpha_lr'])
def test_a_rate_set_by_set_param_is_the_rate_of_the_replayed_update(key):
    agent = captured()
    batch = sample(agent)
    optimizer = agent._lr_optimizer(key)
    base = replayed_step(agent, batch, optimizer)  # at the configured 1e-3
    assert base > 1e-4

    agent.set_param(key, 1e-2)
    assert set(agent.graph_step.graphs) == set(BRANCHES), "a rate is read from a device tensor: no new capture"
    # an Adam step is proportional to its rate
    assert replayed_step(agent, batch, optimizer) == pytest.approx(10 * base, rel=0.05), \
        f"the replayed update did not use the new {key}"

    agent.set_param(key, 0.0)
    # what is left at rate 0 is the weight projection after the step, rounding only
    assert replayed_step(agent, batch, optimizer) < 1e-6, f"the replayed update still used the old {key}"
    assert_replay_matches_eager(agent, batch)


def test_a_new_critic_tau_is_captured_again():
    agent = captured()
    batch = sample(agent)
    agent.set_param('critic_tau', 1.0)
    assert not agent.graph_step.graphs, "critic_tau is a constant of the captured update"
    capture_again(agent, batch)
    agent.graph_step(batch, False)
    net = agent.model.sac_network
    for online, target in zip(net.critic.parameters(), net.critic_target.parameters()):
        assert torch.equal(online, target), "with critic_tau 1 the target is the critic after every update"
    assert_replay_matches_eager(agent, batch)


@pytest.mark.parametrize('memory_efficient', [False, True])
def test_after_an_in_process_load_the_replayed_update_steps_the_loaded_state(memory_efficient):
    donor = captured(seed=11, replay_memory_efficient=memory_efficient)
    state = donor.get_full_state_weights()
    agent = captured(seed=3, replay_memory_efficient=memory_efficient)
    batch = sample(agent)

    agent.load_state_in_process(state)

    assert not agent.graph_step.graphs, "the loaded optimizer states are new tensors: the old graphs step the old ones"
    for ours, theirs in zip(agent.model.state_dict().values(), donor.model.state_dict().values()):
        assert torch.equal(ours, theirs)
    assert agent.update_counter == donor.update_counter, "the counters of updates are the donor's"
    for optimizer in (agent.actor_optimizer, agent.critic_optimizer, agent.log_alpha_optimizer):
        lr = optimizer.param_groups[0]['lr']
        assert torch.is_tensor(lr) and lr.is_cuda and optimizer.param_groups[0]['capturable']

    capture_again(agent, batch)
    assert_replay_matches_eager(agent, batch)
    assert all(torch.isfinite(t.float()).all() for t in _state(agent))


# ---------------------------------------------------------------------------------------------
# short populations on the GPU

ENVS, STEPS = 16, 4  # 64 frames an epoch


def flash_member(train_dir, observer, seed, name, **config):
    """A flash SAC member with a captured update on PointMassTracking (episodes of 20 steps)."""
    env = PointMassTracking(ENVS, num_groups=2, seed=seed, device='cuda', episode_length=20)
    cfg = {'name': 'sac_pbt', 'full_experiment_name': name, 'env_name': 'point_mass_tracking', 'device': 'cuda',
           'num_actors': ENVS, 'env_info': env.get_env_info(), 'reward_shaper': {},
           'actor_lr': 1e-3, 'critic_lr': 1e-3, 'alpha_lr': 1e-3, 'batch_size': 64,
           'num_steps_per_episode': STEPS, 'num_updates_per_step': 2, 'num_warmup_frames': 1,
           'replay_buffer_size': 4096, 'max_epochs': 34, 'print_stats': False, 'save_best_after': 10 ** 6,
           'save_frequency': 0, 'train_dir': str(train_dir), 'update_cuda_graph': True}
    cfg.update(FLASH_CONFIG)
    cfg.update(config)
    params = {'seed': seed, 'algo': {'name': 'sac'}, 'model': {'name': 'soft_actor_critic'},
              'network': flash_network(), 'config': cfg}
    runner = Runner()
    runner.load({'params': params})
    runner.params['config']['vec_env'] = env
    runner.params['config']['features']['observer'] = observer(runner.params)
    torch.manual_seed(seed)
    return runner.algo_factory.create('sac', base_name='run', params=runner.params)


def assert_trained_on_a_captured_update(agent, epochs):
    assert agent.epoch_num == epochs and agent.frame == epochs * ENVS * STEPS
    assert set(agent.graph_step.graphs) == set(BRANCHES), "the update was captured again and replayed to the end"
    assert all(torch.isfinite(t.float()).all() for t in _state(agent))
    agent.set_train()
    assert_replay_matches_eager(agent, sample(agent))  # the graphs step the state the learner holds now


def test_a_self_mutation_in_process_on_the_gpu(tmp_path):
    # an iteration every 640 frames (10 epochs)
    observer = member(0, force_outcome='self', self_mutation='in_process', interval_steps=640)
    agent = flash_member(tmp_path, observer, seed=3, name='member0')
    agent.train()
    assert 'in_process' in [line['outcome'] for line in decisions(tmp_path, 0)]
    assert agent.actor_lr != 1e-3 and agent.critic_lr != 1e-3
    for key, optimizer in (('actor_lr', agent.actor_optimizer), ('critic_lr', agent.critic_optimizer)):
        lr = optimizer.param_groups[0]['lr']
        assert torch.is_tensor(lr) and lr.is_cuda, "the captured step reads the rate from this tensor"
        assert float(lr) == pytest.approx(getattr(agent, key), rel=1e-6)
    assert_trained_on_a_captured_update(agent, 34)


def test_a_transfer_in_process_on_the_gpu(tmp_path):
    donor = flash_member(tmp_path, member(0, interval_steps=640), seed=11, name='member0')
    donor.train()
    observer = member(1, force_outcome='donor:0', transfer='in_process', interval_steps=640)
    agent = flash_member(tmp_path, observer, seed=5, name='member1')
    loads = []
    load = agent.load_state_in_process
    agent.load_state_in_process = lambda state: (loads.append(agent.epoch_num), load(state))[1]
    agent.train()
    assert loads, [line['outcome'] for line in decisions(tmp_path, 1)]
    assert agent.pbt_history and agent.pbt_history[-1]['source_policy'] == 0
    assert_trained_on_a_captured_update(agent, 34)
