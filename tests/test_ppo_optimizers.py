"""PPO and the central value network on the optimizer registry.

The default is the Adam they built before (one param group, weight_decay on every parameter). `optimizer` (and
`central_value_config: optimizer`) picks another: weight tensors decay, biases and gains sit in a group marked
no_decay that a restore, set_param and an in-process PBT transfer keep at 0. A restore keeps every parameter's
state across the layouts and reports the weight decay it replaces. Every torch optimizer of the registry trains,
on CUDA also with fp16 mixed precision. Muon is in tests/test_muon.py."""
import copy
import os

import pytest
import torch
import yaml

from rl_games.algos_torch import torch_ext
from rl_games.torch_runner import Runner
from tests.test_central_value_bootstrap import HORIZON, NUM_ENVS
from tests.test_central_value_restore import _CheckpointEnv
from tests.test_critical_fixes import make_cartpole_agent
from tests.test_optimizers import group_names, state_by_name
from tests.test_ppo_masking import _ppo_params

SPECS = ['adamw', 'nadam', 'radam', {'name': 'sgd', 'momentum': 0.9}]
WEIGHTS = ['a2c_network.actor_mlp.0.weight', 'a2c_network.value.weight', 'a2c_network.mu.weight']
REST = ['a2c_network.sigma', 'a2c_network.actor_mlp.0.bias', 'a2c_network.value.bias', 'a2c_network.mu.bias']


class _Env(_CheckpointEnv):
    def set_train_info(self, frame, agent):
        pass


def make_agent(tmp_path, central_value=None, seed=7, **config):
    """Continuous PPO (one hidden layer, fixed sigma) on a fake env. central_value: overrides of a
    central_value_config with the same network (None: no central value network)."""
    env = _Env(discrete=False, episode_boundaries=False)
    config.setdefault('learning_rate', 1e-3)
    params = _ppo_params(num_envs=NUM_ENVS, env_info=env.get_env_info(), horizon_length=HORIZON,
                         minibatch_size=HORIZON * NUM_ENVS, seq_length=2, torch_compile=False,
                         train_dir=str(tmp_path), **config)
    params['seed'] = seed
    if central_value is not None:
        critic_network = copy.deepcopy(params['network'])
        critic_network.pop('space')
        critic_network['central_value'] = True
        params['config']['central_value_config'] = {
            'network': critic_network, 'minibatch_size': HORIZON * NUM_ENVS, 'mini_epochs': 1,
            'learning_rate': 1e-3, 'clip_value': False, 'normalize_input': False, 'truncate_grads': False,
            **central_value}
    runner = Runner()
    runner.load({'params': params})
    runner.params['config']['vec_env'] = env
    agent = runner.algo_factory.create(runner.algo_name, base_name='ppo_optimizers', params=runner.params)
    agent.init_tensors()
    agent.obs = agent.env_reset()
    return agent


def train(agent, epochs=3):
    for _ in range(epochs):
        agent.train_epoch()
    return agent


def test_the_central_value_network_steps_its_optimizer_outside_autocast(tmp_path, monkeypatch):
    """As the learner does: inside it, matrix products of an optimizer's step come back in half precision. The forward
    pass runs under the critic's own precision."""
    monkeypatch.setattr(torch_ext, 'autocast',
                        lambda dtype: torch.autocast('cpu', enabled=dtype is not None, dtype=dtype))
    agent = make_agent(tmp_path, central_value={})
    critic, seen = agent.central_value_net, []
    assert critic.amp_dtype is None and agent.amp_dtype is None
    critic.amp_dtype = torch.bfloat16
    critic.model.register_forward_pre_hook(lambda *_: seen.append(('forward', torch.is_autocast_enabled('cpu'))))
    critic.optimizer.register_step_pre_hook(lambda *_: seen.append(('step', torch.is_autocast_enabled('cpu'))))
    agent.prepare_dataset(agent.play_steps())
    seen.clear()
    critic.train_net()
    assert set(seen) == {('forward', True), ('step', False)}


def decays(optimizer):
    return [group['weight_decay'] for group in optimizer.param_groups]


def same_entries(saved, loaded, names):
    return all(saved[name].keys() == loaded[name].keys() and all(
        torch.equal(torch.as_tensor(value), torch.as_tensor(loaded[name][key])) for key, value in saved[name].items())
        for name in names)


def restore_lines(capsys):
    return [line for line in capsys.readouterr().out.splitlines() if line.startswith('restore:')]


# the default


@pytest.mark.parametrize('weight_decay', [0.0, 1e-4])
def test_default_is_the_adam_ppo_built(tmp_path, weight_decay, capsys):
    """One group, as torch builds it from model.parameters(), with weight_decay on every parameter."""
    agents = [make_cartpole_agent(weight_decay=weight_decay),
              make_agent(tmp_path, central_value={'weight_decay': 2 * weight_decay}, weight_decay=weight_decay),
              make_agent(tmp_path, central_value={'optimizer': 'Adam'}, optimizer='adam', weight_decay=weight_decay),
              make_agent(tmp_path, optimizer={'name': 'Adam'}, weight_decay=weight_decay)]
    assert 'optimizer:' not in capsys.readouterr().out
    pairs = [(agent.model, agent.optimizer, weight_decay) for agent in agents]
    pairs.append((agents[1].central_value_net.model, agents[1].central_value_net.optimizer, 2 * weight_decay))
    for model, optimizer, decay in pairs:
        reference = torch.optim.Adam(model.parameters(), 1e-3, eps=1e-08, weight_decay=decay, fused=True)
        reference.param_groups[0]['lr'] = optimizer.param_groups[0]['lr']
        assert type(optimizer) is torch.optim.Adam and len(optimizer.param_groups) == 1
        assert repr(optimizer.state_dict()) == repr(reference.state_dict())
        assert [id(p) for p in optimizer.param_groups[0]['params']] == [id(p) for p in model.parameters()]


def test_weight_decay_written_without_a_dot_is_a_number(tmp_path):
    """PyYAML reads 1e-4 as a string. An int 0 stays an int: default checkpoints keep their bytes."""
    config = yaml.safe_load('{weight_decay: 1e-4, central_value_config: {weight_decay: 2e-4}}')
    assert config['weight_decay'] == '1e-4'
    for optimizer in (None, 'adamw'):
        agent = make_agent(tmp_path, central_value=dict(config['central_value_config'], optimizer=optimizer),
                           weight_decay=config['weight_decay'], optimizer=optimizer)
        assert agent.weight_decay == 1e-4 and decays(agent.optimizer)[0] == 1e-4
        assert decays(agent.central_value_net.optimizer)[0] == 2e-4
        train(agent, 1)
    agent = make_cartpole_agent(weight_decay=0)
    assert type(agent.weight_decay) is int and type(agent.optimizer.param_groups[0]['weight_decay']) is int
    critic = make_agent(tmp_path, central_value={'weight_decay': 0}).central_value_net
    assert type(critic.weight_decay) is int and type(critic.optimizer.param_groups[0]['weight_decay']) is int
    with pytest.raises(ValueError, match="weight decay must be a number >= 0, got 'much'"):
        make_cartpole_agent(weight_decay='much')


# another optimizer


def test_optimizer_key_decays_the_weight_tensors_only(tmp_path, capsys):
    agent = make_agent(tmp_path, central_value={'weight_decay': 0.02}, optimizer='adamw', weight_decay=0.01)
    out = capsys.readouterr().out
    assert 'PPO optimizer: AdamW, weight decay 0.01 on 3 of 7 tensors' in out and 'central value optimizer' not in out
    assert type(agent.optimizer) is torch.optim.AdamW
    assert group_names(agent.optimizer, agent.model) == [WEIGHTS, REST]
    assert decays(agent.optimizer) == [0.01, 0.0]
    assert [bool(group.get('no_decay')) for group in agent.optimizer.param_groups] == [False, True]
    assert all(group['fused'] and group['eps'] == 1e-08 for group in agent.optimizer.param_groups)
    # the central value network has its own key: without it, the Adam it always had
    critic = agent.central_value_net.optimizer
    assert type(critic) is torch.optim.Adam and decays(critic) == [0.02]


def test_a_learning_rate_above_the_adaptive_ceiling_is_named_at_start(tmp_path, recwarn):
    """max_lr is 1e-3 by default, an Adam value: the adaptive schedule's first raise would cut an SGD rate to it."""
    agent = make_agent(tmp_path, optimizer='sgd', learning_rate=0.03, lr_schedule='adaptive')
    assert [w for w in recwarn if 'learning_rate 0.03 is above max_lr 0.001' in str(w.message)]
    assert agent.scheduler.update(0.03, 0.0, 1, 0, kl_dist=0.0)[0] == 1e-3
    recwarn.clear()
    make_agent(tmp_path, optimizer='sgd', learning_rate=0.03, lr_schedule='adaptive', max_lr=1.0)
    make_agent(tmp_path, learning_rate=1e-3, lr_schedule='adaptive', max_lr=1e-3)
    assert not [w for w in recwarn if 'max_lr' in str(w.message)]


def test_central_value_network_has_its_own_optimizer_key(tmp_path, capsys):
    agent = make_agent(tmp_path, central_value={'weight_decay': 0.02, 'optimizer': {'name': 'sgd', 'momentum': 0.9}})
    out = capsys.readouterr().out
    assert 'central value optimizer: SGD, weight decay 0.02 on 2 of 4 tensors' in out and 'PPO optimizer' not in out
    critic = agent.central_value_net.optimizer
    assert type(agent.optimizer) is torch.optim.Adam and type(critic) is torch.optim.SGD
    assert decays(critic) == [0.02, 0.0] and critic.param_groups[1]['no_decay']
    assert all(group['momentum'] == 0.9 for group in critic.param_groups)


def test_unknown_names_fail_at_start_with_the_key_they_came_from(tmp_path):
    with pytest.raises(ValueError, match="^unknown optimizer 'lion'"):
        make_agent(tmp_path, optimizer='lion')
    with pytest.raises(ValueError, match="^central_value_config: unknown optimizer 'lion'"):
        make_agent(tmp_path, central_value={'optimizer': 'lion'})


def assert_trains_and_restores(tmp_path, spec):
    """Continuous PPO with a central value network, both on the optimizer; discrete PPO (CartPole) through
    train(). A restore into the same config continues with the same optimizer state."""
    donor = train(make_agent(tmp_path, central_value={'optimizer': spec, 'weight_decay': 0.01}, optimizer=spec,
                             weight_decay=0.01))
    start = make_agent(tmp_path, central_value={'optimizer': spec}, optimizer=spec)
    for module, fresh in ((donor.model, start.model), (donor.central_value_net.model, start.central_value_net.model)):
        assert all(torch.isfinite(p).all() for p in module.parameters())
        assert any(not torch.equal(p, q) for p, q in zip(module.parameters(), fresh.parameters()))

    child = make_agent(tmp_path, central_value={'optimizer': spec, 'weight_decay': 0.01}, optimizer=spec,
                       weight_decay=0.01, seed=8)
    child.set_full_state_weights(copy.deepcopy(donor.get_full_state_weights()))
    assert repr(child.optimizer.state_dict()) == repr(donor.optimizer.state_dict())
    assert repr(child.central_value_net.optimizer.state_dict()) == repr(donor.central_value_net.optimizer.state_dict())
    train(child, 1)
    assert all(torch.isfinite(p).all() for p in child.model.parameters())

    if isinstance(spec, dict) and 'exclude' in spec:
        spec = {**spec, 'exclude': [r'\.(logits|value)\.']}  # the heads of the discrete network
    cartpole = make_cartpole_agent(optimizer=spec, weight_decay=0.01, max_epochs=3)
    cartpole.train()
    assert cartpole.epoch_num == 3 and all(torch.isfinite(p).all() for p in cartpole.model.parameters())


@pytest.mark.parametrize('spec', SPECS, ids=lambda spec: spec if isinstance(spec, str) else spec['name'] + '_mapping')
def test_every_optimizer_trains_and_restores(tmp_path, spec):
    assert_trains_and_restores(tmp_path, spec)


# restore, set_param and the in-process PBT transfer


@pytest.mark.parametrize('donor_decay, decay', [(0.0, 1e-3), (1e-3, 0.0), (1e-3, 2e-3)])
def test_restore_takes_the_decay_from_the_config_and_keeps_the_marked_group_at_zero(tmp_path, donor_decay, decay,
                                                                                    capsys):
    donor = train(make_agent(tmp_path, central_value={'optimizer': 'adamw', 'weight_decay': donor_decay},
                             optimizer='adamw', weight_decay=donor_decay))
    child = make_agent(tmp_path, central_value={'optimizer': 'adamw', 'weight_decay': 2 * decay}, optimizer='adamw',
                       weight_decay=decay, seed=8)
    capsys.readouterr()
    child.set_full_state_weights(copy.deepcopy(donor.get_full_state_weights()))
    assert restore_lines(capsys) == [
        f"restore: the config changes the checkpoint's weight_decay {donor_decay:g} -> {decay:g}"]
    assert decays(child.optimizer) == [decay, 0.0]
    assert decays(child.central_value_net.optimizer) == [2 * decay, 0.0]
    assert same_entries(state_by_name(donor.model, donor.optimizer), state_by_name(child.model, child.optimizer),
                        WEIGHTS + REST)


@pytest.mark.parametrize('donor_spec, spec', [(None, 'adamw'), ('adamw', None)])
def test_restore_into_another_layout_keeps_every_parameters_state(tmp_path, donor_spec, spec, capsys):
    """The default's one group, where every parameter decays, into the two groups of adamw, and back; the learning
    rate goes to every group."""
    central = {'weight_decay': 1e-3}
    donor = train(make_agent(tmp_path, central_value=dict(central, optimizer=donor_spec), optimizer=donor_spec,
                             weight_decay=1e-3))
    child = make_agent(tmp_path, central_value=dict(central, optimizer=spec), optimizer=spec, weight_decay=1e-3,
                       learning_rate=5e-4, seed=8)
    capsys.readouterr()
    child.set_full_state_weights(copy.deepcopy(donor.get_full_state_weights()))
    # adam's L2 term and adamw's decoupled decay are another setting; the weight decay itself did not change
    change = f"decoupled_weight_decay {spec is None} -> {spec == 'adamw'}"
    assert restore_lines(capsys) == [f"restore: central value: the config changes the checkpoint's {change}; "
                                     f"learner: the config changes the checkpoint's {change}",
                                     "restore: the config changes the checkpoint's learning_rate 0.001 -> 0.0005"]
    for saved, loaded in ((donor, child), (donor.central_value_net, child.central_value_net)):
        assert len(saved.optimizer.param_groups) != len(loaded.optimizer.param_groups)
        saved_state = state_by_name(saved.model, saved.optimizer)
        assert len(saved_state) == len(list(saved.model.parameters()))
        assert same_entries(saved_state, state_by_name(loaded.model, loaded.optimizer), saved_state)
    assert decays(child.optimizer) == ([1e-3, 0.0] if spec else [1e-3])
    assert {group['lr'] for group in child.optimizer.param_groups} == {5e-4}
    train(child, 1)
    assert all(torch.isfinite(p).all() for p in child.model.parameters())


@pytest.mark.parametrize('decay, change', [(1e-3, None), (2e-3, '0.001 -> 0.002'), (0.0, '0.001 -> 0')])
def test_restore_into_the_default_names_the_decay_of_the_checkpoint(tmp_path, decay, change, capsys):
    """The default's one group starts with a2c_network.sigma, which an adamw checkpoint holds in its group
    without decay: the line must give the checkpoint's 0.001, not that group's 0."""
    donor = train(make_agent(tmp_path, optimizer='adamw', weight_decay=1e-3))
    child = make_agent(tmp_path, weight_decay=decay, seed=8)
    capsys.readouterr()
    child.set_full_state_weights(copy.deepcopy(donor.get_full_state_weights()))
    lines = [line for line in restore_lines(capsys) if "checkpoint's weight_decay " in line]
    assert lines == ([f"restore: the config changes the checkpoint's weight_decay {change}"] if change else [])
    assert decays(child.optimizer) == [decay]


def test_a_checkpoint_of_an_unfused_adam_resumes_under_the_gradient_scaler(tmp_path):
    """Release 1.6.1 built Adam without fused. torch's own loader takes that setting with the state; the scaler then
    hands its scale to an optimizer that was built fused, and torch's unfused step refuses it: the run stops at its
    first step. Here the settings are the config's. A CPU scaler stands in for fp16 on CUDA."""
    donor = train(make_agent(tmp_path, central_value={}))
    state = copy.deepcopy(donor.get_full_state_weights())
    for key in ('optimizer', 'assymetric_vf_optimizer'):
        state[key]['param_groups'][0]['fused'] = None
    child = make_agent(tmp_path, central_value={}, seed=8)
    for holder in (child, child.central_value_net):
        holder.scaler = torch.amp.GradScaler('cpu', init_scale=1024.0)
    child._last_scale = child.scaler.get_scale()
    child.set_full_state_weights(state)
    train(child, 1)
    assert child.skipped_steps == 0
    for module, start in ((child.model, donor.model), (child.central_value_net.model, donor.central_value_net.model)):
        assert all(torch.isfinite(p).all() for p in module.parameters())
        assert any(not torch.equal(p, q) for p, q in zip(module.parameters(), start.parameters()))


def assert_set_param_keeps_the_marked_group(tmp_path, spec, expected):
    """PBT's SET_PARAMS: weight_decay goes to the groups that decay, learning_rate to every group."""
    agent = make_agent(tmp_path, optimizer=spec, weight_decay=0.01)
    agent.set_param('weight_decay', 0.05)
    assert decays(agent.optimizer) == expected and agent.get_param('weight_decay') == 0.05
    agent.set_param('learning_rate', 2e-4)
    assert {group['lr'] for group in agent.optimizer.param_groups} == {2e-4}
    train(agent, 1)
    assert decays(agent.optimizer) == expected


@pytest.mark.parametrize('spec, expected', [(None, [0.05]), ('adamw', [0.05, 0.0]), ('sgd', [0.05, 0.0])])
def test_set_param_keeps_the_marked_group_at_zero(tmp_path, spec, expected):
    assert_set_param_keeps_the_marked_group(tmp_path, spec, expected)


def assert_in_process_transfer(tmp_path, spec):
    """A PBT transfer in process loads another member's checkpoint into the running learner."""
    donor = train(make_agent(tmp_path, optimizer=spec, weight_decay=0.03))
    member = train(make_agent(tmp_path, optimizer=spec, weight_decay=0.01, seed=8))
    member.reset_envs = lambda: None
    member.load_state_in_process(copy.deepcopy(donor.get_full_state_weights()))
    assert decays(member.optimizer) == [0.01, 0.0]
    assert all(torch.equal(p, q) for p, q in zip(member.model.parameters(), donor.model.parameters()))
    assert same_entries(state_by_name(donor.model, donor.optimizer), state_by_name(member.model, member.optimizer),
                        WEIGHTS + REST)
    train(member, 1)


def test_in_process_transfer_keeps_the_receivers_decay_and_the_marked_group(tmp_path):
    assert_in_process_transfer(tmp_path, 'adamw')


def test_a_learners_own_optimizer_without_a_weight_decay_key_restores(tmp_path, capsys):
    """A subclass may set self.optimizer itself. Rprop has no weight_decay: the restore and set_param write the
    key, as they did before, and report nothing."""
    def with_rprop():
        agent = make_agent(tmp_path, weight_decay=0.01)
        agent.optimizer = torch.optim.Rprop(agent.model.parameters(), 1e-3)
        return agent

    donor = train(with_rprop())
    child = with_rprop()
    capsys.readouterr()
    child.set_full_state_weights(copy.deepcopy(donor.get_full_state_weights()))
    assert restore_lines(capsys) == []
    child.set_param('weight_decay', 0.02)
    assert decays(child.optimizer) == [0.02]
    train(child, 1)


def test_only_rank_0_prints_the_optimizer_and_restore_lines(tmp_path, capsys):
    """Every rank of a multi-GPU run builds and restores the same optimizer; one line, not one per rank."""
    donor = train(make_agent(tmp_path, optimizer='adamw', weight_decay=0.01))
    child = make_agent(tmp_path, optimizer={'name': 'adamw', 'eps': 1e-6}, weight_decay=0.01, seed=8)
    for rank, expected in ((0, True), (1, False)):
        capsys.readouterr()
        child.global_rank = rank
        child.build_optimizer()
        child.set_full_state_weights(copy.deepcopy(donor.get_full_state_weights()))
        out = capsys.readouterr().out
        assert ('PPO optimizer: AdamW' in out) is expected
        assert ("restore: the config changes the checkpoint's eps 1e-08 -> 1e-06" in out) is expected


# mixed precision


def assert_fp16_trains(spec):
    """mixed_precision fp16 on CUDA: the gradient scaler steps the optimizer, parameters move and stay finite."""
    from tests.test_mixed_precision import make_cuda_ppo_agent
    agent, _ = make_cuda_ppo_agent(mixed_precision='fp16', truncate_grads=True, max_epochs=4, mini_epochs=2,
                                   optimizer=spec, weight_decay=0.01)
    assert agent.amp_dtype is torch.float16 and agent.scaler.is_enabled()
    before = [p.detach().clone() for p in agent.model.parameters()]
    agent.train()
    after = list(agent.model.parameters())
    assert all(torch.isfinite(p).all() for p in after)
    assert any(not torch.equal(a, b) for a, b in zip(after, before))
    assert 0 < agent.scaler.get_scale() <= 2.0 ** 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
@pytest.mark.parametrize('spec', SPECS, ids=str)
def test_fp16_trains_with_every_optimizer(spec):
    """The fused optimizers take the scaler's skip decision on the device, the others through its host-side
    check."""
    assert_fp16_trains(spec)


# several GPUs


def _nccl_rank(rank, world_size, port, results, train_dir, spec, grad_sync):
    os.environ.update({'RANK': str(rank), 'LOCAL_RANK': str(rank), 'WORLD_SIZE': str(world_size),
                       'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': str(port)})
    import torch.distributed as dist
    from tests.test_mixed_precision import make_cuda_ppo_agent
    agent, _ = make_cuda_ppo_agent(multi_gpu=True, multi_gpu_grad_sync=grad_sync, mixed_precision='fp16',
                                   truncate_grads=True, max_epochs=6, mini_epochs=2, learning_rate=1e-3,
                                   optimizer=spec, weight_decay=0.01, train_dir=train_dir)
    agent.train()
    state = [value for p in agent.model.parameters() for _, value in sorted(agent.optimizer.state[p].items())]
    tensors = [t.detach().double().flatten().cpu() for t in [*agent.model.parameters(), *state]]
    results[rank] = {'digest': torch.cat(tensors), 'entries': len(state), 'scale': agent.scaler.get_scale(),
                     'device': str(next(agent.model.parameters()).device)}
    dist.destroy_process_group()


def assert_two_gpus_stay_identical(tmp_path, spec, grad_sync):
    """Real NCCL with fp16. Each rank acts on its own samples and starts from its own seed; both skip the same steps
    and end with the same weights and the same optimizer state, bit for bit."""
    import torch.multiprocessing as mp
    port = 29840 + os.getpid() % 1000 + len(str((spec, grad_sync)))
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(_nccl_rank, args=(2, port, results, str(tmp_path), spec, grad_sync), nprocs=2, join=True)
        r0, r1 = results[0], results[1]
    assert (r0['device'], r1['device']) == ('cuda:0', 'cuda:1')
    assert r0['entries'] == r1['entries'] > 0 and r0['scale'] == r1['scale']
    assert torch.equal(r0['digest'], r1['digest'])


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs 2 GPUs')
@pytest.mark.parametrize('spec, grad_sync', [('adamw', 'ddp'), ({'name': 'sgd', 'momentum': 0.9}, 'flat_allreduce')],
                         ids=str)
def test_two_gpus_stay_identical(tmp_path, spec, grad_sync):
    assert_two_gpus_stay_identical(tmp_path, spec, grad_sync)
