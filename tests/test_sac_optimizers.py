"""SAC `optimizer` (`actor_optimizer`, `critic_optimizer`), `actor_weight_decay` and `critic_weight_decay`.

The default stays one Adam param group without decay per network. With a coefficient the weight tensors decay;
the biases, the normalization gains and the flash_sac weights that are re-projected after every step do not (by
name, on the default and the flash_sac networks). A restore keeps the config's decay and optimizer settings, says
what it changed, and keeps every parameter's step and moments across the param group layouts. Every torch optimizer
of the registry trains; a captured update takes the fused Adam and AdamW only. Two ranks (gloo, CPU) stay identical
with decay; fp16 training and a captured update are tested on CUDA. Muon is in tests/test_muon.py."""
import copy
import gc
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_sac_correctness import make_fake_env_sac_agent
from test_sac_flash import flash_network, make_agent

from rl_games.envs.test.point_mass_tracking import PointMassTracking


@pytest.fixture(autouse=True)
def few_threads():
    # many small CPU ops: dozens of intra-op threads on a busy box make them crawl
    before = torch.get_num_threads()
    torch.set_num_threads(min(4, before))
    yield
    torch.set_num_threads(before)


def plain_agent(**config):
    """The default SAC network (MLP actor, twin MLP critic) on the fake env of test_sac_correctness."""
    agent, _ = make_fake_env_sac_agent(**config)
    return agent


def flash_agent(**config):
    """The flash_sac network with a window encoder and two action groups on the point-mass task."""
    env = PointMassTracking(16, num_groups=2, seed=3)
    window = {'size': 8, 'steps': 4, 'hidden': 16, 'latent': 8}
    return make_agent(env, flash_network(window=window), seed=3, **config)


AGENTS = {'default': plain_agent, 'flash_sac': flash_agent}
DECAY = {'actor_weight_decay': 0.01, 'critic_weight_decay': 0.02}


def groups_by_name(agent, which):
    """The parameter names of each param group of the actor's or the critic's optimizer."""
    names = {id(p): name for name, p in getattr(agent.model.sac_network, which).named_parameters()}
    return [[names[id(p)] for p in group['params']] for group in getattr(agent, f'{which}_optimizer').param_groups]


def decays(optimizer):
    return [group['weight_decay'] for group in optimizer.param_groups]


def betas(optimizer):
    return {tuple(group['betas']) for group in optimizer.param_groups if 'betas' in group}


def assert_temperature_on_plain_adam(agent):
    optimizer = agent.log_alpha_optimizer
    group, = optimizer.param_groups
    assert type(optimizer) is torch.optim.Adam
    assert len(group['params']) == 1 and group['params'][0] is agent.log_alpha
    assert group['weight_decay'] == 0 and not group['decoupled_weight_decay']


# the default


@pytest.mark.parametrize('network', sorted(AGENTS))
def test_default_is_one_adam_group_without_decay(network, capsys):
    for config in ({}, {'optimizer': 'Adam'}, {'optimizer': None, 'actor_optimizer': None}):
        agent = AGENTS[network](**config)
        assert 'optimizer:' not in capsys.readouterr().out
        for which, lr in (('actor', agent.actor_lr), ('critic', agent.critic_lr)):
            module, optimizer = getattr(agent.model.sac_network, which), getattr(agent, f'{which}_optimizer')
            assert type(optimizer) is torch.optim.Adam
            group, = optimizer.param_groups
            assert [id(p) for p in group['params']] == [id(p) for p in module.parameters()]
            assert group['weight_decay'] == 0 and not group['decoupled_weight_decay']
            # what a checkpoint stores: the state dict of the optimizer torch builds from module.parameters()
            reference = torch.optim.Adam(module.parameters(), lr=lr, betas=[0.9, 0.999], fused=True)
            assert repr(optimizer.state_dict()) == repr(reference.state_dict())
        assert_temperature_on_plain_adam(agent)


def test_ppo_weight_decay_key_is_not_read(capsys):
    agent = plain_agent(weight_decay=0.01)
    assert 'SAC does not read weight_decay' in capsys.readouterr().out
    for optimizer in (agent.actor_optimizer, agent.critic_optimizer):
        assert type(optimizer) is torch.optim.Adam and decays(optimizer) == [0]


def test_decay_keys_without_a_value_mean_no_decay():
    agent = flash_agent(actor_weight_decay=None, critic_weight_decay=None)
    assert agent.actor_weight_decay == agent.critic_weight_decay == 0.0
    assert decays(agent.actor_optimizer) == decays(agent.critic_optimizer) == [0]


def test_actor_and_critic_optimizer_override_optimizer():
    agent = plain_agent(optimizer='adamw', critic_optimizer={'name': 'sgd', 'momentum': 0.9})
    assert type(agent.actor_optimizer) is torch.optim.AdamW and type(agent.critic_optimizer) is torch.optim.SGD
    assert {group['momentum'] for group in agent.critic_optimizer.param_groups} == {0.9}
    agent = plain_agent(actor_optimizer='radam')
    assert type(agent.actor_optimizer) is torch.optim.RAdam and type(agent.critic_optimizer) is torch.optim.Adam
    # a key that is present without a value falls back to `optimizer`
    agent = flash_agent(optimizer='adamw', actor_optimizer=None, critic_optimizer=None)
    assert agent.config['actor_optimizer'] is None and agent.config['critic_optimizer'] is None
    assert type(agent.actor_optimizer) is torch.optim.AdamW and type(agent.critic_optimizer) is torch.optim.AdamW
    assert_temperature_on_plain_adam(agent)


@pytest.mark.parametrize('spec', [None, 'adamw', 'nadam', 'radam'])
def test_actor_betas_and_critic_betas_reach_the_optimizers_that_take_betas(spec):
    agent = plain_agent(optimizer=spec, actor_betas=[0.5, 0.9], critic_betas=[0.6, 0.95], **DECAY)
    assert betas(agent.actor_optimizer) == {(0.5, 0.9)} and betas(agent.critic_optimizer) == {(0.6, 0.95)}
    assert betas(agent.log_alpha_optimizer) == {(0.9, 0.999)}
    # betas in the optimizer's mapping go before the key
    agent = plain_agent(optimizer={'name': spec or 'adam', 'betas': [0.7, 0.8]}, actor_betas=[0.5, 0.9])
    assert betas(agent.actor_optimizer) == betas(agent.critic_optimizer) == {(0.7, 0.8)}
    # an optimizer without betas is built without them
    agent = plain_agent(optimizer='sgd', actor_betas=[0.5, 0.9])
    assert betas(agent.actor_optimizer) == set()


@pytest.mark.parametrize('config, message', [
    ({'optimizer': 'lion'}, "SAC actor: unknown optimizer 'lion'"),
    ({'critic_optimizer': {'name': 'adamw', 'momentum': 0.9}}, "SAC critic: optimizer 'adamw' has no setting momentum"),
    ({'actor_weight_decay': -0.01}, 'SAC actor: weight decay must be a number >= 0'),
])
def test_bad_values_are_refused(config, message):
    with pytest.raises(ValueError, match=message):
        plain_agent(**config)


# which tensors decay


@pytest.mark.parametrize('name, cls', [('adam', torch.optim.Adam), ('adamw', torch.optim.AdamW)])
def test_weights_of_the_default_network_decay(name, cls, capsys):
    agent = plain_agent(optimizer=name, **DECAY)
    out = capsys.readouterr().out
    # actor 4 -> 256 -> 256 -> 4 (mean and log-std of 2 actions)
    assert f'SAC actor optimizer: {cls.__name__}, weight decay 0.01 on 3 of 6 tensors (67,584 of 68,100 values)' in out
    assert f'SAC critic optimizer: {cls.__name__}, weight decay 0.02 on 6 of 12 tensors' in out
    assert type(agent.actor_optimizer) is cls and type(agent.critic_optimizer) is cls
    assert groups_by_name(agent, 'actor') == [[f'trunk.{i}.weight' for i in (0, 2, 4)],
                                              [f'trunk.{i}.bias' for i in (0, 2, 4)]]
    assert groups_by_name(agent, 'critic') == [[f'{q}.{i}.weight' for q in ('Q1', 'Q2') for i in (0, 2, 4)],
                                               [f'{q}.{i}.bias' for q in ('Q1', 'Q2') for i in (0, 2, 4)]]
    assert decays(agent.actor_optimizer) == [0.01, 0.0] and decays(agent.critic_optimizer) == [0.02, 0.0]
    for optimizer in (agent.actor_optimizer, agent.critic_optimizer):
        assert [group['decoupled_weight_decay'] for group in optimizer.param_groups] == [name == 'adamw'] * 2
    assert_temperature_on_plain_adam(agent)


def test_weights_of_the_flash_network_decay_where_no_projection_holds_them(capsys):
    """The window encoder and the policy head decay. The unit-norm linear layers do not: they are re-projected
    after every step. Nor do the gains and biases, also where the ensemble critic stacks them as 2-D tensors."""
    agent = flash_agent(optimizer='adamw', **DECAY)
    out = capsys.readouterr().out
    assert 'SAC actor optimizer: AdamW, weight decay 0.01 on 12 of 44 tensors (1,216 of 22,200 values)' in out
    assert 'SAC critic optimizer: AdamW, weight decay 0.02 on 4 of 20 tensors (480 of 98,356 values)' in out
    encoder = [f'encoder.{layer}' for layer in ('conv_in', 'conv1', 'conv2', 'head')]
    weights = [f'{layer}.weight' for layer in encoder]
    biases = [f'{layer}.bias' for layer in encoder]
    trunk = ['trunk.in_norm.weight', 'trunk.in_norm.bias', 'trunk.in_proj.weight', 'trunk.blocks.0.w1.weight',
             'trunk.blocks.0.norm1.weight', 'trunk.blocks.0.norm1.bias', 'trunk.blocks.0.w2.weight',
             'trunk.blocks.0.norm2.weight', 'trunk.blocks.0.norm2.bias', 'trunk.out_norm.weight']

    decay, rest = groups_by_name(agent, 'actor')
    head = ['head.mu.weight', 'head.log_std.weight']
    assert decay == [f'towers.{t}.{name}' for t in (0, 1) for name in weights + head]
    assert rest == [f'towers.{t}.{name}' for t in (0, 1)
                    for name in biases + trunk + ['head.mu.bias', 'head.log_std.bias']]

    decay, rest = groups_by_name(agent, 'critic')
    assert decay == weights
    assert rest == ['out_bias'] + biases + trunk + ['out_proj.weight']
    # the ensemble's gains and biases have two dimensions, its weights three: none of them decays
    critic = agent.model.sac_network.critic
    assert all(critic.get_parameter(name).ndim >= 2 for name in ['out_bias', 'out_proj.weight'] + trunk)

    assert decays(agent.actor_optimizer) == [0.01, 0.0] and decays(agent.critic_optimizer) == [0.02, 0.0]
    assert_temperature_on_plain_adam(agent)


def test_a_decay_with_no_tensor_to_act_on_is_named_at_start(capsys):
    """The flash_sac critic without a window encoder: every weight is re-projected, so critic_weight_decay does
    nothing, and the start-up line says so."""
    env = PointMassTracking(16, num_groups=2, seed=3)
    agent = make_agent(env, flash_network(), seed=3, optimizer='adamw', **DECAY)
    out = capsys.readouterr().out
    assert 'SAC critic optimizer: AdamW, weight decay 0.02 on 0 of 12 tensors (0 of 97,836 values)' in out
    assert decays(agent.critic_optimizer) == [0.0] and decays(agent.actor_optimizer) == [0.01, 0.0]


# restore


def trained(build, **config):
    """An agent after a short run, and a copy of its full checkpoint state."""
    agent = build(**config)
    agent.train()
    assert agent.update_counter > 0 and agent.actor_steps > 0
    return agent, copy.deepcopy(agent.get_full_state_weights())


def moments(agent, which):
    """{parameter name: its entry of the optimizer's state (step, exp_avg, exp_avg_sq)}."""
    optimizer = getattr(agent, f'{which}_optimizer')
    return {name: optimizer.state[p] for name, p in getattr(agent.model.sac_network, which).named_parameters()}


def restore_lines(capsys):
    return [line for line in capsys.readouterr().out.splitlines() if line.startswith('restore:')]


@pytest.mark.parametrize('network', sorted(AGENTS))
@pytest.mark.parametrize('donor_decay, decay', [(0.0, 0.01), (0.01, 0.0), (0.01, 0.03)])
def test_restore_takes_the_decay_from_the_config_and_keeps_the_moments(network, donor_decay, decay, capsys):
    """A default checkpoint (one group) into the two groups of adamw, and other coefficients."""
    donor, state = trained(AGENTS[network], optimizer='adam' if donor_decay == 0 else 'adamw',
                           actor_weight_decay=donor_decay, critic_weight_decay=donor_decay)
    assert len(donor.actor_optimizer.param_groups) == (1 if donor_decay == 0 else 2)
    child = AGENTS[network](optimizer='adamw', actor_weight_decay=decay, critic_weight_decay=decay)
    capsys.readouterr()
    child.set_full_state_weights(state)
    line, = restore_lines(capsys)
    for which in ('actor', 'critic'):
        assert f"the config changes the checkpoint's {which}_weight_decay {donor_decay:g} -> {decay:g}" in line
        assert decays(getattr(child, f'{which}_optimizer')) == [decay, 0.0]
        saved, loaded = moments(donor, which), moments(child, which)
        for name in saved:
            assert sorted(saved[name]) == sorted(loaded[name]) == ['exp_avg', 'exp_avg_sq', 'step'], name
            assert float(loaded[name]['step']) > 0 and loaded[name]['exp_avg_sq'].abs().sum() > 0, name
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                assert torch.equal(saved[name][key], loaded[name][key]), (name, key)
    assert_temperature_on_plain_adam(child)


def rates(agent):
    return [{float(group['lr']) for group in optimizer.param_groups}
            for optimizer in (agent.actor_optimizer, agent.critic_optimizer, agent.log_alpha_optimizer)]


def test_restore_takes_the_settings_and_the_learning_rates_from_the_config_and_says_so(capsys):
    """All three optimizers: the settings and the rates are the config's, and one line names what they replace."""
    _, state = trained(plain_agent, actor_lr=1e-3, critic_lr=5e-4, alpha_lr=7e-4)
    child = plain_agent(actor_betas=[0.5, 0.9], critic_betas=[0.6, 0.95], alphas_betas=[0.7, 0.9], actor_lr=4e-4,
                        critic_lr=5e-4, alpha_lr=1e-4, critic_optimizer={'name': 'adam', 'eps': 1e-6})
    capsys.readouterr()
    child.set_full_state_weights(state)
    line, = restore_lines(capsys)
    assert "actor: the config changes the checkpoint's betas (0.9, 0.999) -> (0.5, 0.9)" in line
    assert "critic: the config changes the checkpoint's betas (0.9, 0.999) -> (0.6, 0.95)" in line
    assert "critic: the config changes the checkpoint's eps 1e-08 -> 1e-06" in line
    assert "alpha: the config changes the checkpoint's betas (0.9, 0.999) -> (0.7, 0.9)" in line
    assert "the config changes the checkpoint's actor_lr 0.001 -> 0.0004" in line
    assert "the config changes the checkpoint's alpha_lr 0.0007 -> 0.0001" in line
    assert 'critic_lr' not in line
    assert betas(child.actor_optimizer) == {(0.5, 0.9)} and betas(child.critic_optimizer) == {(0.6, 0.95)}
    assert betas(child.log_alpha_optimizer) == {(0.7, 0.9)}
    assert child.critic_optimizer.param_groups[0]['eps'] == 1e-6
    assert rates(child) == [{4e-4}, {5e-4}, {1e-4}]


def test_the_groups_a_subclass_makes_keep_their_rates_and_decays_through_a_restore(capsys):
    """An optimizer of its own for the critic and a param group added to the actor's: these values are not the
    config's, so they are the checkpoint's. The actor's first group follows the config."""
    def subclassed(critic_lrs, extra_lr, **config):
        agent = plain_agent(**config)
        first, *others = agent.model.sac_network.critic.parameters()
        agent.critic_optimizer = torch.optim.AdamW([{'params': [first], 'lr': critic_lrs[0]}, {'params': others}],
                                                   critic_lrs[1], weight_decay=0.05)
        extra = torch.nn.Parameter(torch.ones(3))
        agent.actor_optimizer.add_param_group({'params': [extra], 'lr': extra_lr, 'weight_decay': 0.1})
        return agent

    _, state = trained(subclassed, critic_lrs=(5e-5, 5e-4), extra_lr=1e-5, actor_lr=1e-3)
    child = subclassed(critic_lrs=(1.0, 1.0), extra_lr=1.0, actor_lr=4e-4)
    capsys.readouterr()
    child.set_full_state_weights(state)
    assert restore_lines(capsys) == ["restore: the config changes the checkpoint's actor_lr 0.001 -> 0.0004"]
    assert [group['lr'] for group in child.actor_optimizer.param_groups] == [4e-4, 1e-5]
    assert [group['lr'] for group in child.critic_optimizer.param_groups] == [5e-5, 5e-4]
    assert (decays(child.actor_optimizer), decays(child.critic_optimizer)) == ([0.0, 0.1], [0.05, 0.05])


def test_another_optimizer_starts_from_a_checkpoint_at_its_own_learning_rate(capsys):
    """An Adam checkpoint restored with SGD, whose steps need a much larger rate."""
    _, state = trained(plain_agent, actor_lr=3e-4)
    child = plain_agent(actor_optimizer='sgd', actor_lr=0.01, **DECAY)
    assert len(child.actor_optimizer.param_groups) == 2
    capsys.readouterr()
    child.set_full_state_weights(state)
    assert rates(child)[0] == {0.01}
    assert "the config changes the checkpoint's actor_lr 0.0003 -> 0.01" in restore_lines(capsys)[0]


def test_the_cosine_schedule_continues_after_a_restore_from_the_learning_rate_of_the_config(capsys):
    schedule = dict(lr_schedule='cosine', lr_warmup_steps=0, lr_decay_steps=1000)
    donor, state = trained(plain_agent, actor_lr=1e-3, **schedule)
    child = plain_agent(actor_lr=4e-4, max_epochs=4, resume_refill_frames=0, **schedule)
    capsys.readouterr()
    child.set_full_state_weights(state)
    assert restore_lines(capsys) == []
    child.train()
    assert child.update_counter > donor.update_counter
    assert all(3.9e-4 < rate < 4e-4 for rate in rates(child)[0])


def test_a_checkpoint_of_unfused_adams_resumes_under_the_gradient_scalers():
    """Release 1.6.1 built SAC's three optimizers without fused. A scaler hands its scale to an optimizer that was
    built fused, and torch's unfused step refuses it: none of the three may take the setting from the checkpoint.
    CPU scalers stand in for fp16 on CUDA."""
    donor, state = trained(plain_agent)
    for name in ('actor', 'critic', 'log_alpha'):
        state[f'{name}_optimizer']['param_groups'][0]['fused'] = None
    child = plain_agent(max_epochs=4, resume_refill_frames=0)
    child.critic_scaler, child.actor_scaler = (torch.amp.GradScaler('cpu', init_scale=1024.0) for _ in range(2))
    child.set_full_state_weights(state)
    child.train()
    assert child.update_counter > donor.update_counter and child.actor_steps > donor.actor_steps
    assert all(torch.isfinite(p).all() for p in child.model.parameters())


@pytest.mark.parametrize('network', sorted(AGENTS))
@pytest.mark.parametrize('donor_decay, decay', [(0.0, 0.01), (0.01, 0.0)])
def test_run_restored_into_the_other_layout_trains_on(network, donor_decay, decay):
    """One group (the default adam) into the two of a decay, and the two back into one."""
    donor, state = trained(AGENTS[network], actor_weight_decay=donor_decay, critic_weight_decay=donor_decay)
    child = AGENTS[network](actor_weight_decay=decay, critic_weight_decay=decay, max_epochs=4,
                            resume_refill_frames=0)
    assert len(donor.actor_optimizer.param_groups) != len(child.actor_optimizer.param_groups)
    child.set_full_state_weights(state)
    child.train()
    assert child.update_counter > donor.update_counter
    for which in ('actor', 'critic'):
        steps = {float(entry['step']) for entry in moments(child, which).values()}
        assert len(steps) == 1 and steps.pop() > float(next(iter(moments(donor, which).values()))['step'])
    assert all(torch.isfinite(p).all() for p in child.model.parameters())


def assert_trains_and_restores(build, spec, **config):
    """A short run with the optimizer, restored into the same config and trained on."""
    donor, state = trained(build, optimizer=spec, **DECAY, **config)
    child = build(optimizer=spec, max_epochs=4, resume_refill_frames=0, **DECAY, **config)
    child.set_full_state_weights(state)
    assert repr(child.actor_optimizer.state_dict()) == repr(donor.actor_optimizer.state_dict())
    child.train()
    assert child.update_counter > donor.update_counter
    assert all(torch.isfinite(p).all() for p in child.model.parameters())
    return donor


@pytest.mark.parametrize('network', sorted(AGENTS))
@pytest.mark.parametrize('spec', ['nadam', 'radam', {'name': 'sgd', 'momentum': 0.9}])
def test_every_optimizer_trains_and_restores(network, spec, capsys):
    """Each torch optimizer of the registry; a default checkpoint restored into it starts without the saved
    state, which is another rule's."""
    capsys.readouterr()
    assert_trains_and_restores(AGENTS[network], spec)
    assert restore_lines(capsys) == []
    _, default_state = trained(AGENTS[network])
    child = AGENTS[network](optimizer=spec, **DECAY)
    capsys.readouterr()
    child.set_full_state_weights(default_state)
    count = sum(len(group['params']) for group in child.actor_optimizer.param_groups)
    rule = child.actor_optimizer.param_groups[0]['rule']
    assert (f"actor: the checkpoint's optimizer state of {count} tensors is not loaded: it is adam's, not {rule}'s"
            in capsys.readouterr().out)
    assert not any(child.actor_optimizer.state.get(p) for p in child.model.sac_network.actor.parameters())


@pytest.mark.parametrize('config, key', [
    ({'optimizer': 'nadam'}, 'actor_optimizer'), ({'optimizer': 'radam'}, 'actor_optimizer'),
    ({'optimizer': 'sgd'}, 'actor_optimizer'), ({'critic_optimizer': 'sgd'}, 'critic_optimizer'),
    ({'optimizer': {'name': 'adamw', 'fused': False}}, 'actor_optimizer'),
])
def test_captured_update_takes_fused_adam_and_adamw_only(config, key):
    """update_cuda_graph is refused at start for every other optimizer, before the device is looked at."""
    with pytest.raises(ValueError, match=f'update_cuda_graph needs {key}: adam or adamw, and fused'):
        flash_agent(update_cuda_graph=True, **config)
    for name in ('adam', 'adamw'):  # these pass the optimizer check; the device check then stops the CPU agent
        with pytest.raises(ValueError, match='update_cuda_graph needs the flash_sac network on a CUDA device'):
            flash_agent(update_cuda_graph=True, optimizer=name, **DECAY)


# several ranks


def _rank(rank, world_size, port, results, spec):
    os.environ.update({'RANK': str(rank), 'LOCAL_RANK': str(rank), 'WORLD_SIZE': str(world_size),
                       'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': str(port)})
    torch.set_num_threads(2)
    import torch.distributed as dist
    env = PointMassTracking(16, num_groups=2, seed=10 + rank)
    # the critic of this network has no 2-D weight (its members are stacked): it stays on AdamW
    agent = make_agent(env, flash_network(), seed=rank, multi_gpu=True, multi_gpu_backend='gloo', max_epochs=3,
                       mixed_precision=False, actor_optimizer=spec, critic_optimizer='adamw', **DECAY)
    agent.train()
    tensors = [v.double().flatten() for v in agent.model.state_dict().values() if v.is_floating_point()]
    results[rank] = {'digest': torch.cat(tensors + [agent.log_alpha.detach().double().flatten()]),
                     'updates': agent.update_counter,
                     'groups': [groups_by_name(agent, 'actor'), groups_by_name(agent, 'critic')],
                     'rules': [group.get('rule') for group in agent.actor_optimizer.param_groups],
                     'decays': [decays(agent.actor_optimizer), decays(agent.critic_optimizer)]}
    dist.destroy_process_group()


def two_ranks(spec, port):
    """The results of two gloo ranks on CPU that train the flash_sac actor with the optimizer ``spec``."""
    import torch.multiprocessing as mp
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(_rank, args=(2, port + os.getpid() % 1000, results, spec), nprocs=2, join=True)
        return results[0], results[1]


def test_ranks_with_weight_decay_stay_identical():
    """Data-parallel SAC on a 2-process gloo group on CPU: the ranks build the same param groups in the same
    order and hold identical networks after training with decay."""
    r0, r1 = two_ranks('adamw', 29780)
    assert r0['groups'] == r1['groups'] and r0['rules'] == r1['rules'] == [None, None]
    assert r0['decays'] == r1['decays'] == [[0.01, 0.0], [0.0]]
    assert r0['updates'] == r1['updates'] > 0
    assert torch.equal(r0['digest'], r1['digest'])


# mixed precision and captured updates


def assert_fp16_trains(spec):
    """mixed_precision fp16 on CUDA, not captured. A run in which the scaler skipped every step must fail: the
    actor and the critic have moved, every parameter has optimizer state, and the scales are in range."""
    # the scale starts at 65,536 and every step is skipped until it fits: 2 epochs would leave the actor 7 steps
    agent, _ = make_fake_env_sac_agent(device='cuda:0', mixed_precision='fp16', max_epochs=4, optimizer=spec, **DECAY)
    assert agent.critic_scaler.is_enabled() and agent.actor_scaler.is_enabled()
    net = agent.model.sac_network
    before = {which: [p.detach().clone() for p in getattr(net, which).parameters()] for which in ('actor', 'critic')}
    agent.train()
    assert all(torch.isfinite(p).all() for p in agent.model.parameters())
    for which in ('actor', 'critic'):
        module, optimizer = getattr(net, which), getattr(agent, f'{which}_optimizer')
        assert any(not torch.equal(p, q) for p, q in zip(module.parameters(), before[which])), which
        assert all(optimizer.state.get(p) for p in module.parameters()), which
    for scaler in (agent.critic_scaler, agent.actor_scaler):
        assert 0 < scaler.get_scale() <= 2.0 ** 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
@pytest.mark.parametrize('spec', ['adamw', 'nadam', 'radam', {'name': 'sgd', 'momentum': 0.9}], ids=str)
def test_fp16_trains_with_every_optimizer(spec):
    """The gradient scalers step each optimizer: the fused ones take the skip decision on the device, the others
    through the scaler's host-side check."""
    assert_fp16_trains(spec)


@pytest.fixture
def repeatable_updates():
    """For the captured update below. With torch's default CUDA kernels two eager updates of one state differ by up to
    1e-4. And a CUDA graph of an earlier agent that Python frees during a capture invalidates that capture."""
    gc.collect()
    before = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(before[0], warn_only=before[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
@pytest.mark.parametrize('amp', [False, 'fp16'])
def test_captured_update_with_fused_adamw_and_two_groups_matches_eager(amp, repeatable_updates):
    """update_cuda_graph: the replayed update decays as the eager one, the LR schedule reaches both param groups,
    and a checkpoint with one group per optimizer restores into the two groups and is captured again."""
    from test_sac_cuda_graph import _restore, _snapshot, _state

    def build(max_epochs, **config):
        env = PointMassTracking(64, num_groups=2, seed=3, device='cuda')
        window = {'size': 8, 'steps': 4, 'hidden': 16, 'latent': 8}  # the encoder's weights are the ones that decay
        return make_agent(env, flash_network(actor_units=32, critic_units=64, blocks=2, window=window), seed=3,
                          device='cuda', update_cuda_graph=True, mixed_precision=amp, lr_schedule='cosine',
                          batch_size=128, max_epochs=max_epochs, replay_memory_efficient=True, **config)

    def replay_matches_eager(agent):
        assert set(agent.graph_step.graphs) == {False, True}
        agent.set_train()
        batch = agent.replay_buffer.sample_batch(agent.batch_size)
        batch = {'obs': batch['obs'], 'action': batch['action'], 'reward': agent.reward_scaler.scale(batch['reward']),
                 'next_obs': batch['next_obs'], 'done': batch['done'], 'discount': batch['discount']}
        for branch in (False, True):
            snap = _snapshot(agent)
            replayed = agent.graph_step(batch, branch)
            after_graph = [t.detach().clone() for t in _state(agent)]
            _restore(agent, snap)
            eager = agent._update_step(batch, branch)
            for a, b in zip(after_graph, _state(agent)):
                assert torch.allclose(a.float(), b.float(), rtol=1e-5, atol=1e-6)
            for key, value in eager.items():
                assert torch.allclose(replayed[key].float(), value.float(), rtol=1e-4, atol=1e-6), key

    def two_captured_groups(agent):
        for optimizer in (agent.actor_optimizer, agent.critic_optimizer):
            assert type(optimizer) is torch.optim.AdamW and decays(optimizer) == [0.01, 0.0]
            lrs = [group['lr'] for group in optimizer.param_groups]
            assert all(torch.is_tensor(lr) and lr.is_cuda for lr in lrs) and lrs[0] is not lrs[1]
            assert float(lrs[0]) == float(lrs[1]) < 1e-3  # the cosine schedule wrote both
            assert all(group['fused'] and group['capturable'] for group in optimizer.param_groups)

    torch.manual_seed(0)
    decay = {'optimizer': 'adamw', 'actor_weight_decay': 0.01, 'critic_weight_decay': 0.01}
    agent = build(2, **decay)
    agent.train()  # fills the replay; runs the eager warm-up and captures both branches
    two_captured_groups(agent)
    replay_matches_eager(agent)

    donor = build(2)
    donor.train()
    state = copy.deepcopy(donor.get_full_state_weights())
    child = build(4, resume_refill_frames=0, **decay)
    child.set_full_state_weights(state)
    assert not child.graph_step.graphs
    child.train()
    assert child.update_counter > donor.update_counter
    two_captured_groups(child)
    replay_matches_eager(child)
