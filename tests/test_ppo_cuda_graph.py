"""update_cuda_graph for continuous PPO: a replayed gradient step trains exactly as the ordinary one."""
import copy
import gc

import pytest
import torch

from rl_games.algos_torch.a2c_continuous import A2CAgent
from rl_games.algos_torch.sac_helper import CudaGraphStep
from tests.test_critical_fixes import make_cartpole_agent
from tests.test_mixed_precision import cuda, make_cuda_ppo_agent
from tests.test_ppo_masking import make_ppo_agent
from tests.test_sac_correctness import ACT_DIM, OBS_DIM, SameStepFakeVecEnv

TRAINING = dict(normalize_input=True, normalize_value=True, mini_epochs=3, minibatch_size=30, truncate_grads=True,
                learning_rate=3e-3, bounds_loss_coef=0.01, torch_compile=False)
ADAPTIVE = dict(lr_schedule='adaptive', kl_threshold=0.002, max_lr=1e-2)
MIRROR = {'obs_perm': range(OBS_DIM), 'obs_sign': [-1.0] * OBS_DIM,
          'act_perm': range(ACT_DIM), 'act_sign': [-1.0] * ACT_DIM}


def make_agent(captured, compiled=False, **config):
    agent, _ = make_cuda_ppo_agent(**{**TRAINING, **config}, update_cuda_graph=captured)
    if compiled:
        agent.model = torch.compile(agent.model)   # as torch_runner does after the agent is built
    agent.eager_steps = 0
    gradient_step = agent._gradient_step

    def counted(batch):
        agent.eager_steps += 1
        return gradient_step(batch)

    agent._gradient_step = counted
    agent.init_tensors()
    agent.obs = agent.env_reset()
    return agent


def train(agent, epochs):
    """What the epochs return and log, epoch by epoch."""
    history = []
    for _ in range(epochs):
        agent.update_epoch()
        *_, a_losses, c_losses, b_losses, entropies, kls, last_lr, _ = agent.train_epoch()
        history.append([torch.stack(list(x)) for x in (a_losses, c_losses, b_losses, entropies, kls)]
                       + [v[0] for v in agent.aux_loss_dict.values()]
                       + [torch.tensor([last_lr, agent.last_lr, *agent.scheduler_stats.values()])])
        agent.dataset.update_values_dict(None)
    return history


def learner_state(agent):
    state = {k.replace('_orig_mod.', ''): v for k, v in agent.model.state_dict().items()}
    for i, moments in enumerate(agent.optimizer.state.values()):
        state.update({f'{i}.{k}': v for k, v in moments.items()})
    return {k: v.detach().clone() for k, v in state.items()}


def assert_same(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


@cuda
@pytest.mark.parametrize('config', [
    {},
    ADAPTIVE,
    dict(ADAPTIVE, env_cls=SameStepFakeVecEnv, schedule_type='standard'),
    dict(ADAPTIVE, clip_value=True, entropy_coef=0.01, weight_decay=1e-3, kl_reference='rollout'),
    dict(ADAPTIVE, kl_schedule_source='optimizer_step'),
    dict(ADAPTIVE, mixed_precision='bf16'),
    dict(ADAPTIVE, use_diagnostics=True),
    dict(ADAPTIVE, compiled=True),
    dict(symmetry_loss={'coef': 0.5, 'maps': MIRROR}),
    dict(model='continuous_a2c_tanh'),
], ids=['constant_lr', 'adaptive_lr', 'no_masks', 'more_losses', 'step_kl', 'bf16', 'diagnostics', 'compiled',
        'symmetry', 'tanh'])
def test_a_captured_run_equals_the_ordinary_one(config, monkeypatch):
    # the checks of torch.distributions read values back; torch.compile switches them off for the whole process
    monkeypatch.setattr(torch.distributions.Distribution, '_validate_args', True)
    ordinary, captured = make_agent(False, **config), make_agent(True, **config)
    results = []
    for agent in (ordinary, captured):
        torch.cuda.manual_seed(3)
        results.append(train(agent, 4))

    steps = 4 * 3 * len(captured.dataset)
    assert ordinary.eager_steps == steps
    assert captured.eager_steps == 4 and len(captured.graph_step.graphs) == 1, 'three warm-up steps and the capture'
    assert_same(results[1], results[0])
    assert_same(learner_state(captured), learner_state(ordinary))
    if captured.use_diagnostics:
        assert_same(captured.diagnostics.diag_dict, ordinary.diagnostics.diag_dict)


@cuda
def test_changed_hyperparameters_reach_the_captured_step():
    agents = [make_agent(captured, bound_loss_type='regularisation') for captured in (False, True)]
    for agent in agents:
        torch.cuda.manual_seed(3)
        train(agent, 2)
        for key, value in (('learning_rate', 1e-3), ('e_clip', 0.1), ('grad_norm', 0.5), ('critic_coef', 2.0),
                           ('entropy_coef', 0.02), ('bounds_loss_coef', 0.1), ('weight_decay', 1e-2)):
            agent.set_param(key, value)
            train(agent, 1)   # after each one: a new capture for one key would pick up the others

    assert_same(learner_state(agents[1]), learner_state(agents[0]))


def write_lr(agent):
    for group in agent.optimizer.param_groups:
        group['lr'] = 1e-4


def write_betas(agent):
    for group in agent.optimizer.param_groups:
        group['betas'] = (0.5, 0.9)


def freeze_the_trunk(agent):
    for parameter in agent.model.a2c_network.actor_mlp.parameters():
        parameter.requires_grad = False
        parameter.grad = None


def replace_the_weights(agent):
    parameters = list(agent.model.parameters())
    torch.nn.utils.vector_to_parameters(torch.nn.utils.parameters_to_vector(parameters).detach() * 0.9, parameters)


def replace_the_optimizer(agent):
    # with the same settings: only the optimizer itself is another one
    state = copy.deepcopy(agent.optimizer.state_dict())
    agent.optimizer = torch.optim.Adam(agent.model.parameters(), 1e-3, fused=True)
    agent.optimizer.load_state_dict(state)
    for moments in agent.optimizer.state.values():
        moments['exp_avg'].zero_()


@cuda
@pytest.mark.parametrize('change', [
    write_lr, write_betas, freeze_the_trunk, replace_the_weights, replace_the_optimizer,
    lambda agent: setattr(agent, 'symmetry_loss_coef', 0.05), lambda agent: setattr(agent, 'clip_value', True),
], ids=['lr', 'betas', 'freeze', 'weights', 'optimizer', 'symmetry_loss_coef', 'clip_value'])
def test_what_an_observer_changes_reaches_the_captured_step(change):
    agents = [make_agent(captured, **ADAPTIVE, symmetry_loss={'coef': 0.5, 'maps': MIRROR}) for captured in (False, True)]
    for agent in agents:
        torch.cuda.manual_seed(3)
        train(agent, 2)
        change(agent)
        train(agent, 2)

    assert_same(learner_state(agents[1]), learner_state(agents[0]))


@cuda
def test_released_layers_train_again():
    agent = make_agent(True)
    trunk = list(agent.model.a2c_network.actor_mlp.parameters())
    freeze_the_trunk(agent)
    train(agent, 2)
    before = [p.detach().clone() for p in trunk]
    for parameter in trunk:
        parameter.requires_grad = True
    train(agent, 2)
    assert not any(torch.equal(p, old) for p, old in zip(trunk, before))


@cuda
def test_a_lr_written_at_every_step_does_not_stop_the_replay():
    # as in agents that kept the train_actor_critic of 1.6.5
    agent = make_agent(True)
    step = agent.calc_gradients
    agent.calc_gradients = lambda batch: (step(batch), write_lr(agent))
    train(agent, 4)
    assert agent.eager_steps == 4


@cuda
def test_no_garbage_collection_during_the_capture():
    # it can free the graph of an earlier agent, which breaks the capture
    collecting = []
    step = CudaGraphStep(lambda batch, branch: collecting.append(gc.isenabled()) or {'y': batch['x'] + 1})
    for _ in range(5):
        step({'x': torch.zeros(3, device='cuda')}, None)
    assert collecting == [True, True, True, False] and gc.isenabled()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs two GPUs')
def test_a_step_on_another_gpu_than_the_current_one_is_captured():
    count = torch.zeros(1, device='cuda:1')
    step = CudaGraphStep(lambda batch, branch: {'count': count.add_(batch['x']).clone()})
    seen = [step({'x': torch.full((1,), 2.0, device='cuda:1')}, None)['count'].item() for _ in range(6)]
    assert seen == [2.0, 4.0, 6.0, 8.0, 10.0, 12.0] and torch.cuda.current_device() == 0


def test_the_optimizer_state_must_exist_before_the_capture():
    with pytest.raises(ValueError, match='update_cuda_graph_warmup'):
        CudaGraphStep(lambda batch, branch: {}, warmup=0)


@cuda
def test_a_batch_without_masks_is_not_trained_with_the_old_ones():
    agents = [make_agent(captured) for captured in (False, True)]
    for agent in agents:
        torch.cuda.manual_seed(3)
        train(agent, 2)
        agent.mask_autoreset_rows = False
        train(agent, 2)

    assert_same(learner_state(agents[1]), learner_state(agents[0]))


@cuda
@pytest.mark.parametrize('rows', [1, 10])
def test_a_minibatch_of_another_size_is_trained_as_it_is(rows):
    agents = [make_agent(captured, normalize_input=False) for captured in (False, True)]
    means = []
    for agent in agents:
        torch.cuda.manual_seed(3)
        train(agent, 2)
        agent.prepare_dataset(agent.play_steps())
        few = {k: v[:rows] if torch.is_tensor(v) else v for k, v in agent.dataset[0].items()}
        means.append(agent.train_actor_critic(few)[6])

    assert means[0].shape == (rows, ACT_DIM) and means[0].isfinite().all()
    assert_same(means[1], means[0])
    assert_same(learner_state(agents[1]), learner_state(agents[0]))


@cuda
@pytest.mark.parametrize('saved_by, loaded_by', [(True, False), (False, True), (True, True)])
def test_a_checkpoint_continues_with_and_without_the_captured_step(saved_by, loaded_by):
    agent = make_agent(saved_by, **ADAPTIVE)
    train(agent, 2)
    checkpoint = copy.deepcopy(agent.get_full_state_weights())
    for group in checkpoint['optimizer']['param_groups']:
        assert type(group['lr']) is float and not group['capturable'], 'a CPU run cannot load these'

    continued = []
    for captured in (loaded_by, False):
        agent = make_agent(captured, **ADAPTIVE)
        train(agent, 2)   # so that a graph exists when the checkpoint arrives
        agent.set_full_state_weights(copy.deepcopy(checkpoint))
        agent.obs = agent.env_reset()
        torch.cuda.manual_seed(3)
        train(agent, 2)
        continued.append(learner_state(agent))

    assert_same(continued[0], continued[1])


@cuda
def test_a_checkpoint_of_an_adam_that_was_not_fused_continues():
    # rl_games up to 1.6.1: the step counters are on the CPU
    agent = make_agent(False)
    agent.optimizer = torch.optim.Adam(agent.model.parameters(), 3e-3)
    train(agent, 2)
    checkpoint = copy.deepcopy(agent.get_full_state_weights())
    assert not checkpoint['optimizer']['param_groups'][0]['fused']

    continued = []
    for captured in (False, True):
        agent = make_agent(captured)
        agent.set_full_state_weights(copy.deepcopy(checkpoint))
        agent.obs = agent.env_reset()
        torch.cuda.manual_seed(3)
        train(agent, 2)
        continued.append(learner_state(agent))
    assert_same(continued[1], continued[0])


@pytest.mark.parametrize('config, reason', [
    ({}, 'a CUDA device'),
    ({'rnn': True}, 'recurrent'),
    ({'lr_schedule': 'linear', 'schedule_entropy': True}, 'schedule_entropy'),
    ({'torch_compile': 'reduce-overhead'}, 'reduce-overhead'),
    ({'torch_compile': {'mode': 'max-autotune'}}, 'max-autotune'),
])
def test_what_a_captured_step_cannot_run_is_refused_by_name(config, reason):
    with pytest.raises(ValueError, match=f'update_cuda_graph.*{reason}'):
        make_ppo_agent(update_cuda_graph=True, **config)


@pytest.mark.parametrize('change, reason', [
    (dict(multi_gpu=True), 'multi_gpu'),
    (dict(obs_shape={'camera': (3, 8, 8)}), 'dict observations'),
    (dict(__class__=type('Own', (A2CAgent,), {'calc_gradients': lambda self, batch: None})), 'Own'),
])
def test_other_kinds_of_agents_are_refused_by_name(change, reason):
    agent, _ = make_ppo_agent()
    for name, value in change.items():
        setattr(agent, name, value)
    with pytest.raises(ValueError, match=f'update_cuda_graph.*{reason}'):
        agent._init_cuda_graph()


@cuda
def test_fp16_is_refused():
    with pytest.raises(ValueError, match='update_cuda_graph.*fp16'):
        make_agent(True, mixed_precision='fp16')


def test_discrete_ppo_refuses_the_captured_step():
    with pytest.raises(ValueError, match='update_cuda_graph.*continuous'):
        make_cartpole_agent(update_cuda_graph=True)


# the same split of calc_gradients serves the ordinary step

def test_the_observations_are_preprocessed_once_a_step():
    # a subclass may add noise there: the KL of a step compares two policies on the same observations
    agent, _ = make_ppo_agent(kl_schedule_source='optimizer_step', lr_schedule='adaptive', mini_epochs=3)
    calls = []
    calc_gradients, preprocess = agent.calc_gradients, agent._preproc_obs
    agent._preproc_obs = lambda obs: calls.append('preprocess') or preprocess(obs)
    agent.calc_gradients = lambda batch: calls.append('step') or calc_gradients(batch)
    agent.init_tensors()
    agent.obs = agent.env_reset()
    agent.train_epoch()
    updates = calls[calls.index('step'):]
    assert updates == ['step', 'preprocess'] * 3


@pytest.mark.parametrize('b_loss', [None, 0.0])
def test_a_subclass_without_a_bounds_loss_trains(b_loss):
    agent, _ = make_ppo_agent(bounds_loss_coef=None)
    calc_losses = agent.calc_losses

    def without(*args, **kwargs):
        loss, a_loss, c_loss, entropy, _, sum_mask = calc_losses(*args, **kwargs)
        return loss, a_loss, c_loss, entropy, b_loss, sum_mask

    agent.calc_losses = without
    agent.init_tensors()
    agent.obs = agent.env_reset()
    agent.train_epoch()


def test_a_checkpoint_keeps_the_optimizer_settings_of_an_ordinary_run():
    agent, _ = make_ppo_agent()
    agent.optimizer.param_groups[0]['capturable'] = True   # a subclass that captures its own step
    assert agent.get_full_state_weights()['optimizer']['param_groups'][0]['capturable'] is True
