"""Regression tests for dones handling on the recurrent training paths:
RnnWithDones with a single sequence, and the multi-agent central value dataset."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from rl_games.algos_torch import network_builder
from rl_games.algos_torch.central_value import CentralValueTrain
from rl_games.common.layers.recurrent import LSTMWithDones, RnnWithDones


def _stepwise_reference(rnn, inputs, states, dones):
    # the rollout's behaviour: zero the state of a done env, then step
    outs = []
    for t in range(inputs.size(0)):
        not_done = (1.0 - dones[t]).unsqueeze(0)
        if isinstance(states, tuple):
            states = tuple(s * not_done for s in states)
        else:
            states = states * not_done
        out, states = rnn(inputs[t:t + 1], states)
        outs.append(out)
    return torch.cat(outs, dim=0), states


@pytest.mark.parametrize('rnn_cls', [nn.GRU, nn.LSTM])
@pytest.mark.parametrize('num_seqs', [1, 2, 5])
@pytest.mark.parametrize('seq_length', [1, 2, 8])
def test_rnn_with_dones_matches_stepwise_reference(rnn_cls, num_seqs, seq_length):
    torch.manual_seed(0)
    in_size, hidden = 3, 4
    rnn = rnn_cls(in_size, hidden)
    inputs = torch.randn(seq_length, num_seqs, in_size)
    # a done in the middle of the sequence and one at the very first step
    dones = torch.zeros(seq_length, num_seqs, 1)
    dones[seq_length // 2, 0, 0] = 1.0
    dones[0, num_seqs - 1, 0] = 1.0
    h0 = torch.randn(1, num_seqs, hidden)
    states = (h0, torch.randn(1, num_seqs, hidden)) if rnn_cls is nn.LSTM else h0

    out, out_states = RnnWithDones(rnn)(inputs, states, dones)
    ref_out, ref_states = _stepwise_reference(rnn, inputs, states, dones)

    assert torch.allclose(out, ref_out, atol=1e-6)
    if rnn_cls is nn.LSTM:
        for s, r in zip(out_states, ref_states):
            assert torch.allclose(s, r, atol=1e-6)
    else:
        assert torch.allclose(out_states, ref_states, atol=1e-6)


def _calls(rnn):
    """The batch sizes the wrapped RNN is called with."""
    sizes = []
    rnn.register_forward_pre_hook(lambda module, args: sizes.append(args[0].size(1)))
    return sizes


@pytest.mark.parametrize('rnn_cls', [nn.GRU, nn.LSTM])
@pytest.mark.parametrize('layers', [1, 2])
@pytest.mark.parametrize('done_prob', [0.0, 0.01, 0.05, 0.4])
def test_the_training_pass_equals_the_stepwise_one(rnn_cls, layers, done_prob):
    torch.manual_seed(int(done_prob * 100))
    rnn = rnn_cls(5, 7, layers).double()
    inputs = torch.randn(16, 40, 5, dtype=torch.double, requires_grad=True)
    h0 = torch.randn(layers, 40, 7, dtype=torch.double)
    states = (h0, h0 * 0.5) if rnn_cls is nn.LSTM else h0
    dones = (torch.rand(16, 40, 1) < done_prob).double()
    results = []
    for out in (_stepwise_reference(rnn, inputs, states, dones)[0],
                RnnWithDones(rnn)(inputs, states, dones, final_states=False)[0],
                # whatever the choice between one call and several: up to eight starts in a sequence at 0.4
                RnnWithDones(rnn)._forward_in_one_call(inputs, states, dones[..., 0] != 0)):
        results.append([out, *torch.autograd.grad(out.square().sum(), [inputs, *rnn.parameters()])])

    for reference, *new in zip(*results):
        for tensor in new:
            torch.testing.assert_close(tensor, reference, rtol=1e-10, atol=1e-10)


def test_scattered_dones_take_one_rnn_call_in_training():
    rnn = nn.LSTM(3, 4)
    states = (torch.zeros(1, 128, 4), torch.zeros(1, 128, 4))
    sizes = _calls(rnn)
    dones = torch.zeros(16, 128, 1)
    for step, env in ((3, 0), (7, 5), (7, 9), (12, 5)):   # three steps with a done, four new episodes
        dones[step, env] = 1.0

    _, final = RnnWithDones(rnn)(torch.randn(16, 128, 3), states, dones, final_states=False)
    assert sizes == [128 + 8], 'a row for each sequence and for each new episode, rounded up to a sixteenth'
    assert final is None

    sizes.clear()
    _, final = RnnWithDones(rnn)(torch.randn(16, 128, 3), states, dones)
    assert sizes == [128] * 4 and final[0].shape == (1, 128, 4), 'the final states need the call per stretch'


def test_the_number_of_rows_takes_few_values():
    # each new batch size makes PyTorch hold more GPU memory
    rnn = nn.LSTM(3, 4)
    sizes = _calls(rnn)
    states = (torch.zeros(1, 256, 4), torch.zeros(1, 256, 4))
    for seed in range(40):
        torch.manual_seed(seed)
        dones = (torch.rand(16, 256, 1) < 0.03 * seed / 40).float()
        RnnWithDones(rnn)(torch.randn(16, 256, 3), states, dones, final_states=False)

    assert set(sizes) == {256, 256 + 16, 256 + 32, 256 + 48, 256 + 64}


@pytest.mark.parametrize('dones', [None, torch.zeros(16, 8, 1), torch.ones(16, 8, 1)])
def test_no_final_states_whatever_the_dones(dones):
    _, final = RnnWithDones(nn.GRU(3, 4))(torch.randn(16, 8, 3), torch.zeros(1, 8, 4), dones, final_states=False)
    assert final is None


def _network(separate=False):
    network = network_builder.A2CBuilder()
    network.load({'separate': separate, 'space': {'continuous': {
                      'mu_activation': 'None', 'sigma_activation': 'None', 'mu_init': {'name': 'default'},
                      'sigma_init': {'name': 'const_initializer', 'val': 0}, 'fixed_sigma': True}},
                  'mlp': {'units': [8], 'activation': 'elu', 'initializer': {'name': 'default'}},
                  'rnn': {'name': 'lstm', 'units': 4, 'layers': 1}})
    return network.build('actor_critic', actions_num=2, input_shape=(3,), num_seqs=1, value_size=1)


@pytest.mark.parametrize('separate', [False, True])
def test_a_network_trains_with_one_rnn_call_and_rolls_out_with_its_states(separate):
    net = _network(separate)
    rnns = [net.a_rnn, net.c_rnn] if separate else [net.rnn]
    sizes = [_calls(rnn.rnn) for rnn in rnns]
    states = tuple(torch.zeros(1, 64, 4) for _ in range(2 * len(rnns)))
    dones = torch.zeros(64, 16)
    dones[0, 3] = dones[5, 7] = 1.0

    mu, _, value, final = net({'obs': torch.randn(64 * 16, 3), 'rnn_states': states, 'seq_length': 16,
                               'dones': dones.flatten(), 'return_rnn_states': False})
    assert not any(torch.is_tensor(s) for s in final or ())
    assert mu.shape == (64 * 16, 2) and value.shape == (64 * 16, 1)
    assert all(s == [68] for s in sizes)

    _, _, _, out_states = net({'obs': torch.randn(64, 3), 'rnn_states': states})
    assert [s.shape for s in out_states] == [s.shape for s in states]


def test_a_network_trains_with_an_rnn_that_has_its_own_forward():
    class OwnForward(LSTMWithDones):
        def forward(self, input, states, done_masks=None, bptt_len=0):
            return self.rnn(input, states)

    net = _network()
    net.rnn = OwnForward(8, 4)
    mu, _, _, states = net({'obs': torch.randn(8 * 4, 3), 'rnn_states': tuple(torch.zeros(1, 8, 4) for _ in range(2)),
                            'seq_length': 4, 'dones': torch.zeros(8 * 4), 'return_rnn_states': False})
    assert mu.shape == (8 * 4, 2) and states[0].shape == (1, 8, 4)


@pytest.mark.parametrize('separate', [False, True])
@pytest.mark.parametrize('with_dones', [False, True])
def test_a_sequence_trained_in_two_halves_equals_the_whole(separate, with_dones):
    # what the distillation of a recurrent student does: is_train, and the states handed on to the next forward
    net = _network(separate)
    obs, dones = torch.randn(2, 8, 3), torch.zeros(2, 8)
    dones[0, 2] = dones[1, 5] = 1.0   # an episode starts inside each half

    def forward(steps, states):
        batch = {'obs': obs[:, steps].flatten(0, 1), 'rnn_states': states, 'seq_length': obs[:, steps].size(1),
                 'is_train': True}
        if with_dones:
            batch['dones'] = dones[:, steps].flatten()
        mu, _, value, states = net(batch)
        return torch.cat([mu, value], dim=1).view(2, -1, 3), states

    start = tuple(torch.randn(1, 2, 4) for _ in range(4 if separate else 2))
    whole, _ = forward(slice(0, 8), start)
    first, states = forward(slice(0, 4), start)
    second, _ = forward(slice(4, 8), states)
    torch.testing.assert_close(torch.cat([first, second], dim=1), whole)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_small_batches_take_one_call_on_a_gpu_with_more_dones():
    # there most of the time of a call does not depend on the number of sequences
    rnn = nn.LSTM(3, 4).cuda()
    sizes = _calls(rnn)
    torch.manual_seed(0)
    dones = (torch.rand(16, 512, 1) < 0.03).cuda()
    states = (torch.zeros(1, 512, 4).cuda(),) * 2
    RnnWithDones(rnn)(torch.randn(16, 512, 3).cuda(), states, dones, final_states=False)
    assert len(sizes) == 1


def test_dones_of_every_env_at_one_step_are_not_worth_extra_rows():
    # a time limit all envs reach together: two short calls, where one call would run twice the rows
    rnn = nn.LSTM(3, 4)
    dones = torch.zeros(16, 64, 1)
    dones[5] = 1.0
    sizes = _calls(rnn)

    RnnWithDones(rnn)(torch.randn(16, 64, 3), (torch.zeros(1, 64, 4),) * 2, dones, final_states=False)
    assert sizes == [64, 64]


def test_rnn_with_dones_single_sequence_resets_mid_sequence():
    # Regression: with one sequence the batch dim was squeezed away and the done was
    # ignored, so the output equalled the no-reset one.
    torch.manual_seed(0)
    rnn = nn.GRU(3, 4)
    inputs = torch.randn(8, 1, 3)
    states = torch.randn(1, 1, 4)
    dones = torch.zeros(8, 1, 1)
    dones[4, 0, 0] = 1.0

    out, _ = RnnWithDones(rnn)(inputs, states, dones)
    no_reset_out, _ = rnn(inputs, states)

    assert torch.allclose(out[:4], no_reset_out[:4], atol=1e-6)
    assert not torch.allclose(out[4:], no_reset_out[4:], atol=1e-4)


def _central_value_stub(num_actors, num_agents, horizon, value_size):
    return SimpleNamespace(num_actors=num_actors, num_agents=num_agents, horizon_length=horizon,
                           value_size=value_size, batch_size=num_actors * horizon)


@pytest.mark.parametrize('num_agents', [2, 3])
@pytest.mark.parametrize('value_size', [1, 2])
def test_multiagent_central_value_rows_keep_their_own_env(num_agents, value_size):
    # Rollout tensors are env-major: row = env * num_agents + agent, each with `horizon`
    # steps. The central value has one row per env, and every tensor of that row has to
    # come from the same env.
    num_actors, horizon = 4, 6
    stub = _central_value_stub(num_actors, num_agents, horizon, value_size)
    rows = num_actors * num_agents

    env_of_row = torch.arange(rows) // num_agents
    step = torch.arange(horizon)
    # every element encodes (env, step), shared by the agents of an env
    per_row = (env_of_row[:, None] * 100 + step[None, :]).float()
    dones = per_row.reshape(-1)
    value_preds = per_row.reshape(-1, 1).repeat(1, value_size)
    returns = value_preds.clone()

    res_values, res_returns, _, res_dones = CentralValueTrain.update_multiagent_tensors(
        stub, value_preds, returns, None, dones)

    expected = (torch.arange(num_actors)[:, None] * 100 + step[None, :]).float().reshape(-1)
    assert res_dones.shape == (stub.batch_size,)
    assert torch.equal(res_dones, expected)
    assert torch.equal(res_values[:, 0], expected)
    assert torch.equal(res_returns[:, 0], expected)


def test_multiagent_central_value_dones_only_env_zero_terminates():
    # Regression: env 1 used to receive env 0's dones (row e read env e // num_agents).
    num_actors, num_agents, horizon = 4, 2, 8
    stub = _central_value_stub(num_actors, num_agents, horizon, 1)
    dones = torch.zeros(num_actors, num_agents, horizon)
    dones[0, :, 3] = 1.0
    values = torch.zeros(num_actors * num_agents * horizon, 1)

    res_dones = CentralValueTrain.update_multiagent_tensors(
        stub, values, values.clone(), None, dones.reshape(-1))[3].view(num_actors, horizon)

    assert res_dones[0, 3] == 1.0
    assert res_dones.sum() == 1.0
