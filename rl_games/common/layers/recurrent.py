import torch
from torch import nn
from torch.nn import functional as F


def repackage_hidden(h):
    """Wraps hidden states in new Tensors, to detach them from their history."""

    if isinstance(h, torch.Tensor):
        return h.detach()
    else:
        return tuple(repackage_hidden(v) for v in h)

def multiply_hidden(h, mask):
    if isinstance(h, torch.Tensor):
        return h * mask
    else:
        return tuple(multiply_hidden(v, mask) for v in h)


class RnnWithDones(nn.Module):
    """An RNN over (step, sequence, feature) inputs whose state is zeroed where an episode starts."""

    def __init__(self, rnn_layer):
        nn.Module.__init__(self)
        self.rnn = rnn_layer

    def forward(self, input, states, done_masks=None, bptt_len=0, final_states=True):
        """done_masks (steps, sequences, 1): 1 where a new episode starts at that step; bptt_len is not used.

        final_states=False (training): None is returned for the states after the last step. Episodes that start
        inside the sequences then usually cost one RNN call in all, not one per step with a start.
        """
        if done_masks is None:
            out, states = self.rnn(input, states)
            return out, states if final_states else None

        num_steps, num_seqs = input.shape[:2]
        dones = done_masks.reshape(num_steps, num_seqs) != 0
        starts = dones[1:].sum(dim=1).tolist()   # how many episodes start at step 1, 2, ...
        splits = [step for step, count in enumerate(starts, start=1) if count]
        if not final_states and splits and self._one_call_is_faster(input, sum(starts), len(splits)):
            return self._forward_in_one_call(input, states, dones), None

        out_batch = []
        for start, end in zip([0] + splits, splits + [num_steps]):
            states = multiply_hidden(states, (~dones[start]).float().view(1, num_seqs, 1))
            out, states = self.rnn(input[start:end], states)
            out_batch.append(out)
        return torch.cat(out_batch, dim=0), states if final_states else None

    def _one_call_is_faster(self, input, episodes, calls):
        """By measurement: while a saved call costs at most a quarter of a step of every sequence in extra rows, which
        run all the steps. A call on a GPU has a fixed cost too, as much as a step of 1,024 more sequences. On the CPU a
        GRU has nothing to save, its calls cost only their steps."""
        num_steps, num_seqs = input.shape[:2]
        if input.device.type == 'cpu' and isinstance(self.rnn, nn.GRU):
            return False
        fixed = 1024 if input.device.type == 'cuda' else 0
        return 4 * episodes * num_steps <= (num_seqs + fixed) * calls

    def _forward_in_one_call(self, input, states, dones):
        """Every episode that starts inside a sequence is a row of its own, moved to step 0 with a zero state."""
        num_steps, num_seqs = dones.shape
        start, seq = dones[1:].nonzero(as_tuple=True)   # ordered by step
        start = start + 1
        # rounded up with unused rows: PyTorch keeps GPU memory for every new batch size
        unused = -start.numel() % max(1, num_seqs // 16)
        step = torch.arange(num_steps, device=input.device).unsqueeze(1)
        episodes = input[(step + F.pad(start, (0, unused))).clamp(max=num_steps - 1), F.pad(seq, (0, unused))]

        def add_rows(state):
            return torch.cat([state, state.new_zeros(state.size(0), episodes.size(1), state.size(2))], dim=1)

        states = multiply_hidden(states, (~dones[0]).float().view(1, num_seqs, 1))
        states = tuple(add_rows(s) for s in states) if isinstance(states, tuple) else add_rows(states)
        out, _ = self.rnn(torch.cat([input, episodes], dim=1), states)

        # the row that holds each step of each sequence: that of its latest start, which has the largest number
        row = torch.arange(num_seqs, device=input.device).repeat(num_steps, 1)
        row[start, seq] = torch.arange(num_seqs, num_seqs + start.numel(), device=input.device)
        row = row.cummax(dim=0).values
        row_start = torch.cat([start.new_zeros(num_seqs), start])
        return out[step - row_start[row], row]


class LSTMWithDones(RnnWithDones):
    def __init__(self, *args, **kwargs):
        lstm = torch.nn.LSTM(*args, **kwargs)
        RnnWithDones.__init__(self, lstm)


class GRUWithDones(RnnWithDones):
    def __init__(self, *args, **kwargs):
        gru = torch.nn.GRU(*args,**kwargs)
        RnnWithDones.__init__(self, gru)