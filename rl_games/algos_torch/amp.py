"""The discriminator side of AMP (adversarial motion priors), ported from MimicKit.

Reference: github.com/xbpeng/MimicKit, `mimickit/learning/amp_agent.py` and `amp_model.py`. These pieces know
nothing about agents or environments; `amp_continuous.AMPAgent` puts them into the PPO loop.
"""

import torch
from torch import nn
import torch.nn.functional as F


class Discriminator(nn.Module):
    """MLP from a normalised discriminator observation to one logit: positive means "reference motion"."""

    def __init__(self, obs_dim, units=(1024, 512)):
        super().__init__()
        layers = []
        in_size = obs_dim
        for out_size in units:
            layers += [nn.Linear(in_size, out_size), nn.ReLU()]
            in_size = out_size
        self.layers = nn.Sequential(*layers)
        self.logits = nn.Linear(in_size, 1)
        for module in self.layers:
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)
        nn.init.uniform_(self.logits.weight, -1.0, 1.0)
        nn.init.zeros_(self.logits.bias)

    def forward(self, norm_disc_obs):
        return self.logits(self.layers(norm_disc_obs))

    def logit_weights(self):
        return torch.flatten(self.logits.weight)


def disc_reward(logits, scale):
    """Style reward `-log(1 - D)`, with `1 - D` clipped at 1e-4, times `scale`."""
    prob = torch.sigmoid(logits)
    return -torch.log(torch.clamp_min(1.0 - prob, 1e-4)) * scale


def disc_loss(disc, norm_agent_obs, norm_demo_obs, grad_penalty, logit_reg):
    """MimicKit's discriminator loss on already normalised observations.

    Binary cross entropy (agent rows are 0, demo rows are 1), a gradient penalty on the logit's gradient with
    respect to the inputs of both sides, and an L2 penalty on the weights of the logit layer.
    Returns the loss and a dict of detached diagnostics.
    """
    norm_agent_obs = norm_agent_obs.detach().requires_grad_(True)
    norm_demo_obs = norm_demo_obs.detach().requires_grad_(True)
    agent_logit = disc(norm_agent_obs).squeeze(-1)
    demo_logit = disc(norm_demo_obs).squeeze(-1)

    loss_agent = F.binary_cross_entropy_with_logits(agent_logit, torch.zeros_like(agent_logit))
    loss_demo = F.binary_cross_entropy_with_logits(demo_logit, torch.ones_like(demo_logit))
    loss = 0.5 * (loss_agent + loss_demo)

    demo_grad = torch.autograd.grad(demo_logit, norm_demo_obs, grad_outputs=torch.ones_like(demo_logit),
                                    create_graph=True, retain_graph=True)[0]
    agent_grad = torch.autograd.grad(agent_logit, norm_agent_obs, grad_outputs=torch.ones_like(agent_logit),
                                     create_graph=True, retain_graph=True)[0]
    penalty = 0.5 * (demo_grad.square().sum(dim=-1).mean() + agent_grad.square().sum(dim=-1).mean())
    loss = loss + grad_penalty * penalty

    logit_loss = disc.logit_weights().square().sum()
    loss = loss + logit_reg * logit_loss

    info = {
        'disc_grad_penalty': penalty.detach(),
        'disc_agent_acc': (agent_logit < 0).float().mean().detach(),
        'disc_demo_acc': (demo_logit > 0).float().mean().detach(),
        'disc_agent_logit': agent_logit.mean().detach(),
        'disc_demo_logit': demo_logit.mean().detach(),
        'disc_logit_loss': logit_loss.detach(),
    }
    return loss, info


class DiscReplayBuffer:
    """Ring buffer of past agent discriminator observations, mixed into every discriminator batch."""

    def __init__(self, capacity, obs_dim, device):
        self.capacity = int(capacity)
        self.data = torch.zeros((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.head = 0
        self.count = 0

    def __len__(self):
        return self.count

    def is_full(self):
        return self.count >= self.capacity

    def push(self, disc_obs):
        n = disc_obs.shape[0]
        if n > self.capacity:
            # more than the buffer holds: keep a random subset
            keep = torch.randperm(n, device=disc_obs.device)[:self.capacity]
            disc_obs = disc_obs[keep]
            n = self.capacity
        first = min(n, self.capacity - self.head)
        self.data[self.head:self.head + first] = disc_obs[:first]
        if n > first:
            self.data[:n - first] = disc_obs[first:]
        self.head = (self.head + n) % self.capacity
        self.count = min(self.count + n, self.capacity)

    def sample(self, n):
        idx = torch.randint(0, self.count, (n,), device=self.data.device)
        return self.data[idx]
