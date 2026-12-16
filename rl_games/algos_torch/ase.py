"""The pieces ASE (adversarial skill embeddings) adds to AMP, ported from MimicKit.

Reference: github.com/xbpeng/MimicKit, `mimickit/learning/ase_agent.py` and `ase_model.py`. A latent is a unit
vector; the policy is shown one and rewarded when an encoder can tell from its motion which one it was. These
pieces know nothing about agents or environments; `ase_continuous.ASEAgent` puts them into the AMP loop.
"""

import torch
from torch import nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """MLP from a normalised discriminator observation (a window of motion) to a unit vector: its guess of the latent."""

    def __init__(self, obs_dim, units=(1024, 1024), latent_dim=64):
        super().__init__()
        layers = []
        in_size = obs_dim
        for out_size in units:
            layers += [nn.Linear(in_size, out_size), nn.ReLU()]
            in_size = out_size
        self.layers = nn.Sequential(*layers)
        self.out = nn.Linear(in_size, latent_dim)
        for module in self.layers:
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)
        nn.init.uniform_(self.out.weight, -0.1, 0.1)
        nn.init.zeros_(self.out.bias)

    def forward(self, norm_disc_obs):
        return F.normalize(self.out(self.layers(norm_disc_obs)), dim=-1)


def sample_latents(n, dim, device):
    """(n, dim) unit vectors, uniform over the sphere."""
    return F.normalize(torch.randn(n, dim, device=device), dim=-1)


def skill_reward(latents, predicted):
    """How well the encoder's guess points at the latent: their dot product, never below 0. Shape (n,)."""
    return (latents * predicted).sum(dim=-1).clamp_min(0.0)


def enc_loss(latents, predicted):
    """The encoder's loss: minus the mean dot product (the log-likelihood of a von Mises-Fisher guess)."""
    return -(latents * predicted).sum(dim=-1).mean()


def diversity_loss(mu, new_mu, latents, new_latents, target=1.0):
    """MimicKit's diversity loss: for the same observation, the mean squared difference of the actions under two
    latents, over the latents' distance (0 the same, 1 opposite), should be `target`."""
    action_diff = (new_mu - mu).square().mean(dim=-1)
    latent_diff = 0.5 - 0.5 * (new_latents * latents).sum(dim=-1)
    return (target - action_diff / (latent_diff + 1e-5)).square().mean()
