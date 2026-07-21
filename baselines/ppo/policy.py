"""Policy network shared by train.py, evaluate.py, and the submission kit.

Small CNN over the (12, S, S) map planes + scalar features, with 16
independent categorical heads (one per rover slot) and a value head.
Sized for CPU/T4 training on Colab.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical

from wrappers import MAP_PLANES, N_SCALARS, N_SLOT_ACTIONS


def layer_init(layer, std: float = 2 ** 0.5, bias: float = 0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class Policy(nn.Module):
    def __init__(self, map_size: int = 32, max_units: int = 16):
        super().__init__()
        self.max_units = max_units
        self.body = nn.Sequential(
            layer_init(nn.Conv2d(MAP_PLANES, 16, 4, stride=2, padding=1)),  # S/2
            nn.ReLU(),
            layer_init(nn.Conv2d(16, 32, 4, stride=2, padding=1)),          # S/4
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 32, 3, stride=1, padding=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        flat = 32 * (map_size // 4) ** 2
        self.trunk = nn.Sequential(
            layer_init(nn.Linear(flat + N_SCALARS, 256)),
            nn.ReLU(),
        )
        self.actor = layer_init(
            nn.Linear(256, max_units * N_SLOT_ACTIONS), std=0.01)
        self.critic = layer_init(nn.Linear(256, 1), std=1.0)

    def forward(self, map_obs: torch.Tensor, scalars: torch.Tensor):
        h = self.trunk(torch.cat([self.body(map_obs), scalars], dim=1))
        logits = self.actor(h).view(-1, self.max_units, N_SLOT_ACTIONS)
        return logits, self.critic(h).squeeze(-1)

    def act(self, map_obs, scalars, action=None):
        """Returns (action (B,U), logprob (B,), entropy (B,), value (B,))."""
        logits, value = self.forward(map_obs, scalars)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, logprob, entropy, value
