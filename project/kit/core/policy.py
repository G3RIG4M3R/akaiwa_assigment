"""Shared rover actor and team critic."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .obs import GLOBAL_FEATURES, ROVER_FEATURES, SPATIAL_FEATURES
from .planner import Macro

ARCHITECTURE = "circular-12-16-16-shared-64-v1"


@dataclass(frozen=True)
class PolicyBatch:
    spatial: torch.Tensor
    global_features: torch.Tensor
    rover_features: torch.Tensor
    candidate_features: torch.Tensor
    positions: torch.Tensor
    alive: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True)
class Selection:
    macros: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor
    value: torch.Tensor


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(len(SPATIAL_FEATURES), 12, 3, padding=1, padding_mode="circular"),
            nn.ReLU(),
            nn.Conv2d(12, 16, 3, padding=1, padding_mode="circular"),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1, padding_mode="circular"),
            nn.ReLU(),
        )
        self.context = nn.Sequential(nn.Linear(len(GLOBAL_FEATURES) + 32, 64), nn.ReLU())
        self.rovers = nn.Sequential(
            nn.Linear(16 + 64 + len(ROVER_FEATURES) + 2 * len(Macro), 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
        )
        self.actor = nn.Linear(32, len(Macro))
        self.critic = nn.Sequential(nn.Linear(64 + 64, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)

    def forward(self, batch: PolicyBatch) -> tuple[torch.Tensor, torch.Tensor]:
        spatial = self.spatial(batch.spatial)
        map_context = torch.cat((spatial.mean(dim=(-2, -1)), spatial.amax(dim=(-2, -1)),
                                 batch.global_features), dim=-1)
        context = self.context(map_context)
        alive = batch.alive.unsqueeze(-1)
        positions = batch.positions.masked_fill(~alive, 0)
        x, y = positions.unbind(dim=-1)
        b = torch.arange(len(spatial), device=spatial.device)[:, None]
        local = spatial.permute(0, 2, 3, 1)[b, x, y].masked_fill(~alive, 0)
        rover_input = torch.cat((local, context[:, None].expand(-1, x.shape[1], -1),
                                 batch.rover_features, batch.candidate_features.flatten(-2)), dim=-1)
        embedding = self.rovers(rover_input)
        pooled_mean = embedding.masked_fill(~alive, 0).sum(dim=1) / alive.sum(dim=1).clamp_min(1)
        pooled_max = embedding.masked_fill(~alive, -torch.inf).amax(dim=1)
        pooled_max = pooled_max.masked_fill(~alive.any(dim=1), 0)
        value = self.critic(torch.cat((context, pooled_mean, pooled_max), dim=-1)).squeeze(-1)
        return self.actor(embedding), value

    def select(self, batch: PolicyBatch, *, greedy: bool = False,
               macros: torch.Tensor | None = None) -> Selection:
        logits, value = self(batch)
        return select_macros(logits, value, batch.mask, batch.alive, greedy=greedy, macros=macros)


def select_macros(logits: torch.Tensor, value: torch.Tensor, mask: torch.Tensor,
                  alive: torch.Tensor, *, greedy: bool = False,
                  macros: torch.Tensor | None = None) -> Selection:
    """Apply the exact same categorical constraints during rollout and PPO."""
    allowed = mask & alive.unsqueeze(-1)
    allowed[..., Macro.IDLE] |= ~alive
    masked_logits = logits.masked_fill(~allowed, -torch.inf)
    log_probs = masked_logits.log_softmax(dim=-1)
    if macros is None:
        if greedy:
            macros = masked_logits.argmax(dim=-1)
        else:
            actions = torch.multinomial(log_probs.exp().flatten(0, 1), 1)
            macros = actions.reshape(alive.shape)
    macros = macros.masked_fill(~alive, Macro.IDLE)
    joint = log_probs.gather(-1, macros.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
    safe_logs = log_probs.masked_fill(~allowed, 0)
    entropy = -(log_probs.exp() * safe_logs).sum(dim=(-2, -1))
    return Selection(macros, joint, entropy, value)
