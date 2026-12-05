"""Shared preparation, neural selection and action resolution for each match."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Sequence

import numpy as np
import torch

from .actions import ResolvedActions, resolve_actions
from .obs import EncodedObservation, ObservationEncoder
from .planner import MacroPlanner, TurnPlan
from .policy import PolicyBatch


@dataclass(frozen=True)
class PreparedTurn:
    frame: EncodedObservation
    plan: TurnPlan

    def arrays(self) -> PolicyBatch:
        return PolicyBatch(
            self.frame.spatial, self.frame.global_features, self.frame.rover_features,
            self.plan.features, self.frame.positions, self.frame.alive, self.plan.mask,
        )

    def batch(self) -> PolicyBatch:
        arrays = self.arrays()
        return PolicyBatch(*(torch.from_numpy(getattr(arrays, field.name)).unsqueeze(0)
                             for field in fields(PolicyBatch)))


def batch_turns(turns: Sequence[PreparedTurn], device: torch.device) -> PolicyBatch:
    arrays = [turn.arrays() for turn in turns]
    return PolicyBatch(*(torch.as_tensor(np.stack([getattr(a, field.name) for a in arrays]),
                                         device=device) for field in fields(PolicyBatch)))


class MatchRuntime:
    def __init__(self, agent: str, revealed_params: dict, *, use_memory: bool = True,
                 spawn_target: int = 6, metal_buffer: int = 10):
        self.encoder = ObservationEncoder(agent, revealed_params, use_memory=use_memory)
        self.planner = MacroPlanner(revealed_params)
        self.spawn_target = spawn_target
        self.metal_buffer = metal_buffer

    def prepare(self, obs: dict) -> PreparedTurn:
        frame = self.encoder.encode(obs)
        return PreparedTurn(frame, self.planner.plan(frame))

    def resolve(self, turn: PreparedTurn, macros: np.ndarray) -> ResolvedActions:
        return resolve_actions(turn.plan, macros, spawn_target=self.spawn_target,
                               metal_buffer=self.metal_buffer)
