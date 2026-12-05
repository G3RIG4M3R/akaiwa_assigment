"""Portable CPU inference weights and strict runtime metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch

from .obs import SCHEMA_VERSION
from .planner import ACTION_SCHEMA_VERSION
from .policy import ARCHITECTURE, Policy

CHECKPOINT_VERSION = 1
WEIGHTS_NAME = "weights.pt"
METADATA_NAME = "model.json"


@dataclass(frozen=True)
class ModelMetadata:
    run_id: str
    steps: int
    use_memory: bool
    artifact_kind: str
    spawn_target: int = 6
    metal_buffer: int = 10
    checkpoint_version: int = CHECKPOINT_VERSION
    observation_version: int = SCHEMA_VERSION
    action_version: int = ACTION_SCHEMA_VERSION
    architecture: str = ARCHITECTURE
    reward_version: int = 1

    def validate(self) -> None:
        expected = {
            "checkpoint_version": CHECKPOINT_VERSION, "observation_version": SCHEMA_VERSION,
            "action_version": ACTION_SCHEMA_VERSION, "architecture": ARCHITECTURE, "reward_version": 1,
        }
        for field, value in expected.items():
            actual = getattr(self, field)
            if type(actual) is not type(value) or actual != value:
                raise ValueError(f"Incompatible {field}: expected {value!r}, got {actual!r}")
        if (type(self.run_id) is not str or not self.run_id.strip()
                or type(self.use_memory) is not bool
                or self.artifact_kind not in ("debug-untrained", "ppo")
                or type(self.steps) is not int or self.steps < 0
                or (self.artifact_kind == "ppo") != (self.steps > 0)
                or type(self.spawn_target) is not int or self.spawn_target < 0
                or type(self.metal_buffer) is not int or self.metal_buffer < 0):
            raise ValueError("Invalid runtime checkpoint metadata")


def save_inference(directory: Path, policy: Policy, meta: ModelMetadata) -> None:
    meta.validate()
    directory.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().cpu() for name, tensor in policy.state_dict().items()}
    torch.save(state, directory / WEIGHTS_NAME)
    (directory / METADATA_NAME).write_text(json.dumps(asdict(meta), indent=2) + "\n", encoding="utf-8")


def load_inference(directory: Path) -> tuple[Policy, ModelMetadata]:
    raw = json.loads((directory / METADATA_NAME).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.keys() != ModelMetadata.__dataclass_fields__.keys():
        raise ValueError("Checkpoint metadata has missing or unexpected fields")
    meta = ModelMetadata(**raw)
    meta.validate()
    state = torch.load(directory / WEIGHTS_NAME, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Checkpoint weights must be a state_dict of tensors")
    if any(value.dtype != torch.float32 or not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Checkpoint weights must contain finite float32 values")
    with torch.random.fork_rng(devices=[]):
        model = Policy()
    model.load_state_dict(state, strict=True)
    return model.eval(), meta
