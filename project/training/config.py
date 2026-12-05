"""Resolved training configuration and checks."""

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 20261205
    use_memory: bool = True
    num_envs: int = 8
    horizon: int = 128
    total_steps: int = 2_000_000
    checkpoint_every: int = 100_000
    gamma: float = 0.995
    gae_lambda: float = 0.95
    learning_rate: float = 0.0003
    clip: float = 0.2
    epochs: int = 4
    minibatch_size: int = 64
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    grad_norm: float = 0.5
    target_kl: float = 0.03
    spawn_target: int = 6
    metal_buffer: int = 10
    device: str = "auto"
    cpu_threads: int = 2

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.horizon

    @property
    def resolved_steps(self) -> int:
        return ((self.total_steps + self.batch_size - 1) // self.batch_size) * self.batch_size

    def validate(self) -> None:
        positive = (self.num_envs, self.horizon, self.total_steps, self.checkpoint_every,
                    self.epochs, self.minibatch_size, self.cpu_threads)
        if any(type(n) is not int or n < 1 for n in positive):
            raise ValueError("Counts, budgets, and CPU threads must be positive integers")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if type(self.use_memory) is not bool or min(self.spawn_target, self.metal_buffer) < 0:
            raise ValueError("Invalid memory or spawn configuration")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        if (not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1
                or min(self.learning_rate, self.clip, self.grad_norm) <= 0
                or min(self.value_coef, self.entropy_coef, self.target_kl) < 0):
            raise ValueError("Invalid PPO hyperparameters")
        if self.batch_size % self.minibatch_size:
            raise ValueError("minibatch_size must divide num_envs * horizon")


def load_config(path: Path) -> TrainConfig:
    config = TrainConfig(**json.loads(path.read_text(encoding="utf-8")))
    config.validate()
    return config
