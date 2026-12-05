"""Submission entry point. The starter protocol constructs one Agent per match."""

from pathlib import Path

import torch

if __package__:
    from .core.checkpoint import load_inference
    from .core.runtime import MatchRuntime
else:
    from core.checkpoint import load_inference
    from core.runtime import MatchRuntime

KIT_DIR = Path(__file__).resolve().parent
_THREADS_SET = False


class Agent:
    def __init__(self, agent: str, revealed_params: dict):
        global _THREADS_SET
        if not _THREADS_SET:
            torch.set_num_threads(1)
            if torch.get_num_interop_threads() != 1:
                try:
                    torch.set_num_interop_threads(1)
                except RuntimeError:
                    # An in-process caller may already have initialized inter-op work.
                    pass
            _THREADS_SET = True
        self.policy, metadata = load_inference(KIT_DIR)
        self.runtime = MatchRuntime(
            agent, revealed_params, use_memory=metadata.use_memory,
            spawn_target=metadata.spawn_target, metal_buffer=metadata.metal_buffer,
        )

    @torch.inference_mode()
    def act(self, obs: dict, remaining_overage: float) -> dict:
        turn = self.runtime.prepare(obs)
        macros = self.policy.select(turn.batch(), greedy=True).macros[0].numpy()
        return self.runtime.resolve(turn, macros).as_dict()
