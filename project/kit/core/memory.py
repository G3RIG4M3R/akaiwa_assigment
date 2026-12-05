"""Match-local memory of visible static terrain."""

from __future__ import annotations

import numpy as np


class TerrainMemory:
    def __init__(self, size: int):
        self.last_terrain = np.empty((size, size), dtype=np.int8)
        self.ever_seen = np.empty((size, size), dtype=bool)
        self.last_seen_step = np.empty((size, size), dtype=np.int32)
        self.reset()

    def reset(self) -> None:
        self.last_terrain.fill(-1)
        self.ever_seen.fill(False)
        self.last_seen_step.fill(-1)
        self.step = -1

    def update(self, terrain: np.ndarray, step: int) -> None:
        if step < self.step:
            if step != 0:
                raise ValueError(f"Observation clock moved backward from {self.step} to {step}")
            self.reset()
        if step == self.step:
            return

        # The adapter strips fogged cells and validates visible terrain codes.
        visible = terrain >= 0
        self.last_terrain[visible] = terrain[visible]
        self.ever_seen |= visible
        self.last_seen_step[visible] = step
        self.step = step
