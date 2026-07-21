"""Procedural map generation with exact 4-fold rotational symmetry.

The map is built from smoothed noise averaged over its four 90-degree
rotations, so every threshold-derived feature is symmetric by construction.
Spawn blocks (2x2 habitat anchors) are the orbit of one quadrant point under
rotation; the area around each spawn is cleared and seeded with guaranteed
ice/ore deposits at rotated offsets, keeping all four starts identical.
"""

from __future__ import annotations

import numpy as np

from .params import PLAIN, ICE, ORE, CRATER, DUST

SPAWN_BASE = 7          # quadrant-0 habitat anchor (block covers 7..8 x 7..8)
CLEAR_RADIUS = 3        # Chebyshev radius around the spawn block cleared to plain
# offsets (relative to spawn anchor) of guaranteed starter deposits
GUARANTEED_ICE = [(-3, 0), (0, -3)]
GUARANTEED_ORE = [(4, 1), (1, 4)]


def rot90_point(x: int, y: int, n: int) -> tuple[int, int]:
    """One 90-degree rotation of a grid point, matching np.rot90 on [x,y] grids."""
    return y, n - 1 - x


def rotk(x: int, y: int, n: int, k: int) -> tuple[int, int]:
    for _ in range(k % 4):
        x, y = rot90_point(x, y, n)
    return x, y


def _blur(a: np.ndarray, passes: int = 2) -> np.ndarray:
    for _ in range(passes):
        a = sum(np.roll(np.roll(a, dx, 0), dy, 1)
                for dx in (-1, 0, 1) for dy in (-1, 0, 1)) / 9.0
    return a


def _sym_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    # elementwise max over the four rotations: exactly rotation-invariant
    # (averaging is not - float addition order differs per cell)
    a = _blur(rng.random((n, n)))
    return np.maximum(np.maximum(a, np.rot90(a, 1)),
                      np.maximum(np.rot90(a, 2), np.rot90(a, 3)))


def _top_fraction(a: np.ndarray, frac: float) -> np.ndarray:
    return a >= np.quantile(a, 1.0 - frac)


def spawn_anchors(n: int, num_teams: int) -> list[tuple[int, int]]:
    """Habitat anchors for each team: orbit of the quadrant-0 spawn block."""
    anchors = []
    block = [(SPAWN_BASE + dx, SPAWN_BASE + dy) for dx in (0, 1) for dy in (0, 1)]
    for k in range(4):
        tiles = [rotk(x, y, n, k) for x, y in block]
        anchors.append((min(t[0] for t in tiles), min(t[1] for t in tiles)))
    return anchors[:num_teams]


def generate_map(rng: np.random.Generator, n: int, num_teams: int
                 ) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Returns (terrain int8 [x,y] grid, habitat anchors per team)."""
    terrain = np.full((n, n), PLAIN, dtype=np.int8)

    dust = _top_fraction(_sym_noise(rng, n), 0.12)
    crater = _top_fraction(_sym_noise(rng, n), 0.06)
    ice = _top_fraction(_sym_noise(rng, n), 0.04)
    ore = _top_fraction(_sym_noise(rng, n), 0.03)

    terrain[dust] = DUST
    terrain[ice] = ICE          # deposits override dust
    terrain[ore] = ORE
    terrain[crater] = CRATER    # craters override everything

    # Clear and seed all four spawn quadrants identically (rotated copies).
    for k in range(4):
        ax, ay = SPAWN_BASE, SPAWN_BASE
        for dx in range(-CLEAR_RADIUS, CLEAR_RADIUS + 2):
            for dy in range(-CLEAR_RADIUS, CLEAR_RADIUS + 2):
                x, y = rotk(ax + dx, ay + dy, n, k)
                terrain[x, y] = PLAIN
        for ox, oy in GUARANTEED_ICE:
            x, y = rotk(ax + ox, ay + oy, n, k)
            terrain[x, y] = ICE
        for ox, oy in GUARANTEED_ORE:
            x, y = rotk(ax + ox, ay + oy, n, k)
            terrain[x, y] = ORE

    return terrain, spawn_anchors(n, num_teams)
