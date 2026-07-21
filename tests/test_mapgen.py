import numpy as np
import pytest

from akaiwa.mapgen import generate_map, spawn_anchors, rotk
from akaiwa.params import PLAIN, ICE, ORE, CRATER


@pytest.mark.parametrize("seed", [0, 1, 7, 123])
def test_map_is_4fold_symmetric(seed):
    rng = np.random.default_rng(seed)
    terrain, _ = generate_map(rng, 32, 4)
    for k in (1, 2, 3):
        assert np.array_equal(terrain, np.rot90(terrain, k)), f"rot{k * 90} broke"


def test_spawn_anchors_are_rotations_of_each_other():
    anchors = spawn_anchors(32, 4)
    assert len(set(anchors)) == 4
    block0 = {(anchors[0][0] + dx, anchors[0][1] + dy)
              for dx in (0, 1) for dy in (0, 1)}
    for k in (1, 2, 3):
        rotated = {rotk(x, y, 32, k) for x, y in block0}
        blockk = {(anchors[k][0] + dx, anchors[k][1] + dy)
                  for dx in (0, 1) for dy in (0, 1)}
        assert rotated == blockk


def test_spawn_area_is_clear_and_seeded():
    rng = np.random.default_rng(3)
    terrain, anchors = generate_map(rng, 32, 4)
    for ax, ay in anchors:
        # habitat block itself is plain
        for dx in (0, 1):
            for dy in (0, 1):
                assert terrain[ax + dx, ay + dy] == PLAIN
    # every spawn has ice and ore within radius 6 of its anchor
    for ax, ay in anchors:
        near = terrain[max(0, ax - 6):ax + 7, max(0, ay - 6):ay + 7]
        assert (near == ICE).any()
        assert (near == ORE).any()


def test_craters_exist_but_do_not_flood_map():
    rng = np.random.default_rng(5)
    terrain, _ = generate_map(rng, 32, 2)
    frac = (terrain == CRATER).mean()
    assert 0.0 < frac < 0.15
