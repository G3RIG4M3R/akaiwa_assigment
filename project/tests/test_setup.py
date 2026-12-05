import json
from itertools import combinations
from pathlib import Path

import pytest

from akaiwa import AkaiwaEnv
from project.scripts.seeds import SEED_RANGES, held_out_manifest, opponent_seed

PROJECT = Path(__file__).resolve().parents[1]


def test_wrappers_match_starter():
    for name in ("main.py", "kit.py"):
        assert (PROJECT / "kit" / name).read_bytes() == (
            PROJECT.parent / "kits" / "starter" / name
        ).read_bytes()


def test_seed_partitions_and_reserved_manifest():
    for left, right in combinations(SEED_RANGES.values(), 2):
        assert left.stop <= right.start or right.stop <= left.start
    manifest = json.loads((PROJECT / "configs" / "held_out.json").read_text())
    assert manifest == held_out_manifest()
    cases = manifest["cases"]
    seeds = {c["map_seed"] for c in cases}
    assert len(seeds) == len(cases) == 24
    assert all(seed in SEED_RANGES["held_out"] for seed in seeds)
    assert [c["learner_seat"] for c in cases] == [0, 1] * 12
    derived = {opponent_seed(seed, seat) for seed in seeds for seat in (0, 1)}
    assert len(derived) == 48
    assert not derived.intersection(seeds)


@pytest.mark.parametrize("split", ["debug", "train", "development", "held_out"])
def test_seed_range_endpoints_accepted_by_engine(split):
    pool = SEED_RANGES[split]
    # Accept the reserved range without opening any of the manifest cases.
    env = AkaiwaEnv()
    for seed in (pool.start, pool.stop - 1):
        assert seed not in {case["map_seed"] for case in held_out_manifest()["cases"]}
        obs, _ = env.reset(seed=seed)
        assert obs["player_0"]["step"] == 0
