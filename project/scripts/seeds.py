"""Map seed partitions and stable RNG seeds for in-process RulesBot instances."""

from __future__ import annotations

import hashlib
import json

SEED_RANGES = {
    "debug": range(0, 100_000),
    "train": range(100_000, 200_000_000),
    "development": range(200_000_000, 300_000_000),
    "held_out": range(300_000_000, 400_000_000),
}
MANIFEST_SEED = 20_261_130
HELD_OUT_GAMES = 24


def _digest(namespace: str, *parts: int) -> int:
    key = ":".join([namespace, *map(str, parts)])
    return int.from_bytes(hashlib.sha256(key.encode("ascii")).digest()[:8], "big")


def opponent_seed(map_seed: int, opponent_seat: int) -> int:
    """Derive a separate RulesBot RNG stream, shared across compared variants."""
    return _digest("akaiwa-rules-v1", map_seed, opponent_seat)


def held_out_manifest() -> dict:
    """Reserve seed IDs without creating environments or observing outcomes."""
    pool = SEED_RANGES["held_out"]
    used = set()
    cases = []
    draw = 0
    while len(cases) < HELD_OUT_GAMES:
        seed = pool.start + _digest("akaiwa-held-out-v1", MANIFEST_SEED, draw) % len(pool)
        draw += 1
        if seed in used:
            continue
        used.add(seed)
        cases.append({"map_seed": seed, "learner_seat": len(cases) % 2})
    return {"algorithm": "akaiwa-held-out-v1", "manifest_seed": MANIFEST_SEED, "cases": cases}


if __name__ == "__main__":
    print(json.dumps(held_out_manifest(), indent=2))
