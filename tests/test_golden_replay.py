"""Golden replay regression: the engine must reproduce a recorded game
exactly. Catches accidental rule drift - any change to game logic that
alters outcomes fails here and forces a conscious decision (regenerate
the golden replay deliberately, or fix the regression)."""

import json
from pathlib import Path

import numpy as np

from akaiwa import AkaiwaEnv
from akaiwa.params import EnvParams
from akaiwa.replay import decompress_replay

GOLDEN = Path(__file__).parent / "data" / "golden_seed7.json"


def _expand_actions(recorded: dict, p: EnvParams) -> dict:
    acts = {}
    for agent, entry in recorded.items():
        units = np.zeros((p.max_units, 3), dtype=np.int64)
        for slot, row in entry.get("units", {}).items():
            units[int(slot)] = row
        spawn = np.zeros(p.max_buildings, dtype=np.int64)
        for i in entry.get("spawn", []):
            spawn[i] = 1
        acts[agent] = {"units": units, "spawn": spawn}
    return acts


def test_engine_reproduces_golden_replay():
    golden = decompress_replay(json.loads(GOLDEN.read_text()))
    params = EnvParams(**golden["params"])
    env = AkaiwaEnv(num_teams=golden["num_teams"], params=params)
    env.reset(seed=golden["seed"])

    assert env.state.terrain.tolist() == golden["terrain"], "map generation drifted"
    assert env.state.to_dict() == golden["states"][0]
    for i, recorded in enumerate(golden["actions"]):
        env.step(_expand_actions(recorded, params))
        assert env.state.to_dict() == golden["states"][i + 1], \
            f"engine diverged from golden replay at step {i + 1}"
