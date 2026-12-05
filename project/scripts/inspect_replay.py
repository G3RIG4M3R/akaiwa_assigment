"""Check the shape and terminal evidence of one official runner replay."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from akaiwa.replay import decompress_replay


def inspect(path: Path) -> dict:
    raw = path.read_bytes()
    replay = json.loads(raw)
    states = decompress_replay(replay)["states"]
    result = replay["result"]
    actions = replay["actions"]
    final = states[-1]
    if (len(states) != len(actions) + 1 or len(actions) != result["steps"]
            or final["step"] != result["steps"] or not final["done"]
            or final["winner"] != result["winner"]):
        raise ValueError("Inconsistent action, state and terminal metadata")
    alive = sum(team["alive"] for team in final["teams"])
    if alive > 1 and final["step"] != replay["revealed_params"]["max_steps"]:
        raise ValueError("Replay ended before the step limit with multiple surviving teams")

    counts = {}
    for team in replay["teams_meta"]:
        agent = team["agent"]
        units = Counter()
        spawn = 0
        for step in actions:
            entry = step[agent]
            units.update(row[0] for row in entry.get("units", {}).values())
            spawn += len(entry.get("spawn", []))
        counts[agent] = {"unit_codes": dict(sorted(units.items())), "spawn_requests": spawn}
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "format": replay["format"], "version": replay["version"],
        "snapshots": len(states), "actions": len(actions),
        "end_by": "step limit" if alive > 1 else "domination",
        "teams_meta": replay["teams_meta"],
        "result": result,
        "requests": counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    print(json.dumps(inspect(parser.parse_args().replay), indent=2))
