"""Verify issued actions with stable engine entity IDs in an offline replay."""

import argparse
from collections import Counter
import json
from pathlib import Path

from akaiwa.params import A_MINE, A_TRANSFER, BUILD_ACTION_TYPE, MOVE_DELTAS
from akaiwa.replay import load_replay
from project.kit.core.obs import building_tiles

CATEGORIES = ("move", "mine", "transfer", "build", "spawn")


def audit(path: Path, seat: int) -> dict:
    replay = load_replay(path)
    states, actions = replay["states"], replay["actions"]
    agent = f"player_{seat}"
    size = len(replay["terrain"])
    issued = Counter(dict.fromkeys(CATEGORIES, 0))
    observed = issued.copy()
    first = {}
    if len(states) != len(actions) + 1 or not states[-1]["done"]:
        raise ValueError("Expected complete replay with consecutive states")

    def confirm(kind, step, slot, before, after):
        observed[kind] += 1
        first.setdefault(kind, {"step": step, "slot": slot, "before": before, "after": after})

    for step, act in enumerate(actions):
        before, after = states[step:step + 2]
        entry = act.get(agent, {})
        units_before = {unit["slot"]: unit for unit in before["units"] if unit["team"] == seat}
        units_after = {unit["uid"]: unit for unit in after["units"] if unit["team"] == seat}
        buildings_before = {b["slot"]: b for b in before["buildings"] if b["team"] == seat}
        building_ids = {b["bid"] for b in buildings_before.values()}
        new_buildings = {(b["btype"], b["x"], b["y"]): b for b in after["buildings"]
                         if b["team"] == seat and b["bid"] not in building_ids}
        for slot, (code, dx, dy) in entry.get("units", {}).items():
            slot = int(slot)
            previous = units_before.get(slot)
            if previous is None:
                continue
            current = units_after.get(previous["uid"])
            x, y = previous["x"], previous["y"]
            cargo = previous["ice"] + previous["ore"]
            if code in MOVE_DELTAS:
                kind = "move"
                mx, my = MOVE_DELTAS[code]
                success = current and (current["x"], current["y"]) == ((x + mx) % size, (y + my) % size)
            elif code == A_MINE:
                kind = "mine"
                success = current and current["ice"] + current["ore"] > cargo
            elif code == A_TRANSFER:
                kind = "transfer"
                success = current and current["ice"] + current["ore"] == 0 < cargo
            elif code in BUILD_ACTION_TYPE:
                kind = "build"
                current = new_buildings.get((BUILD_ACTION_TYPE[code], (x + dx) % size, (y + dy) % size))
                success = current is not None
            else:
                continue
            issued[kind] += 1
            if success:
                confirm(kind, step, slot, previous, current)

        old_ids = {u["uid"] for u in units_before.values()}
        for slot in entry.get("spawn", []):
            issued["spawn"] += 1
            building = buildings_before.get(slot)
            if building is None:
                continue
            tiles = building_tiles(building["x"], building["y"], building["btype"])
            for unit in units_after.values():
                if unit["uid"] not in old_ids and (unit["x"], unit["y"]) in tiles:
                    confirm("spawn", step, slot, building, unit)
                    break
    return {"seat": seat, "steps": len(actions), "winner": states[-1]["winner"],
            "issued": dict(issued), "confirmed": dict(observed), "first": first}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--seat", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.replay, args.seat), indent=2))
