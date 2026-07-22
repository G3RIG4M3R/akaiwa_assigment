"""Replay recording with delta compression.

Format "delta" (default): states[0] is a full snapshot; every later entry
stores only what changed - added/removed/changed units and buildings (keyed
by uid/bid), changed team fields, and storm/winner/done transitions. A
400-step match shrinks roughly 5-10x vs full snapshots. `decompress_replay`
restores full snapshots (the web viewer does the same client-side).

Agent debug annotations (an "annotations" list inside an agent's action
dict) are passed through to the replay - sanitized and capped - and rendered
by the viewer in the submitting team's color.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .env import AkaiwaEnv
from .params import full_dict, revealed_dict

MAX_ANNOTATIONS_PER_STEP = 64
MAX_ANNOTATION_TEXT = 48
_ANNOTATION_FIELDS = {
    "line": ("x1", "y1", "x2", "y2"),
    "circle": ("x", "y", "r"),
    "mark": ("x", "y"),
    "text": ("x", "y"),
}


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def sanitize_annotations(raw) -> list:
    """Whitelist annotation commands; drop anything malformed."""
    out = []
    if not isinstance(raw, (list, tuple)):
        return out
    for cmd in raw[:MAX_ANNOTATIONS_PER_STEP]:
        if not isinstance(cmd, dict):
            continue
        t = cmd.get("t")
        fields = _ANNOTATION_FIELDS.get(t)
        if fields is None:
            continue
        try:
            clean = {"t": t}
            for f in fields:
                v = float(cmd[f])
                if not math.isfinite(v):  # NaN/inf would corrupt replay JSON
                    raise ValueError(f)
                clean[f] = v
            if t == "text":
                clean["s"] = str(cmd.get("s", ""))[:MAX_ANNOTATION_TEXT]
            out.append(clean)
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _diff_collection(prev: list, cur: list, key: str) -> dict:
    pm = {e[key]: e for e in prev}
    cm = {e[key]: e for e in cur}
    out = {}
    added = [e for k, e in cm.items() if k not in pm]
    removed = [k for k in pm if k not in cm]
    changed = []
    for k, e in cm.items():
        p = pm.get(k)
        if p is not None and e != p:
            ch = {key: k}
            ch.update({f: v for f, v in e.items() if p.get(f) != v})
            changed.append(ch)
    if added:
        out["added"] = added
    if removed:
        out["removed"] = removed
    if changed:
        out["changed"] = changed
    return out


def diff_state(prev: dict, cur: dict) -> dict:
    d: dict = {"step": cur["step"]}
    for coll, key in (("units", "uid"), ("buildings", "bid")):
        cd = _diff_collection(prev[coll], cur[coll], key)
        if cd:
            d[coll] = cd
    teams_changed = []
    for p, c in zip(prev["teams"], cur["teams"]):
        if p != c:
            ch = {"team": c["team"]}
            ch.update({f: v for f, v in c.items() if p.get(f) != v})
            teams_changed.append(ch)
    if teams_changed:
        d["teams"] = teams_changed
    for field in ("storm_active", "winner", "done"):
        if cur[field] != prev[field]:
            d[field] = cur[field]
    return d


def _apply_diff(prev: dict, d: dict) -> dict:
    cur = {
        "step": d["step"],
        "storm_active": d.get("storm_active", prev["storm_active"]),
        "winner": d.get("winner", prev["winner"]),
        "done": d.get("done", prev["done"]),
        "units": [dict(u) for u in prev["units"]],
        "buildings": [dict(b) for b in prev["buildings"]],
        "teams": [dict(t) for t in prev["teams"]],
    }
    for coll, key in (("units", "uid"), ("buildings", "bid")):
        cd = d.get(coll)
        if not cd:
            continue
        removed = set(cd.get("removed", []))
        items = {e[key]: e for e in cur[coll] if e[key] not in removed}
        for ch in cd.get("changed", []):
            items[ch[key]].update(ch)
        for e in cd.get("added", []):
            items[e[key]] = dict(e)
        cur[coll] = list(items.values())
    for ch in d.get("teams", []):
        cur["teams"][ch["team"]].update(ch)
    return cur


def decompress_replay(replay: dict) -> dict:
    """Return a copy of the replay with full snapshots in `states`."""
    if replay.get("format") != "delta":
        return replay
    out = dict(replay)
    states = [replay["states"][0]]
    for d in replay["states"][1:]:
        states.append(_apply_diff(states[-1], d))
    out["states"] = states
    out["format"] = "full"
    return out


def load_replay(path: str | Path) -> dict:
    with open(path) as f:
        return decompress_replay(json.load(f))


class RecordEpisode:
    """Wraps AkaiwaEnv; collects a replay dict and saves it as JSON."""

    def __init__(self, env: AkaiwaEnv, compress: bool = True):
        self.env = env
        self.compress = compress
        self.replay: dict = {}
        self._prev_state: dict | None = None

    def reset(self, **kwargs):
        obs, infos = self.env.reset(**kwargs)
        st = self.env.state
        full0 = st.to_dict()
        self.replay = {
            "version": "0.2.0",
            "engine": "akaiwa",
            "format": "delta" if self.compress else "full",
            "num_teams": self.env.num_teams,
            "params": full_dict(st.params),          # includes hidden params
            "revealed_params": revealed_dict(st.params),
            "terrain": st.terrain.tolist(),
            "states": [full0],
            "actions": [],
        }
        self._prev_state = full0
        return obs, infos

    def step(self, actions: dict):
        result = self.env.step(actions)
        recorded = {}
        for agent, act in (actions or {}).items():
            if not isinstance(act, dict):
                continue
            entry: dict = {}
            p = self.env.state.params
            try:
                units = np.asarray(act.get("units", ()),
                                   dtype=np.int64).reshape(-1, 3)[: p.max_units]
            except (ValueError, TypeError, OverflowError):
                units = np.zeros((0, 3), dtype=np.int64)
            sparse = {int(i): [int(v) for v in row]
                      for i, row in enumerate(units) if any(row)}
            if sparse:
                entry["units"] = sparse  # slot -> [type, dx, dy], noops omitted
            try:
                spawn = np.asarray(act.get("spawn", ()),
                                   dtype=np.int64).reshape(-1)[: p.max_buildings]
            except (ValueError, TypeError, OverflowError):
                spawn = np.zeros(0, dtype=np.int64)
            idx = [int(i) for i in np.flatnonzero(spawn)]
            if idx:
                entry["spawn"] = idx     # building slots that spawned
            notes = sanitize_annotations(act.get("annotations"))
            if notes:
                entry["annotations"] = notes
            recorded[agent] = entry
        self.replay["actions"].append(recorded)

        cur = self.env.state.to_dict()
        if self.compress:
            self.replay["states"].append(diff_state(self._prev_state, cur))
        else:
            self.replay["states"].append(cur)
        self._prev_state = cur
        return result

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(_jsonable(self.replay), f)
        return path
