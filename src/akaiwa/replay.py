"""Replay recording: full JSON snapshots per step (v0.1 — delta compression
comes with the viewer phase). The file is what the forked lux-eye will parse."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .env import AkaiwaEnv
from .params import full_dict, revealed_dict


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


class RecordEpisode:
    """Wraps AkaiwaEnv; collects a replay dict and saves it as JSON."""

    def __init__(self, env: AkaiwaEnv):
        self.env = env
        self.replay: dict = {}

    def reset(self, **kwargs):
        obs, infos = self.env.reset(**kwargs)
        st = self.env.state
        self.replay = {
            "version": "0.1.0",
            "engine": "akaiwa",
            "num_teams": self.env.num_teams,
            "params": full_dict(st.params),          # includes hidden params
            "revealed_params": revealed_dict(st.params),
            "terrain": st.terrain.tolist(),
            "states": [st.to_dict()],
            "actions": [],
        }
        return obs, infos

    def step(self, actions: dict):
        result = self.env.step(actions)
        self.replay["actions"].append(_jsonable(actions))
        self.replay["states"].append(self.env.state.to_dict())
        return result

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(_jsonable(self.replay), f)
        return path
