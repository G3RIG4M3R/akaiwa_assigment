"""Obs (de)serialization shared by the runner and agent kits.

The engine's observations are numpy arrays; over the stdio protocol they
travel as JSON lists. `obs_to_json`/`obs_from_json` convert between the two.
The Python starter kit ships its own copy of `obs_from_json` so participant
submissions stay self-contained.
"""

from __future__ import annotations

import numpy as np

# Bumped whenever the wire format changes; kits hard-fail on mismatch so a
# stale submission is caught at validation instead of playing noops.
# v2: responses must echo the step number ({"actions": ..., "step": n}) so
# the runner can detect a desynchronized bot (e.g. one printing extra lines).
PROTOCOL_VERSION = 2

_ARRAY_DTYPES = {
    "terrain": np.int8,
    "sensor_mask": bool,
    "units_pos": np.int16, "units_stat": np.int16, "units_mask": bool,
    "buildings_pos": np.int16, "buildings_stat": np.int16, "buildings_mask": bool,
    "teams_tp": np.int32, "teams_stage": np.int8, "teams_alive": bool,
}


def obs_to_json(obs: dict) -> dict:
    out = {}
    for k, v in obs.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.integer, np.floating, np.bool_)):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def obs_from_json(obs: dict) -> dict:
    out = {}
    for k, v in obs.items():
        if k in _ARRAY_DTYPES:
            out[k] = np.asarray(v, dtype=_ARRAY_DTYPES[k])
        else:
            out[k] = v
    return out


def actions_to_json(actions: dict) -> dict:
    return {k: (v if k == "annotations" else np.asarray(v).tolist())
            for k, v in actions.items()}
