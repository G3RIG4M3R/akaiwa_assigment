"""Obs/action JSON <-> numpy conversion - DO NOT EDIT.

(Local copy so your submission is self-contained; mirrors akaiwa.kit.)
"""

import numpy as np

_ARRAY_DTYPES = {
    "terrain": np.int8,
    "sensor_mask": bool,
    "units_pos": np.int16, "units_stat": np.int16, "units_mask": bool,
    "buildings_pos": np.int16, "buildings_stat": np.int16, "buildings_mask": bool,
    "teams_tp": np.int32, "teams_stage": np.int8, "teams_alive": bool,
}


def obs_from_json(obs):
    return {k: (np.asarray(v, dtype=_ARRAY_DTYPES[k]) if k in _ARRAY_DTYPES else v)
            for k, v in obs.items()}


def actions_to_json(actions):
    return {k: (v if k == "annotations" else np.asarray(v).tolist())
            for k, v in actions.items()}


# ---- debug annotations -----------------------------------------------------
# Add an "annotations" list to the dict you return from Agent.act; the viewer
# draws them in your team color on the step you issued them. Max 64 per step.

def line(x1, y1, x2, y2):
    return {"t": "line", "x1": x1, "y1": y1, "x2": x2, "y2": y2}


def circle(x, y, r=1):
    return {"t": "circle", "x": x, "y": y, "r": r}


def mark(x, y):
    return {"t": "mark", "x": x, "y": y}


def text(x, y, s):
    return {"t": "text", "x": x, "y": y, "s": str(s)}
