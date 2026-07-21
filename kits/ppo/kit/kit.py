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
    return {k: np.asarray(v).tolist() for k, v in actions.items()}
