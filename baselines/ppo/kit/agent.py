"""Submission wrapper for the PPO baseline: loads model.pt from this folder
and replays the exact wrappers.py observation encoding / action translation.

To submit a trained policy: copy this folder, drop in your model.pt, done.
(This template needs `akaiwa` + torch installed on the eval machine; the
course eval image has both.)
"""

import sys
from pathlib import Path

import numpy as np
import torch

# policy.py + wrappers.py live next to this file in a packaged submission
# (the notebook copies them in); fall back to baselines/ppo during development
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from policy import Policy                      # noqa: E402
from wrappers import AkaiwaSoloEnv, MAP_PLANES  # noqa: E402, F401


class Agent:
    def __init__(self, agent: str, revealed_params: dict):
        self.me = int(agent.split("_")[1])
        self.p = revealed_params
        # borrow the wrapper's encoder/translator without creating an env
        self.codec = AkaiwaSoloEnv.__new__(AkaiwaSoloEnv)
        self.codec.p = revealed_params
        self.codec.num_teams = revealed_params["num_teams"]
        self.codec.spawn_target = 8
        self.policy = Policy(map_size=revealed_params["map_size"],
                             max_units=revealed_params["max_units"])
        self.policy.load_state_dict(
            torch.load(HERE / "model.pt", map_location="cpu"))
        self.policy.eval()

    def act(self, obs: dict, remaining_overage: float) -> dict:
        obs = self._as_player0(obs)
        enc = self.codec._encode(obs)
        with torch.no_grad():
            logits, _ = self.policy.forward(
                torch.as_tensor(enc["map"]).unsqueeze(0),
                torch.as_tensor(enc["scalars"]).unsqueeze(0))
            slot_actions = logits.argmax(-1).squeeze(0).numpy()
        return self.codec._translate(obs, slot_actions)

    def _as_player0(self, obs: dict) -> dict:
        """The policy was trained as player_0; swap team axes accordingly."""
        if self.me == 0:
            return obs
        order = [self.me] + [t for t in range(self.p["num_teams"]) if t != self.me]
        out = dict(obs)
        for k in ("units_pos", "units_stat", "units_mask",
                  "buildings_pos", "buildings_stat", "buildings_mask",
                  "teams_tp", "teams_stage", "teams_alive"):
            out[k] = np.asarray(obs[k])[order]
        return out
