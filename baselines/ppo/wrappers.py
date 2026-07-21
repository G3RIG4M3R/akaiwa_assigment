"""Single-team RL view of Akaiwa.

AkaiwaSoloEnv: you are player_0; every opponent is a scripted RulesBot.
The policy controls all rover slots each step (MultiDiscrete). Spawning is
scripted (macro), build *directions* are auto-resolved — the policy decides
WHAT to do, the wrapper handles the fiddly geometry:

  per-slot actions (10):
    0 noop, 1 north, 2 east, 3 south, 4 west,
    5 mine, 6 transfer, 7 build solar, 8 build greenhouse, 9 build atmo

Observations: dict of
  "map":     float32 (12, S, S) planes (fog-masked)
  "scalars": float32 (10,)
Reward (shaped, per step): 0.01*max(0, d(team cargo)) + 0.02*d(water+metal)
+ 0.02*d(TP beyond the habitat trickle) + 0.5 per stage-up + 10*terminal
placement reward. The cargo term densifies the signal: mining pays a little
immediately, hauling+refining pays more, terraforming pays most.
Each reset draws a fresh seed => new map AND new hidden params, so the
policy trains across the whole parameter distribution.
"""

from __future__ import annotations

import numpy as np

from akaiwa import AkaiwaEnv
from akaiwa.bots import RulesBot
from akaiwa.params import (
    A_BUILD_ATMO, A_BUILD_GREENHOUSE, A_BUILD_SOLAR, A_MINE, A_TRANSFER,
    CRATER, DUST, HABITAT, ICE, ORE, PLAIN,
)

N_SLOT_ACTIONS = 10
MAP_PLANES = 12
N_SCALARS = 10
_BUILD_MAP = {7: A_BUILD_SOLAR, 8: A_BUILD_GREENHOUSE, 9: A_BUILD_ATMO}
_BUILD_DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


class AkaiwaSoloEnv:
    """Gym-style API (reset/step) without a gym dependency."""

    def __init__(self, num_teams: int = 2, fog: bool = True,
                 seed: int = 0, spawn_target: int = 8):
        self.env = AkaiwaEnv(num_teams=num_teams, fog=fog)
        self.num_teams = num_teams
        self.rng = np.random.default_rng(seed)
        self.spawn_target = spawn_target
        self.bots: dict = {}
        self.p: dict = {}
        self._prev: dict = {}
        self.obs_raw: dict = {}

    # ----------------------------------------------------------------- API

    def reset(self):
        seed = int(self.rng.integers(0, 2**31 - 1))
        obs, infos = self.env.reset(seed=seed)
        self.p = infos["player_0"]["revealed_params"]
        self.bots = {
            a: RulesBot(a, infos[a]["revealed_params"], seed=seed + i)
            for i, a in enumerate(self.env.agents) if a != "player_0"}
        self.obs_raw = obs
        st = self._team_state(obs["player_0"])
        self._prev = st
        return self._encode(obs["player_0"])

    def step(self, slot_actions: np.ndarray):
        obs0 = self.obs_raw["player_0"]
        acts = {a: bot.act(self.obs_raw[a]) for a, bot in self.bots.items()}
        acts["player_0"] = self._translate(obs0, slot_actions)
        obs, rewards, term, trunc, infos = self.env.step(acts)
        self.obs_raw = obs

        o0 = obs["player_0"]
        cur = self._team_state(o0)
        rew = (0.01 * max(0.0, cur["cargo"] - self._prev["cargo"])
               + 0.02 * (cur["stock"] - self._prev["stock"])
               + 0.02 * max(0.0, cur["tp"] - self._prev["tp"] - self._prev["habs"])
               + 0.5 * (cur["stage"] - self._prev["stage"]))
        done = term["player_0"] or trunc["player_0"]
        if done:
            rew += 10.0 * rewards["player_0"]
        self._prev = cur
        info = infos.get("player_0", {})
        info["tp"] = cur["tp"]
        info["stage"] = cur["stage"]
        return self._encode(o0), float(rew), done, info

    # ------------------------------------------------------------ internals

    def _team_state(self, o) -> dict:
        habs = int(sum(1 for i in range(self.p["max_buildings"])
                       if o["buildings_mask"][0][i]
                       and o["buildings_stat"][0][i][0] == HABITAT))
        cargo = float(sum(
            int(o["units_stat"][0][s][1]) + int(o["units_stat"][0][s][2])
            for s in range(self.p["max_units"]) if o["units_mask"][0][s]))
        return {"stock": float(o["my_water"] + o["my_metal"]),
                "tp": float(o["teams_tp"][0]),
                "stage": float(o["teams_stage"][0]),
                "habs": habs, "cargo": cargo}

    def _translate(self, o, slot_actions: np.ndarray) -> dict:
        p = self.p
        units = np.zeros((p["max_units"], 3), dtype=np.int64)
        occupied = {tuple(o["units_pos"][0][s]) for s in range(p["max_units"])
                    if o["units_mask"][0][s]}
        for slot in range(p["max_units"]):
            if not o["units_mask"][0][slot]:
                continue
            a = int(slot_actions[slot])
            if a <= 6:
                units[slot] = (a, 0, 0)  # engine codes 0-6 match ours
            else:
                x, y = (int(v) for v in o["units_pos"][0][slot])
                d = self._build_dir(o, x, y, occupied)
                if d is not None:
                    units[slot] = (_BUILD_MAP[a], d[0], d[1])

        spawn = np.zeros(p["max_buildings"], dtype=np.int64)
        n_units = int(o["units_mask"][0].sum())
        if (n_units < min(self.spawn_target, p["max_units"])
                and o["my_metal"] >= p["cost_rover_metal"] + 15):
            for i in range(p["max_buildings"]):
                if (o["buildings_mask"][0][i]
                        and o["buildings_stat"][0][i][0] == HABITAT):
                    spawn[i] = 1
                    break
        return {"units": units, "spawn": spawn}

    def _build_dir(self, o, x, y, occupied):
        n = self.p["map_size"]
        terrain = o["terrain"]
        btiles = set()
        for t in range(self.num_teams):
            for i in range(self.p["max_buildings"]):
                if not o["buildings_mask"][t][i]:
                    continue
                bx, by = (int(v) for v in o["buildings_pos"][t][i])
                span = 2 if o["buildings_stat"][t][i][0] == HABITAT else 1
                for dx in range(span):
                    for dy in range(span):
                        btiles.add((bx + dx, by + dy))
        for dx, dy in _BUILD_DIRS:
            tx, ty = x + dx, y + dy
            if (0 <= tx < n and 0 <= ty < n and terrain[tx, ty] == PLAIN
                    and (tx, ty) not in btiles and (tx, ty) not in occupied):
                return dx, dy
        return None

    def _encode(self, o) -> dict:
        p = self.p
        n = p["map_size"]
        m = np.zeros((MAP_PLANES, n, n), dtype=np.float32)
        t = o["terrain"]
        m[0] = t == ICE
        m[1] = t == ORE
        m[2] = t == CRATER
        m[3] = t == DUST
        m[4] = t == -1                       # unseen
        m[5] = o["sensor_mask"]
        for team in range(self.num_teams):
            own = team == 0
            for s in range(p["max_units"]):
                if not o["units_mask"][team][s]:
                    continue
                x, y = (int(v) for v in o["units_pos"][team][s])
                if own:
                    m[6, x, y] = 1.0
                    _hp, ice, ore = o["units_stat"][team][s]
                    m[7, x, y] = (float(ice) + float(ore)) / p["rover_cargo"]
                else:
                    m[8, x, y] = 1.0
            for i in range(p["max_buildings"]):
                if not o["buildings_mask"][team][i]:
                    continue
                bx, by = (int(v) for v in o["buildings_pos"][team][i])
                btype = int(o["buildings_stat"][team][i][0])
                span = 2 if btype == HABITAT else 1
                plane = (9 if btype == HABITAT else 10) if own else 11
                for dx in range(span):
                    for dy in range(span):
                        m[plane, bx + dx, by + dy] = 1.0

        enemy_tp = max((float(o["teams_tp"][t]) for t in range(1, self.num_teams)),
                       default=0.0)
        scalars = np.array([
            o["my_energy"] / 500.0,
            min(o["my_water"], 300) / 300.0,
            min(o["my_metal"], 300) / 300.0,
            o["teams_tp"][0] / 1000.0,
            o["teams_stage"][0] / 3.0,
            o["step"] / p["max_steps"],
            float(o["is_day"]),
            float(o["storm"]),
            o["units_mask"][0].sum() / p["max_units"],
            enemy_tp / 1000.0,
        ], dtype=np.float32)
        return {"map": m, "scalars": scalars}
