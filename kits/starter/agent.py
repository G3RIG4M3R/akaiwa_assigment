"""Your agent. Replace the logic in act() - this template just mines whatever
it is standing on, wanders, hauls home when full, and spawns rovers.

Observation cheat sheet (n = num_teams, U = max_units, B = max_buildings):
  obs["terrain"]        (32,32) int8: -1 unseen, 0 plain, 1 ice, 2 ore,
                        3 crater, 4 dust
  obs["sensor_mask"]    (32,32) bool: which tiles you can see this step
  obs["units_pos"]      (n,U,2) x,y (-1 if not visible/alive)
  obs["units_stat"]     (n,U,3) hp, ice-cargo, ore-cargo
  obs["units_mask"]     (n,U)   bool
  obs["buildings_pos"]  (n,B,2) anchor x,y   (habitats occupy 2x2 from anchor)
  obs["buildings_stat"] (n,B,2) type (0 hab,1 solar,2 greenhouse,3 atmo), hp
  obs["buildings_mask"] (n,B)   bool
  obs["teams_tp"], obs["teams_stage"], obs["teams_alive"]: public per-team
  obs["my_energy"], obs["my_water"], obs["my_metal"], obs["my_raw_ice"],
  obs["my_raw_ore"]: your private stocks
  obs["step"], obs["is_day"], obs["storm"]

Actions: {"units": (U,3) int [action_type, dx, dy], "spawn": (B,) 0/1}
  action types: 0 noop, 1 north(y-1), 2 east(x+1), 3 south(y+1), 4 west(x-1),
  5 mine, 6 transfer (needs an own habitat tile within distance 1),
  7 beam(dx,dy), 8/9/10/11 build solar/greenhouse/habitat/atmo at (dx,dy)

Debug annotations: also return "annotations": [kit.line(...), kit.circle(...),
kit.mark(...), kit.text(...)] - the viewer draws them in your team color on
the step you issued them. Use them to see what your policy is thinking.
"""

import numpy as np

import kit

ICE, ORE = 1, 2
NOOP, N, E, S, W, MINE, TRANSFER = 0, 1, 2, 3, 4, 5, 6
MOVES = [N, E, S, W]


class Agent:
    def __init__(self, agent: str, revealed_params: dict):
        self.agent = agent
        self.me = int(agent.split("_")[1])
        self.p = revealed_params
        self.rng = np.random.default_rng(0)

    def act(self, obs: dict, remaining_overage: float) -> dict:
        p, me = self.p, self.me
        units = np.zeros((p["max_units"], 3), dtype=int)
        spawn = np.zeros(p["max_buildings"], dtype=int)

        # my habitat tiles (for hauling home)
        hab_tiles = []
        for i in range(p["max_buildings"]):
            if obs["buildings_mask"][me][i] and obs["buildings_stat"][me][i][0] == 0:
                x, y = obs["buildings_pos"][me][i]
                hab_tiles += [(x + dx, y + dy) for dx in (0, 1) for dy in (0, 1)]

        for slot in range(p["max_units"]):
            if not obs["units_mask"][me][slot]:
                continue
            x, y = obs["units_pos"][me][slot]
            hp, ice, ore = obs["units_stat"][me][slot]
            near_home = any(max(abs(x - hx), abs(y - hy)) <= 1
                            for hx, hy in hab_tiles)
            if (ice + ore) >= 30 and near_home:
                units[slot] = (TRANSFER, 0, 0)
            elif (ice + ore) >= 30 and hab_tiles:
                hx, hy = hab_tiles[0]
                units[slot] = (E if hx > x else W if hx < x
                               else S if hy > y else N, 0, 0)
            elif obs["terrain"][x, y] in (ICE, ORE):
                units[slot] = (MINE, 0, 0)
            else:
                units[slot] = (self.rng.choice(MOVES), 0, 0)

        if obs["my_metal"] >= p["cost_rover_metal"]:
            for i in range(p["max_buildings"]):
                if (obs["buildings_mask"][me][i]
                        and obs["buildings_stat"][me][i][0] == 0):
                    spawn[i] = 1
                    break

        annotations = []
        # Debug drawings render in the viewer in your team color (toggle in
        # the legend panel). Uncomment to see the channel work, then draw
        # what your own policy is thinking:
        # if hab_tiles:
        #     hx, hy = hab_tiles[0]
        #     annotations.append(kit.circle(hx + 0.5, hy + 0.5, 2))
        #     annotations.append(kit.text(hx + 0.5, hy - 1.2, "home"))
        return {"units": units, "spawn": spawn, "annotations": annotations}
