"""Scripted sparring bot. NOT submittable in the competition - it exists to
validate game balance, provide a sparring opponent, and serve as the bar
the RL baseline is expected to clear.

Plays only from its own (fog-of-war) observations plus the revealed params:
builds a terrain memory, mines ice/ore with role-split rovers, hauls to the
habitat, builds solar → greenhouses → atmosphere processor as stages unlock,
and optionally beams enemies that come close.
"""

from __future__ import annotations

import numpy as np

from ..params import (
    PLAIN, ICE, ORE, CRATER,
    HABITAT, SOLAR, GREENHOUSE, ATMO,
    A_NOOP, A_NORTH, A_EAST, A_SOUTH, A_WEST, A_MINE, A_TRANSFER, A_BEAM,
    A_BUILD_SOLAR, A_BUILD_GREENHOUSE, A_BUILD_ATMO,
)

DIR_ACTIONS = {(0, -1): A_NORTH, (1, 0): A_EAST, (0, 1): A_SOUTH, (-1, 0): A_WEST}
BUILD_DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
CARGO_HAUL_THRESHOLD = 40
SAFE_BEAM_RANGE = 3      # true beam_range is hidden (3-5); assume the minimum
TARGET_SOLAR = 2
TARGET_GREENHOUSES = 3
TARGET_ROVERS = 6


def torus_delta(frm: int, to: int, n: int) -> int:
    """Shortest signed delta from frm to to on a ring of size n."""
    return (to - frm + n // 2) % n - n // 2


class RulesBot:
    def __init__(self, agent: str, revealed_params: dict,
                 seed: int = 0, aggressive: bool = False):
        self.agent = agent
        self.me = int(agent.split("_")[1])
        self.p = revealed_params
        self.n = revealed_params["map_size"]
        self.memory = np.full((self.n, self.n), -1, dtype=np.int8)
        self.rng = np.random.default_rng(seed)
        self.aggressive = aggressive
        self.last_pos: dict[int, tuple[int, int]] = {}
        self.stuck: dict[int, int] = {}

    # ------------------------------------------------------------------ act

    def act(self, obs: dict) -> dict:
        p, me = self.p, self.me
        mask = obs["sensor_mask"]
        self.memory[mask] = obs["terrain"][mask]

        actions = np.zeros((p["max_units"], 3), dtype=np.int64)
        spawn = np.zeros(p["max_buildings"], dtype=np.int64)

        hab_tiles, own_btiles, counts = self._my_buildings(obs)
        if not hab_tiles:  # eliminated or pre-reset
            return {"units": actions, "spawn": spawn}
        enemies = self._visible_enemies(obs)
        my_pos = {tuple(obs["units_pos"][me][s])
                  for s in range(p["max_units"]) if obs["units_mask"][me][s]}
        # all tiles known to hold a building (any team): terrain memory shows
        # PLAIN underneath them, so exclude explicitly or builds bounce
        blocked = set(hab_tiles) | own_btiles | self._visible_building_tiles(obs)

        build_action = self._pick_build(obs, counts)
        built = False
        for slot in range(p["max_units"]):
            if not obs["units_mask"][me][slot]:
                continue
            x, y = (int(v) for v in obs["units_pos"][me][slot])
            hp, ice, ore = (int(v) for v in obs["units_stat"][me][slot])
            cargo = ice + ore

            if (self.aggressive and obs["my_energy"] > 150 and enemies):
                shot = self._beam_target(x, y, enemies)
                if shot is not None:
                    actions[slot] = (A_BEAM, *shot)
                    continue

            if build_action is not None and not built:
                d = self._build_dir(x, y, blocked, my_pos)
                if d is not None:
                    actions[slot] = (build_action, *d)
                    built = True
                    continue

            near_home = any(
                max(abs(torus_delta(x, hx, self.n)),
                    abs(torus_delta(y, hy, self.n))) <= 1
                for hx, hy in hab_tiles)
            if cargo >= CARGO_HAUL_THRESHOLD or (cargo > 0 and near_home):
                if near_home:
                    actions[slot] = (A_TRANSFER, 0, 0)
                else:
                    actions[slot] = self._move_toward(
                        x, y, self._nearest_of(hab_tiles, x, y), own_btiles)
                continue

            want = ICE if slot % 2 == 0 else ORE
            if self.memory[x, y] == want and cargo < p["rover_cargo"]:
                actions[slot] = (A_MINE, 0, 0)
                continue
            tgt = self._nearest_terrain(want, x, y)
            if tgt is None:
                tgt = self._nearest_terrain(-1, x, y)  # explore the unknown
            if tgt is not None:
                actions[slot] = self._move_toward(x, y, tgt, own_btiles)

        self._unstick(obs, actions, own_btiles)

        n_units = int(obs["units_mask"][me].sum())
        reserve = 0 if n_units < 4 else self.p["cost_solar_metal"]
        if (n_units < min(TARGET_ROVERS, p["max_units"])
                and obs["my_metal"] >= p["cost_rover_metal"] + reserve):
            for i in range(p["max_buildings"]):
                if (obs["buildings_mask"][me][i]
                        and obs["buildings_stat"][me][i][0] == HABITAT):
                    spawn[i] = 1
                    break
        return {"units": actions, "spawn": spawn}

    def _unstick(self, obs, actions, own_btiles):
        """Deterministic greedy pathing deadlocks against stationary teammates
        (both sides re-choose the same blocked move forever). If a unit tried
        to move last step but stayed put, route it randomly this step."""
        me, p = self.me, self.p
        for slot in range(p["max_units"]):
            if not obs["units_mask"][me][slot]:
                self.last_pos.pop(slot, None)
                self.stuck.pop(slot, None)
                continue
            pos = tuple(int(v) for v in obs["units_pos"][me][slot])
            if pos == self.last_pos.get(slot):
                self.stuck[slot] = self.stuck.get(slot, 0) + 1
            else:
                self.stuck[slot] = 0
            self.last_pos[slot] = pos
            # 3+ failed moves = genuine deadlock (not a brief energy shortage):
            # take one random step, then give greedy another 3 tries.
            if actions[slot][0] in (A_NORTH, A_EAST, A_SOUTH, A_WEST) \
                    and self.stuck.get(slot, 0) >= 3:
                x, y = pos
                options = [d for (sx, sy), d in DIR_ACTIONS.items()
                           if self.memory[(x + sx) % self.n, (y + sy) % self.n] != CRATER
                           and ((x + sx) % self.n, (y + sy) % self.n) not in own_btiles]
                if options:
                    actions[slot] = (self.rng.choice(options), 0, 0)
                    self.stuck[slot] = 0

    # -------------------------------------------------------------- helpers

    def _my_buildings(self, obs):
        p, me = self.p, self.me
        hab_tiles: list[tuple[int, int]] = []
        own_btiles: set[tuple[int, int]] = set()
        counts = {HABITAT: 0, SOLAR: 0, GREENHOUSE: 0, ATMO: 0}
        for i in range(p["max_buildings"]):
            if not obs["buildings_mask"][me][i]:
                continue
            btype, _hp = (int(v) for v in obs["buildings_stat"][me][i])
            x, y = (int(v) for v in obs["buildings_pos"][me][i])
            counts[btype] += 1
            if btype == HABITAT:
                tiles = [(x + dx, y + dy) for dx in (0, 1) for dy in (0, 1)]
                hab_tiles += tiles
            else:
                own_btiles.add((x, y))
        return hab_tiles, own_btiles, counts

    def _pick_build(self, obs, counts):
        p = self.p
        stage = int(obs["teams_stage"][self.me])
        metal, water = obs["my_metal"], obs["my_water"]
        if (stage >= 3 and counts[ATMO] < 1
                and metal >= p["cost_atmo_metal"] and water >= p["cost_atmo_water"]):
            return A_BUILD_ATMO
        if (stage >= 2 and counts[GREENHOUSE] < TARGET_GREENHOUSES
                and metal >= p["cost_greenhouse_metal"] + p["cost_rover_metal"]
                and water >= p["cost_greenhouse_water"]):
            return A_BUILD_GREENHOUSE
        if (counts[SOLAR] < TARGET_SOLAR
                and metal >= p["cost_solar_metal"] + p["cost_rover_metal"]):
            return A_BUILD_SOLAR
        return None

    def _visible_building_tiles(self, obs):
        tiles: set[tuple[int, int]] = set()
        for t in range(self.p["num_teams"]):
            for i in range(self.p["max_buildings"]):
                if not obs["buildings_mask"][t][i]:
                    continue
                x, y = (int(v) for v in obs["buildings_pos"][t][i])
                span = 2 if int(obs["buildings_stat"][t][i][0]) == HABITAT else 1
                for dx in range(span):
                    for dy in range(span):
                        tiles.add(((x + dx) % self.n, (y + dy) % self.n))
        return tiles

    def _visible_enemies(self, obs):
        out = []
        for t in range(self.p["num_teams"]):
            if t == self.me:
                continue
            for s in range(self.p["max_units"]):
                if obs["units_mask"][t][s]:
                    out.append(tuple(int(v) for v in obs["units_pos"][t][s]))
        return out

    def _beam_target(self, x, y, enemies):
        near = [(ex, ey) for ex, ey in enemies
                if max(abs(torus_delta(x, ex, self.n)),
                       abs(torus_delta(y, ey, self.n))) <= SAFE_BEAM_RANGE]
        if not near:
            return None
        ex, ey = self._nearest_of(near, x, y)
        return torus_delta(x, ex, self.n), torus_delta(y, ey, self.n)

    def _build_dir(self, x, y, own_btiles, my_pos):
        for dx, dy in BUILD_DIRS:
            tx, ty = (x + dx) % self.n, (y + dy) % self.n
            if (self.memory[tx, ty] == PLAIN
                    and (tx, ty) not in own_btiles and (tx, ty) not in my_pos):
                return dx, dy
        return None

    def _nearest_of(self, tiles, x, y):
        return min(tiles, key=lambda t: max(
            abs(torus_delta(x, t[0], self.n)),
            abs(torus_delta(y, t[1], self.n))))

    def _nearest_terrain(self, value, x, y):
        cells = np.argwhere(self.memory == value)
        if len(cells) == 0:
            return None
        half = self.n // 2
        dx = (cells[:, 0] - x + half) % self.n - half
        dy = (cells[:, 1] - y + half) % self.n - half
        d = np.maximum(np.abs(dx), np.abs(dy))
        cx, cy = cells[int(d.argmin())]
        return int(cx), int(cy)

    def _move_toward(self, x, y, tgt, own_btiles):
        if tgt is None or (x, y) == tuple(tgt):
            return (A_NOOP, 0, 0)
        tx, ty = tgt
        dx = torus_delta(x, tx, self.n)   # go the short way around the seam
        dy = torus_delta(y, ty, self.n)
        step_x = (int(np.sign(dx)), 0)
        step_y = (0, int(np.sign(dy)))
        if abs(dx) >= abs(dy):
            prefs = [s for s in (step_x, step_y) if s != (0, 0)]
        else:
            prefs = [s for s in (step_y, step_x) if s != (0, 0)]
        prefs += [d for d in DIR_ACTIONS if d not in prefs]
        for sx, sy in prefs:
            nx, ny = (x + sx) % self.n, (y + sy) % self.n
            if (self.memory[nx, ny] != CRATER
                    and (nx, ny) not in own_btiles):
                return (DIR_ACTIONS[(sx, sy)], 0, 0)
        return (A_NOOP, 0, 0)
