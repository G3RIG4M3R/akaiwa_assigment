"""Project Akaiwa environment.

A PettingZoo-ParallelEnv-style multi-agent environment (2-4 teams). The core
engine depends only on numpy; PettingZoo is an optional base class so the same
object plugs into MARL tooling when available.

Per-step resolution order (docs/SPEC.md):
  1. beams  2. movement+collisions  3. mine/transfer/build/spawn
  4. refine/energy/TP/stage  5. storms  6. victory  7. observations

The map is a torus: movement, vision, and beams wrap at the edges.
Buildings are the exception - they cannot straddle the seam.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from . import params as P
from .mapgen import generate_map, rotk, SPAWN_BASE
from .params import (
    EnvParams, sample_params, revealed_dict,
    PLAIN, ICE, ORE, CRATER, DUST,
    HABITAT, SOLAR, GREENHOUSE, ATMO,
    A_NOOP, A_MINE, A_TRANSFER, A_BEAM, MOVE_DELTAS, BUILD_ACTION_TYPE,
)
from .state import GameState, Unit, Building, TeamState

try:  # optional
    from pettingzoo import ParallelEnv as _PZBase
except ImportError:  # pragma: no cover
    _PZBase = object

BUILDING_HP = {HABITAT: "hp_habitat", SOLAR: "hp_solar",
               GREENHOUSE: "hp_greenhouse", ATMO: "hp_atmo"}
BUILDING_COST = {  # (metal, water)
    SOLAR: ("cost_solar_metal", None),
    GREENHOUSE: ("cost_greenhouse_metal", "cost_greenhouse_water"),
    HABITAT: ("cost_habitat_metal", "cost_habitat_water"),
    ATMO: ("cost_atmo_metal", "cost_atmo_water"),
}
BUILDING_MIN_STAGE = {SOLAR: 1, GREENHOUSE: 2, HABITAT: 2, ATMO: 3}
ROVER_OFFSETS = [(-1, 0), (0, -1)]  # starting rovers, relative to quadrant-0 anchor


class AkaiwaEnv(_PZBase):
    metadata = {"name": "akaiwa_v0", "render_modes": []}

    def __init__(self, num_teams: int = 2, fog: bool = True,
                 params: EnvParams | None = None, seed: int | None = None):
        assert 2 <= num_teams <= 4
        self.num_teams = num_teams
        self.fog = fog
        self._fixed_params = params
        self._seed = seed
        self.possible_agents = [f"player_{i}" for i in range(num_teams)]
        self.agents: list[str] = []
        self.state: GameState | None = None
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ reset

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self._fixed_params is not None:
            # copy: never mutate the caller's params object
            params = dataclasses.replace(self._fixed_params,
                                         num_teams=self.num_teams)
        else:
            params = sample_params(self.rng, self.num_teams)
        n = params.map_size
        terrain, anchors = generate_map(self.rng, n, self.num_teams)

        st = GameState(params=params, terrain=terrain)
        st.unit_slots = np.full((self.num_teams, params.max_units), -1, dtype=np.int32)
        st.building_slots = np.full((self.num_teams, params.max_buildings), -1, dtype=np.int32)
        st.teams = [TeamState(team=t, energy=params.start_energy,
                              water=params.start_water, metal=params.start_metal)
                    for t in range(self.num_teams)]
        st.next_storm = params.storm_period

        for t, (ax, ay) in enumerate(anchors):
            self._add_building(st, t, HABITAT, ax, ay)
            for ox, oy in ROVER_OFFSETS:
                x, y = rotk(SPAWN_BASE + ox, SPAWN_BASE + oy, n, t)
                self._add_unit(st, t, x, y)

        self.state = st
        self.agents = list(self.possible_agents)
        obs = self._observations()
        infos = {a: {"revealed_params": revealed_dict(params)} for a in self.agents}
        return obs, infos

    # ------------------------------------------------------------------- step

    def step(self, actions: dict):
        st = self.state
        assert st is not None and not st.done, "call reset() first"
        p = st.params
        unit_acts, spawn_acts = self._coerce_actions(actions)

        # spawn commands are only honored for buildings that existed when the
        # agent issued them, not for same-step slot reuse by a new building
        bid_snapshot = st.next_bid
        self._resolve_beams(unit_acts)
        self._resolve_movement(unit_acts)
        self._resolve_work(unit_acts, spawn_acts, bid_snapshot)
        self._resolve_economy()
        self._update_storm()
        st.step += 1
        ranks = self._check_victory()

        obs = self._observations()
        rewards = {a: 0.0 for a in self.agents}
        infos: dict = {a: {} for a in self.agents}
        if st.done:
            for a in self.agents:
                t = self._team_of(a)
                rank = ranks.index(t)
                rewards[a] = 1.0 - rank / (self.num_teams - 1)
                infos[a]["ranks"] = ranks
                infos[a]["winner"] = st.winner
        # gym semantics: domination is a true terminal state; hitting the
        # step limit is truncation (even if both happen on the same step)
        terminated = st.done and st.end_reason == "domination"
        truncated = st.done and not terminated
        terminations = {a: terminated for a in self.agents}
        truncations = {a: truncated for a in self.agents}
        if st.done:
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    # ------------------------------------------------------------ action prep

    def _team_of(self, agent: str) -> int:
        return int(agent.split("_")[1])

    def _coerce_actions(self, actions: dict) -> tuple[np.ndarray, np.ndarray]:
        """Malformed input is an agent's problem, never the match's: anything
        that does not coerce cleanly is treated as noop for that agent."""
        p = self.state.params
        unit_acts = np.zeros((self.num_teams, p.max_units, 3), dtype=np.int64)
        spawn_acts = np.zeros((self.num_teams, p.max_buildings), dtype=np.int64)
        for agent, act in (actions or {}).items():
            if agent not in self.possible_agents or not isinstance(act, dict):
                continue
            t = self._team_of(agent)
            try:
                ua = np.asarray(act.get("units", ()),
                                dtype=np.int64).reshape(-1, 3)[: p.max_units]
                unit_acts[t, : len(ua)] = ua
            except (ValueError, TypeError, OverflowError):
                pass
            try:
                sa = np.asarray(act.get("spawn", ()),
                                dtype=np.int64).reshape(-1)[: p.max_buildings]
                spawn_acts[t, : len(sa)] = sa
            except (ValueError, TypeError, OverflowError):
                pass
        return unit_acts, spawn_acts

    def _slot_action(self, unit_acts: np.ndarray, u: Unit) -> np.ndarray:
        return unit_acts[u.team, u.slot]

    # ---------------------------------------------------------------- 1 beams

    def _resolve_beams(self, unit_acts: np.ndarray):
        st, p = self.state, self.state.params
        n = p.map_size
        # tile -> {firing team -> summed base damage (x100)}; a team's own
        # beams never hurt its own units or buildings (no friendly fire)
        damage: dict[tuple[int, int], dict[int, int]] = {}
        for u in sorted(st.units.values(), key=lambda u: u.uid):
            atype, dx, dy = self._slot_action(unit_acts, u)
            if atype != A_BEAM:
                continue
            team = st.teams[u.team]
            if max(abs(dx), abs(dy)) > p.beam_range or team.energy < p.beam_cost:
                continue
            team.energy -= p.beam_cost
            tx, ty = (u.x + int(dx)) % n, (u.y + int(dy)) % n
            for ax in (-1, 0, 1):
                for ay in (-1, 0, 1):
                    x, y = (tx + ax) % n, (ty + ay) % n
                    frac = 1.0 if (ax, ay) == (0, 0) else p.beam_dropoff
                    bucket = damage.setdefault((x, y), {})
                    bucket[u.team] = bucket.get(u.team, 0) + int(frac * 100)
        if not damage:
            return

        def foreign(tile: tuple[int, int], team: int) -> int:
            return sum(v for t, v in damage.get(tile, {}).items() if t != team)

        for u in list(st.units.values()):
            d = foreign((u.x, u.y), u.team)
            u.hp -= (d * p.beam_unit_damage) // 100
            if u.hp <= 0:
                self._remove_unit(u)
        for b in list(st.buildings.values()):
            d = max(foreign(t, b.team) for t in b.tiles())
            b.hp -= (d * p.beam_building_damage) // 100
            if b.hp <= 0:
                self._remove_building(b)
        self._check_eliminations()

    # ------------------------------------------------------------- 2 movement

    def _passable(self, x: int, y: int, team: int,
                  btiles: dict[tuple[int, int], Building]) -> bool:
        """x, y must already be wrapped into bounds by the caller."""
        if self.state.terrain[x, y] == CRATER:
            return False
        b = btiles.get((x, y))
        return b is None or (b.team == team and b.btype == HABITAT)

    def _is_own_habitat_tile(self, x: int, y: int, team: int,
                             btiles: dict[tuple[int, int], Building]) -> bool:
        b = btiles.get((x, y))
        return b is not None and b.team == team and b.btype == HABITAT

    def _resolve_movement(self, unit_acts: np.ndarray):
        st, p = self.state, self.state.params
        btiles = st.building_tile_map()
        units = sorted(st.units.values(), key=lambda u: u.uid)
        # energy priority rotates each step so no rover permanently outranks
        # its teammates when the pool is short (collision ties stay uid-based)
        if units:
            k = st.step % len(units)
            budget_order = units[k:] + units[:k]
        else:
            budget_order = units
        target: dict[int, tuple[int, int]] = {}
        moving: dict[int, bool] = {}
        reserved = [0] * self.num_teams  # per-team energy budget
        for u in budget_order:
            atype, _, _ = self._slot_action(unit_acts, u)
            tgt = None
            if int(atype) in MOVE_DELTAS:
                dx, dy = MOVE_DELTAS[int(atype)]
                x, y = (u.x + dx) % p.map_size, (u.y + dy) % p.map_size
                cost = p.move_cost * (2 if st.terrain[u.x, u.y] == DUST else 1)
                if (self._passable(x, y, u.team, btiles)
                        and st.teams[u.team].energy - reserved[u.team] >= cost):
                    tgt = (x, y)
                    reserved[u.team] += cost
            target[u.uid] = tgt or (u.x, u.y)
            moving[u.uid] = tgt is not None

        # Fixpoint cancellation: same-target conflicts, blocked-by-stationary,
        # and cross-team swaps (enemies cannot phase through each other; own
        # units may still swap, matching simultaneous-move semantics).
        changed = True
        while changed:
            changed = False
            pos_of = {u.uid: (u.x, u.y) for u in units}
            movers_by_target = {target[u.uid]: u for u in units if moving[u.uid]}
            for u in units:
                if not moving[u.uid]:
                    continue
                other = movers_by_target.get(pos_of[u.uid])
                if (other is not None and other.uid != u.uid
                        and other.team != u.team
                        and target[u.uid] == pos_of[other.uid]):
                    for m in (u, other):
                        moving[m.uid], target[m.uid] = False, (m.x, m.y)
                    changed = True
            by_tile: dict[tuple[int, int], list[Unit]] = {}
            for u in units:
                if moving[u.uid]:
                    by_tile.setdefault(target[u.uid], []).append(u)
            stationary = {(u.x, u.y): u for u in units if not moving[u.uid]}
            for tile, movers in by_tile.items():
                own_hab_all = all(
                    self._is_own_habitat_tile(*tile, m.team, btiles) for m in movers)
                blocker = stationary.get(tile)
                if blocker is not None and not (
                        own_hab_all and blocker.team == movers[0].team):
                    for m in movers:
                        moving[m.uid], target[m.uid] = False, (m.x, m.y)
                    changed = True
                elif len(movers) > 1 and not own_hab_all:
                    teams = {m.team for m in movers}
                    losers = (movers if len(teams) > 1
                              else sorted(movers, key=lambda m: m.uid)[1:])
                    for m in losers:
                        moving[m.uid], target[m.uid] = False, (m.x, m.y)
                    changed = True

        for u in units:
            if moving[u.uid]:
                cost = p.move_cost * (2 if st.terrain[u.x, u.y] == DUST else 1)
                st.teams[u.team].energy -= cost
                u.x, u.y = target[u.uid]

    # ----------------------------------------------- 3 mine / transfer / build

    def _resolve_work(self, unit_acts: np.ndarray, spawn_acts: np.ndarray,
                      bid_snapshot: int | None = None):
        st, p = self.state, self.state.params
        btiles = st.building_tile_map()
        for u in sorted(st.units.values(), key=lambda u: u.uid):
            atype, dx, dy = (int(v) for v in self._slot_action(unit_acts, u))
            team = st.teams[u.team]
            if atype == A_MINE:
                tile = st.terrain[u.x, u.y]
                room = p.rover_cargo - u.cargo
                if tile == ICE:
                    u.ice += min(p.ice_per_mine, room)
                elif tile == ORE:
                    u.ore += min(p.ore_per_mine, room)
            elif atype == A_TRANSFER:
                n = p.map_size
                near_hab = any(
                    self._is_own_habitat_tile((u.x + ax) % n, (u.y + ay) % n,
                                              u.team, btiles)
                    for ax in (-1, 0, 1) for ay in (-1, 0, 1))
                if near_hab:
                    team.raw_ice += u.ice
                    team.raw_ore += u.ore
                    u.ice = u.ore = 0
            elif atype in BUILD_ACTION_TYPE:
                btype = BUILD_ACTION_TYPE[atype]
                if self._try_build(u, btype, dx, dy, btiles):
                    btiles = st.building_tile_map()

        occupied = {(u.x, u.y) for u in st.units.values()}
        for t in range(self.num_teams):
            for slot in range(p.max_buildings):
                if not spawn_acts[t, slot]:
                    continue
                bid = int(st.building_slots[t, slot])
                b = st.buildings.get(bid)
                team = st.teams[t]
                if b is not None and bid_snapshot is not None \
                        and b.bid >= bid_snapshot:
                    continue  # slot reused by a building created this step
                if (b is None or b.btype != HABITAT or not team.alive
                        or team.metal < p.cost_rover_metal
                        or len(st.team_units(t)) >= p.max_units):
                    continue
                free = [tile for tile in b.tiles() if tile not in occupied]
                if not free:
                    continue
                team.metal -= p.cost_rover_metal
                nu = self._add_unit(st, t, *free[0])
                if nu is not None:
                    occupied.add((nu.x, nu.y))

    def _try_build(self, u: Unit, btype: int, dx: int, dy: int,
                   btiles: dict[tuple[int, int], Building]) -> bool:
        st, p = self.state, self.state.params
        team = st.teams[u.team]
        if team.stage < BUILDING_MIN_STAGE[btype]:
            return False
        if max(abs(dx), abs(dy)) != 1:
            return False
        metal_key, water_key = BUILDING_COST[btype]
        metal = getattr(p, metal_key)
        water = getattr(p, water_key) if water_key else 0
        if team.metal < metal or team.water < water:
            return False
        ax, ay = (u.x + dx) % p.map_size, (u.y + dy) % p.map_size
        # buildings cannot straddle the torus seam: span tiles stay unwrapped
        span = [(0, 0), (1, 0), (0, 1), (1, 1)] if btype == HABITAT else [(0, 0)]
        occupied = {(o.x, o.y) for o in st.units.values()}
        for ox, oy in span:
            x, y = ax + ox, ay + oy
            if (not self._in_bounds(x, y) or st.terrain[x, y] != PLAIN
                    or (x, y) in btiles or (x, y) in occupied):
                return False
        if self._add_building(st, u.team, btype, ax, ay) is None:
            return False
        team.metal -= metal
        team.water -= water
        return True

    # ------------------------------------------------------------- 4 economy

    def _resolve_economy(self):
        st, p = self.state, self.state.params
        day = p.is_day(st.step)
        for team in st.teams:
            if not team.alive:
                continue
            team.water += team.raw_ice // p.refine_ice_per_water
            team.raw_ice %= p.refine_ice_per_water
            team.metal += team.raw_ore // p.refine_ore_per_metal
            team.raw_ore %= p.refine_ore_per_metal

            gain = p.habitat_energy * len(st.team_buildings(team.team, HABITAT))
            if day and not st.storm_active():
                gain += p.solar_efficiency * len(st.team_buildings(team.team, SOLAR))
            team.energy = min(p.energy_cap, team.energy + gain)

            team.tp += (p.tp_per_habitat * len(st.team_buildings(team.team, HABITAT))
                        + p.tp_per_greenhouse * len(st.team_buildings(team.team, GREENHOUSE))
                        + p.tp_per_atmo * len(st.team_buildings(team.team, ATMO)))
            if team.stage < 3 and team.tp >= p.stage3_tp:
                team.stage = 3
            elif team.stage < 2 and team.tp >= p.stage2_tp:
                team.stage = 2

    # --------------------------------------------------------------- 5 storms

    def _update_storm(self):
        st, p = self.state, self.state.params
        if st.step >= st.next_storm:
            # +1 because st.step increments right after this phase: agents
            # must observe exactly storm_duration storm-active steps (the
            # parameter is revealed, so the world has to match it)
            st.storm_until = st.step + p.storm_duration + 1
            st.next_storm += p.storm_period

    # -------------------------------------------------------------- 6 victory

    def _check_eliminations(self):
        st = self.state
        for team in st.teams:
            if team.alive and not st.team_buildings(team.team, HABITAT):
                team.alive = False
                for u in list(st.units.values()):
                    if u.team == team.team:
                        self._remove_unit(u)
                for b in list(st.buildings.values()):
                    if b.team == team.team:
                        self._remove_building(b)

    def _check_victory(self) -> list[int]:
        """Matches run the full max_steps unless a team is wiped out
        (domination). At the step limit the better colony wins - stage, then
        terraform points, then stored resources: colonization victory."""
        st, p = self.state, self.state.params
        alive = [t for t in st.teams if t.alive]
        if len(alive) <= 1:
            st.winner = alive[0].team if alive else None
            st.done = True
            st.end_reason = "domination"
        elif st.step >= p.max_steps:
            st.done = True
            st.end_reason = "timeout"
        if not st.done:
            return []
        ranks = self._rank_teams()
        if st.winner is None and len(alive) > 0:
            st.winner = ranks[0]
        return ranks

    def _rank_teams(self) -> list[int]:
        """Timeout ranking: alive, stage, TP, stored resources, random."""
        st = self.state
        tiebreak = self.rng.permutation(self.num_teams)
        def key(t: TeamState):
            res = t.water + t.metal + t.energy + t.raw_ice + t.raw_ore
            return (t.alive, t.stage, t.tp, res, tiebreak[t.team])
        ordered = sorted(st.teams, key=key, reverse=True)
        if st.winner is not None:  # explicit winner always ranks first
            ordered.sort(key=lambda t: t.team != st.winner)
        return [t.team for t in ordered]

    # --------------------------------------------------------- 7 observations

    def _vision(self, team: int) -> np.ndarray:
        st, p = self.state, self.state.params
        n = p.map_size
        power = np.zeros((n, n), dtype=np.int32)
        sources = [(u.x, u.y) for u in st.team_units(team)]
        for b in st.team_buildings(team):
            sources += b.tiles()
        r = p.sensor_range
        offsets = np.arange(-r, r + 1)
        kernel = 1 + r - np.maximum(np.abs(offsets)[:, None],
                                    np.abs(offsets)[None, :])
        for sx, sy in sources:
            xs = (offsets + sx) % n   # vision wraps around the torus
            ys = (offsets + sy) % n
            power[np.ix_(xs, ys)] += kernel
            power[sx, sy] += 10  # own tile always visible
        power[st.terrain == DUST] -= p.dust_vision_reduction
        if st.storm_active():
            power -= p.dust_vision_reduction
        return power > 0

    def _observations(self) -> dict:
        st, p = self.state, self.state.params
        n, nt = p.map_size, self.num_teams
        obs = {}
        for agent in (self.agents or self.possible_agents):
            me = self._team_of(agent)
            mask = self._vision(me) if self.fog else np.ones((n, n), dtype=bool)
            terrain = np.where(mask, st.terrain, -1).astype(np.int8)

            upos = np.full((nt, p.max_units, 2), -1, dtype=np.int16)
            ustat = np.full((nt, p.max_units, 3), -1, dtype=np.int16)  # hp, ice, ore
            umask = np.zeros((nt, p.max_units), dtype=bool)
            for u in st.units.values():
                if u.team != me and not mask[u.x, u.y]:
                    continue
                upos[u.team, u.slot] = (u.x, u.y)
                ustat[u.team, u.slot] = (u.hp, u.ice, u.ore)
                umask[u.team, u.slot] = True

            bpos = np.full((nt, p.max_buildings, 2), -1, dtype=np.int16)
            bstat = np.full((nt, p.max_buildings, 2), -1, dtype=np.int16)  # type, hp
            bmask = np.zeros((nt, p.max_buildings), dtype=bool)
            for b in st.buildings.values():
                if b.team != me and not any(mask[x, y] for x, y in b.tiles()):
                    continue
                bpos[b.team, b.slot] = (b.x, b.y)
                bstat[b.team, b.slot] = (b.btype, b.hp)
                bmask[b.team, b.slot] = True

            my = st.teams[me]
            obs[agent] = {
                "step": st.step,
                "is_day": p.is_day(st.step),
                "storm": st.storm_active(),
                "terrain": terrain,
                "sensor_mask": mask,
                "units_pos": upos, "units_stat": ustat, "units_mask": umask,
                "buildings_pos": bpos, "buildings_stat": bstat, "buildings_mask": bmask,
                "teams_tp": np.array([t.tp for t in st.teams], dtype=np.int32),
                "teams_stage": np.array([t.stage for t in st.teams], dtype=np.int8),
                "teams_alive": np.array([t.alive for t in st.teams], dtype=bool),
                "my_energy": my.energy, "my_water": my.water, "my_metal": my.metal,
                "my_raw_ice": my.raw_ice, "my_raw_ore": my.raw_ore,
            }
        return obs

    # -------------------------------------------------------------- mutation

    def _in_bounds(self, x: int, y: int) -> bool:
        n = self.state.params.map_size
        return 0 <= x < n and 0 <= y < n

    def _free_slot(self, slots: np.ndarray) -> int:
        free = np.flatnonzero(slots < 0)
        return int(free[0]) if len(free) else -1

    def _add_unit(self, st: GameState, team: int, x: int, y: int) -> Unit | None:
        slot = self._free_slot(st.unit_slots[team])
        if slot < 0:
            return None
        u = Unit(uid=st.next_uid, team=team, slot=slot, x=x, y=y,
                 hp=st.params.rover_hp)
        st.next_uid += 1
        st.units[u.uid] = u
        st.unit_slots[team, slot] = u.uid
        return u

    def _add_building(self, st: GameState, team: int, btype: int,
                      x: int, y: int) -> Building | None:
        slot = self._free_slot(st.building_slots[team])
        if slot < 0:
            return None
        hp = getattr(st.params, BUILDING_HP[btype])
        b = Building(bid=st.next_bid, team=team, slot=slot, btype=btype,
                     x=x, y=y, hp=hp)
        st.next_bid += 1
        st.buildings[b.bid] = b
        st.building_slots[team, slot] = b.bid
        return b

    def _remove_unit(self, u: Unit):
        st = self.state
        st.units.pop(u.uid, None)
        st.unit_slots[u.team, u.slot] = -1

    def _remove_building(self, b: Building):
        st = self.state
        st.buildings.pop(b.bid, None)
        st.building_slots[b.team, b.slot] = -1
