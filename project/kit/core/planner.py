"""Generate one deterministic candidate per economic macro and rover."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache

import numpy as np

from akaiwa.env import BUILDING_COST, BUILDING_MIN_STAGE
from akaiwa.params import (
    A_BUILD_ATMO, A_BUILD_GREENHOUSE, A_BUILD_HABITAT, A_BUILD_SOLAR,
    A_MINE, A_NOOP, A_TRANSFER, BUILD_ACTION_TYPE, CRATER, HABITAT,
    ICE, MOVE_DELTAS, ORE, PLAIN,
)

from .obs import EncodedObservation, Observation, building_tiles

ACTION_SCHEMA_VERSION = 1
Tile = tuple[int, int]
Primitive = tuple[int, int, int]
OFFSETS = tuple((x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y)
CARDINAL = tuple(MOVE_DELTAS.items())


class Macro(IntEnum):
    IDLE = 0
    ORE = 1
    ICE = 2
    DELIVER = 3
    SOLAR = 4
    GREENHOUSE = 5
    HABITAT = 6
    ATMO = 7
    EXPLORE = 8


BUILD_MACROS = {
    Macro.SOLAR: A_BUILD_SOLAR, Macro.GREENHOUSE: A_BUILD_GREENHOUSE,
    Macro.HABITAT: A_BUILD_HABITAT, Macro.ATMO: A_BUILD_ATMO,
}


@dataclass(frozen=True)
class Move:
    action: Primitive
    destination: Tile


@dataclass(frozen=True)
class Candidate:
    action: Primitive
    target: Tile
    distance: int
    # When moving, the first entry matches action. Further entries are
    # equally short first steps for the same selected macro.
    moves: tuple[Move, ...] = ()
    footprint: tuple[Tile, ...] = ()
    metal: int = 0
    water: int = 0


@dataclass(frozen=True)
class TurnPlan:
    observation: Observation
    candidates: tuple[tuple[Candidate | None, ...], ...]
    mask: np.ndarray
    features: np.ndarray
    occupied: frozenset[Tile]
    habitat_tiles: frozenset[Tile]
    habitats: tuple[tuple[int, tuple[Tile, ...]], ...]
    rover_metal_cost: int


@dataclass(frozen=True)
class _Goal:
    target: Tile
    action: Primitive
    footprint: tuple[Tile, ...] = ()
    explore_moves: tuple[Move, ...] = ()


@lru_cache(maxsize=4)
def _neighbors(size: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(((x + dx) % size) * size + (y + dy) % size for _, (dx, dy) in CARDINAL)
        for x in range(size) for y in range(size)
    )


class _Routes:
    """Shared reverse BFS with deterministic goal and first-step ordering."""

    def __init__(self, goals: dict[int, _Goal], travel: list[bool], size: int):
        self.size = size
        self.goals = goals
        self.neighbors = _neighbors(size)
        self.distances = [-1] * (size * size)
        self.ranks = [-1] * (size * size)
        self.ordered_goals = sorted(
            goals.items(), key=lambda item: (item[1].target, item[1].action[1:], item[0])
        )
        queue: deque[int] = deque()
        for rank, (cell, _) in enumerate(self.ordered_goals):
            if travel[cell]:
                queue.append(cell)
                self.distances[cell] = 0
                self.ranks[cell] = rank
        while queue:
            cell = queue.popleft()
            next_distance = self.distances[cell] + 1
            for neighbor in self.neighbors[cell]:
                if self.distances[neighbor] == -1 and travel[neighbor]:
                    self.distances[neighbor] = next_distance
                    self.ranks[neighbor] = self.ranks[cell]
                    queue.append(neighbor)

    def candidate(self, position: Tile, *, metal: int = 0, water: int = 0,
                  build_code: int | None = None) -> Candidate | None:
        x, y = position
        cell = x * self.size + y
        goal = self.goals.get(cell)
        if goal is not None:
            action = goal.action if build_code is None else (build_code, *goal.action[1:])
            return Candidate(action, goal.target, int(bool(goal.explore_moves)),
                             goal.explore_moves, goal.footprint, metal, water)

        steps = sorted(
            (self.distances[next_cell] + 1, self.ranks[next_cell], direction, next_cell)
            for direction, next_cell in enumerate(self.neighbors[cell])
            if self.distances[next_cell] >= 0
        )
        if not steps:
            return None
        distance, rank, _, _ = steps[0]
        goal = self.ordered_goals[rank][1]
        moves = tuple(
            Move((CARDINAL[direction][0], 0, 0), divmod(next_cell, self.size))
            for cost, _, direction, next_cell in steps if cost == distance
        )
        distance += int(bool(goal.explore_moves))
        return Candidate(moves[0].action, goal.target, distance, moves,
                         goal.footprint, metal, water)


def _build_goals(obs: Observation, blocked: np.ndarray, occupied: np.ndarray,
                 walkable: np.ndarray, code: int, size: int) -> dict[int, _Goal]:
    btype = BUILD_ACTION_TYPE[code]
    sites = (obs.terrain == PLAIN) & ~blocked & ~occupied
    if btype == HABITAT:
        plain_single = sites
        sites = np.zeros_like(plain_single)
        sites[:-1, :-1] = (plain_single[:-1, :-1] & plain_single[:-1, 1:]
                           & plain_single[1:, :-1] & plain_single[1:, 1:])

    goals: dict[int, _Goal] = {}
    for flat_site in np.flatnonzero(sites):
        ax, ay = divmod(int(flat_site), size)
        footprint = building_tiles(ax, ay, btype)
        for dx, dy in OFFSETS:
            x, y = (ax - dx) % size, (ay - dy) % size
            cell = x * size + y
            if walkable[x, y] and (x, y) not in footprint and cell not in goals:
                goals[cell] = _Goal((ax, ay), (code, dx, dy), footprint)
    return goals


def _explore_goals(walkable: np.ndarray, unknown: np.ndarray, size: int) -> dict[int, _Goal]:
    # Only cells adjacent to unseen terrain can be exploration destinations.
    frontier = np.zeros_like(unknown)
    for _, (dx, dy) in CARDINAL:
        frontier |= np.roll(unknown, (-dx, -dy), axis=(0, 1))
    goals = {}
    unknown_flat = unknown.ravel().tolist()
    neighbors = _neighbors(size)
    for cell in np.flatnonzero(walkable & frontier):
        exits = sorted((target, direction) for direction, target in enumerate(neighbors[cell])
                       if unknown_flat[target])
        moves = tuple(Move((CARDINAL[direction][0], 0, 0), divmod(target, size))
                      for target, direction in exits)
        goals[int(cell)] = _Goal(moves[0].destination, moves[0].action, explore_moves=moves)
    return goals


class MacroPlanner:
    def __init__(self, revealed_params: dict):
        self._cargo = revealed_params["rover_cargo"]
        self._spawn_metal = revealed_params["cost_rover_metal"]
        self._build_costs = {
            kind: (revealed_params[metal], revealed_params[water] if water else 0)
            for kind, (metal, water) in BUILDING_COST.items()
        }

    def plan(self, frame: EncodedObservation) -> TurnPlan:
        obs = frame.observation
        size = obs.terrain.shape[0]
        own_units = np.zeros_like(obs.sensor_mask)
        rivals = np.zeros_like(own_units)
        own_units[tuple(obs.units_pos[0, frame.alive].T)] = True
        rivals[tuple(obs.units_pos[1:][obs.units_mask[1:]].T)] = True
        occupied = own_units | rivals
        buildings = np.zeros_like(occupied)
        own_habitat = np.zeros_like(occupied)
        habitats = []
        for team, slot in zip(*np.nonzero(obs.buildings_mask)):
            x, y = map(int, obs.buildings_pos[team, slot])
            btype = int(obs.buildings_stat[team, slot, 0])
            tiles = building_tiles(x, y, btype)
            for tile in tiles:
                buildings[tile] = True
            if team == 0 and btype == HABITAT:
                habitats.append((int(slot), tiles))
                for tile in tiles:
                    own_habitat[tile] = True

        # A rover outside its own habitat can start on an occupied cell.
        # Other rovers cannot plan through that cell on this turn.
        blocked = (buildings & ~own_habitat) | rivals
        known = frame.known_terrain
        walkable = (known >= 0) & (known != CRATER) & ~blocked
        travel = (walkable & (~own_units | own_habitat)).ravel().tolist()
        own_slots = np.flatnonzero(frame.alive)
        candidates: list[list[Candidate | None]] = [
            [Candidate((A_NOOP, 0, 0), tuple(position), 0)] + [None] * (len(Macro) - 1)
            for position in frame.positions.tolist()
        ]

        cargo = obs.units_stat[0, :, 1:].sum(axis=-1)
        collectors = own_slots[cargo[own_slots] < self._cargo]
        for macro, deposit in ((Macro.ORE, ORE), (Macro.ICE, ICE)):
            if len(collectors):
                targets = np.flatnonzero(walkable & (known == deposit) & (~own_units | obs.sensor_mask))
                goals = {int(i): _Goal(divmod(int(i), size), (A_MINE, 0, 0)) for i in targets}
                self._apply(candidates, macro, _Routes(goals, travel, size), collectors, frame)

        carriers = own_slots[cargo[own_slots] > 0]
        if len(carriers) and habitats:
            in_range = own_habitat.copy()
            for dx, dy in OFFSETS:
                in_range |= np.roll(own_habitat, (dx, dy), axis=(0, 1))
            goals = {int(i): _Goal(divmod(int(i), size), (A_TRANSFER, 0, 0))
                     for i in np.flatnonzero(walkable & in_range)}
            self._apply(candidates, Macro.DELIVER, _Routes(goals, travel, size), carriers, frame)

        if len(own_slots) and not obs.buildings_mask[0].all():
            build_routes: dict[bool, _Routes] = {}
            for macro, code in BUILD_MACROS.items():
                btype = BUILD_ACTION_TYPE[code]
                metal, water = self._build_costs[btype]
                if (obs.teams_stage[0] >= BUILDING_MIN_STAGE[btype]
                        and obs.my_metal >= metal and obs.my_water >= water):
                    is_habitat = btype == HABITAT
                    if is_habitat not in build_routes:
                        goals = _build_goals(obs, buildings, occupied, walkable, code, size)
                        build_routes[is_habitat] = _Routes(goals, travel, size)
                    self._apply(candidates, macro, build_routes[is_habitat], own_slots, frame,
                                metal=metal, water=water, build_code=code)

        if len(own_slots):
            goals = _explore_goals(walkable, (known < 0) & ~blocked & ~occupied, size)
            self._apply(candidates, Macro.EXPLORE, _Routes(goals, travel, size), own_slots, frame)

        rows = tuple(tuple(row) for row in candidates)
        mask = np.array([[candidate is not None for candidate in row] for row in rows])
        # Each macro has its own availability and normalized route cost.
        # Masked macros use a cost of zero with availability zero.
        max_route = size * size
        costs = np.array([[candidate.distance / max_route if candidate else 0 for candidate in row]
                          for row in rows], dtype=np.float32)
        features = np.stack((mask, costs), axis=-1).astype(np.float32)
        return TurnPlan(
            obs, rows, mask, features,
            frozenset(map(tuple, np.argwhere(occupied))),
            frozenset(map(tuple, np.argwhere(own_habitat))),
            tuple(habitats), self._spawn_metal,
        )

    @staticmethod
    def _apply(candidates: list[list[Candidate | None]], macro: Macro,
               routes: _Routes, slots: np.ndarray, frame: EncodedObservation, *,
               metal: int = 0, water: int = 0, build_code: int | None = None) -> None:
        if not routes.goals:
            return
        for slot in slots:
            position = tuple(map(int, frame.positions[slot]))
            candidates[slot][macro] = routes.candidate(
                position, metal=metal, water=water, build_code=build_code
            )
