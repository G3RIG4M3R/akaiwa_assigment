"""Resolve chosen macros into a joint engine action and transition diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from akaiwa.params import A_MINE, A_TRANSFER, BUILD_ACTION_TYPE, MOVE_DELTAS

from .obs import Observation, building_tiles
from .planner import Tile, TurnPlan


@dataclass(frozen=True)
class Rejection:
    slot: int
    macro: int
    reason: str


@dataclass(frozen=True)
class ResolvedActions:
    units: np.ndarray
    spawn: np.ndarray
    rejections: tuple[Rejection, ...]

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"units": self.units, "spawn": self.spawn}


def resolve_actions(plan: TurnPlan, choices: np.ndarray, *, spawn_target: int = 6,
                    metal_buffer: int = 10) -> ResolvedActions:
    """Resolve moves, reserve construction, then request at most one spawn."""
    obs = plan.observation
    choices = np.asarray(choices)
    num_slots = len(plan.candidates)
    if choices.shape != (num_slots,) or choices.dtype.kind not in "iu":
        raise ValueError(f"Expected one integer macro choice for each of {num_slots} rover slots")
    if spawn_target < 0 or metal_buffer < 0:
        raise ValueError("Spawn target and metal buffer must be nonnegative")

    units = np.zeros((num_slots, 3), dtype=np.int64)
    spawn = np.zeros(obs.buildings_mask.shape[1], dtype=np.int64)
    rejections = []
    slots = np.flatnonzero(obs.units_mask[0]).tolist()
    offset = obs.step % max(1, len(slots))
    slots = slots[offset:] + slots[:offset]
    reserved_moves: set[Tile] = set()
    construction = []
    for slot in slots:
        macro = int(choices[slot])
        row = plan.candidates[slot]
        candidate = row[macro] if 0 <= macro < len(row) else None
        if candidate is None:
            rejections.append(Rejection(slot, macro, "unavailable"))
        elif candidate.moves:
            for move in candidate.moves:
                if move.destination not in reserved_moves or move.destination in plan.habitat_tiles:
                    units[slot] = move.action
                    reserved_moves.add(move.destination)
                    break
            else:
                rejections.append(Rejection(slot, macro, "move destination reserved"))
        elif candidate.footprint:
            construction.append((slot, macro, candidate))
        else:
            units[slot] = candidate.action

    metal, water = obs.my_metal, obs.my_water
    free_buildings = int((~obs.buildings_mask[0]).sum())
    reserved_buildings: set[Tile] = set()
    for slot, macro, candidate in construction:
        footprint = candidate.footprint
        if not reserved_moves.isdisjoint(footprint) or not reserved_buildings.isdisjoint(footprint):
            rejections.append(Rejection(slot, macro, "construction footprint reserved"))
        elif not free_buildings or metal < candidate.metal or water < candidate.water:
            rejections.append(Rejection(slot, macro, "construction slots or resources reserved"))
        else:
            free_buildings -= 1
            metal -= candidate.metal
            water -= candidate.water
            reserved_buildings.update(footprint)
            units[slot] = candidate.action

    # Starting occupants may fail to move due to hidden energy costs or rivals.
    # Require an unoccupied cell even if every requested move were canceled.
    if len(slots) < min(spawn_target, num_slots) and metal >= plan.rover_metal_cost + metal_buffer:
        for slot, tiles in plan.habitats:
            if any(tile not in plan.occupied and tile not in reserved_moves for tile in tiles):
                spawn[slot] = 1
                break
    return ResolvedActions(units, spawn, tuple(rejections))


@dataclass(frozen=True)
class ActionEvidence:
    issued: dict[str, int]
    observed: dict[str, int]
    unconfirmed_moves: tuple[int, ...]


def observe_actions(before: Observation, act: ResolvedActions, after: Observation) -> ActionEvidence:
    """Count issued and confirmed actions from two consecutive public observations."""
    if before.seat != after.seat or before.step + 1 != after.step:
        raise ValueError("Action evidence requires consecutive observations from the same seat")

    categories = ("move", "mine", "transfer", "build", "spawn")
    issued = dict.fromkeys(categories, 0)
    observed = dict.fromkeys(categories, 0)
    failed_moves = []
    size = before.terrain.shape[0]
    new_buildings = {
        (*map(int, after.buildings_pos[0, slot]), int(after.buildings_stat[0, slot, 0]))
        for slot in np.flatnonzero(after.buildings_mask[0])
        if (not before.buildings_mask[0, slot]
            or not np.array_equal(before.buildings_pos[0, slot], after.buildings_pos[0, slot])
            or before.buildings_stat[0, slot, 0] != after.buildings_stat[0, slot, 0])
    }
    spawn_tiles = {
        tile for slot in np.flatnonzero(act.spawn)
        for tile in building_tiles(*map(int, before.buildings_pos[0, slot]),
                                   int(before.buildings_stat[0, slot, 0]))
    }
    for slot in np.flatnonzero(act.units[:, 0]):
        code, dx, dy = act.units[slot]
        x, y = before.units_pos[0, slot]
        position = tuple(after.units_pos[0, slot])
        alive = after.units_mask[0, slot]
        cargo_before = before.units_stat[0, slot, 1:].sum()
        cargo_after = after.units_stat[0, slot, 1:].sum()
        if code in MOVE_DELTAS:
            kind = "move"
            mx, my = MOVE_DELTAS[code]
            target = ((x + mx) % size, (y + my) % size)
            confirmed = alive and position == target and cargo_after == cargo_before
            # A destroyed rover can share a slot with a same-turn spawn.
            confirmed &= not (target in spawn_tiles and cargo_after == 0)
            if not confirmed:
                failed_moves.append(int(slot))
        elif code == A_MINE:
            kind = "mine"
            confirmed = alive and position == (x, y) and cargo_after > cargo_before
        elif code == A_TRANSFER:
            kind = "transfer"
            confirmed = (alive and position == (x, y) and cargo_after == 0 < cargo_before
                         and position not in spawn_tiles)
        else:
            kind = "build"
            confirmed = ((x + dx) % size, (y + dy) % size, BUILD_ACTION_TYPE[code]) in new_buildings
        issued[kind] += 1
        observed[kind] += int(confirmed)

    issued["spawn"] = int(np.count_nonzero(act.spawn))
    observed["spawn"] = sum(
        tuple(after.units_pos[0, slot]) in spawn_tiles
        for slot in np.flatnonzero(after.units_mask[0] & ~before.units_mask[0])
    )
    return ActionEvidence(issued, observed, tuple(failed_moves))
