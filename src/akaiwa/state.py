"""Game state containers. Everything is plain-Python + numpy so state
serializes straight to replay JSON. Grids are indexed [x, y]."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .params import EnvParams, HABITAT


@dataclass
class Unit:
    uid: int
    team: int
    slot: int          # index into the team's fixed action-slot array
    x: int
    y: int
    hp: int
    ice: int = 0
    ore: int = 0

    @property
    def cargo(self) -> int:
        return self.ice + self.ore

    def to_dict(self) -> dict:
        return {"uid": self.uid, "team": self.team, "slot": self.slot,
                "x": self.x, "y": self.y, "hp": self.hp,
                "ice": self.ice, "ore": self.ore}


@dataclass
class Building:
    bid: int
    team: int
    slot: int
    btype: int         # HABITAT / SOLAR / GREENHOUSE / ATMO
    x: int             # anchor; habitats occupy the 2x2 block (x..x+1, y..y+1)
    y: int
    hp: int

    def tiles(self) -> list[tuple[int, int]]:
        if self.btype == HABITAT:
            return [(self.x + dx, self.y + dy) for dx in (0, 1) for dy in (0, 1)]
        return [(self.x, self.y)]

    def to_dict(self) -> dict:
        return {"bid": self.bid, "team": self.team, "slot": self.slot,
                "btype": self.btype, "x": self.x, "y": self.y, "hp": self.hp}


@dataclass
class TeamState:
    team: int
    energy: int
    water: int
    metal: int
    raw_ice: int = 0
    raw_ore: int = 0
    tp: int = 0
    stage: int = 1
    alive: bool = True

    def to_dict(self) -> dict:
        return {"team": self.team, "energy": self.energy, "water": self.water,
                "metal": self.metal, "raw_ice": self.raw_ice,
                "raw_ore": self.raw_ore, "tp": self.tp, "stage": self.stage,
                "alive": self.alive}


@dataclass
class GameState:
    params: EnvParams
    terrain: np.ndarray                      # int8 (size, size), PLAIN..DUST
    step: int = 0
    units: dict[int, Unit] = field(default_factory=dict)          # by uid
    buildings: dict[int, Building] = field(default_factory=dict)  # by bid
    teams: list[TeamState] = field(default_factory=list)
    next_uid: int = 0
    next_bid: int = 0
    storm_until: int = -1
    next_storm: int = 0
    winner: int | None = None
    done: bool = False
    end_reason: str | None = None  # "domination" | "timeout"; not serialized

    # fixed-slot indices, shape (num_teams, max_units) / (num_teams, max_buildings),
    # holding uid/bid or -1 - this is what keeps agent action indexing stable
    unit_slots: np.ndarray | None = None
    building_slots: np.ndarray | None = None

    def storm_active(self) -> bool:
        return self.step < self.storm_until

    def team_units(self, team: int) -> list[Unit]:
        return [u for u in self.units.values() if u.team == team]

    def team_buildings(self, team: int, btype: int | None = None) -> list[Building]:
        return [b for b in self.buildings.values()
                if b.team == team and (btype is None or b.btype == btype)]

    def building_tile_map(self) -> dict[tuple[int, int], Building]:
        out: dict[tuple[int, int], Building] = {}
        for b in self.buildings.values():
            for t in b.tiles():
                out[t] = b
        return out

    def to_dict(self) -> dict:
        """Full state snapshot for replays (terrain stored once at step 0)."""
        return {
            "step": self.step,
            "storm_active": self.storm_active(),
            "units": [u.to_dict() for u in self.units.values()],
            "buildings": [b.to_dict() for b in self.buildings.values()],
            "teams": [t.to_dict() for t in self.teams],
            "winner": self.winner,
            "done": self.done,
        }
