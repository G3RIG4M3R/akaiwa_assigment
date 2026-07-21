"""Game parameters: fixed constants, hidden randomized parameters, and the
whitelist of parameters revealed to agents (Lux S3 pattern).

All numeric values are v0.1 placeholders pending self-play balancing — see
docs/SPEC.md "Balancing levers".
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

# Terrain codes
PLAIN, ICE, ORE, CRATER, DUST = 0, 1, 2, 3, 4

# Building type codes
HABITAT, SOLAR, GREENHOUSE, ATMO = 0, 1, 2, 3

# Unit action types (per-unit action vector is [type, dx, dy])
A_NOOP, A_NORTH, A_EAST, A_SOUTH, A_WEST = 0, 1, 2, 3, 4
A_MINE, A_TRANSFER, A_BEAM = 5, 6, 7
A_BUILD_SOLAR, A_BUILD_GREENHOUSE, A_BUILD_HABITAT, A_BUILD_ATMO = 8, 9, 10, 11
NUM_UNIT_ACTIONS = 12

MOVE_DELTAS = {A_NORTH: (0, -1), A_EAST: (1, 0), A_SOUTH: (0, 1), A_WEST: (-1, 0)}
BUILD_ACTION_TYPE = {
    A_BUILD_SOLAR: SOLAR,
    A_BUILD_GREENHOUSE: GREENHOUSE,
    A_BUILD_HABITAT: HABITAT,
    A_BUILD_ATMO: ATMO,
}


@dataclass
class EnvParams:
    # --- public (always revealed to agents) ---
    map_size: int = 32
    max_steps: int = 400
    num_teams: int = 2
    max_units: int = 16          # per team
    max_buildings: int = 24      # per team, habitats occupy the first slots
    day_length: int = 30
    night_length: int = 20
    rover_hp: int = 4
    rover_cargo: int = 50
    cost_rover_metal: int = 10
    cost_solar_metal: int = 15
    cost_greenhouse_metal: int = 20
    cost_greenhouse_water: int = 10
    cost_habitat_metal: int = 50
    cost_habitat_water: int = 20
    cost_atmo_metal: int = 80
    cost_atmo_water: int = 40
    hp_habitat: int = 100
    hp_solar: int = 20
    hp_greenhouse: int = 30
    hp_atmo: int = 50
    refine_ice_per_water: int = 4
    refine_ore_per_metal: int = 5
    tp_per_habitat: int = 1   # the trickle that bootstraps stage 2
    tp_per_greenhouse: int = 2
    tp_per_atmo: int = 8
    stage2_tp: int = 200
    stage3_tp: int = 600
    colonization_tp: int = 1000  # colonization victory: stage 3 + built ATMO + this many TP
    energy_cap: int = 500
    habitat_energy: int = 8      # RTG: produced day and night, storms included
    start_energy: int = 150
    start_water: int = 10
    start_metal: int = 30
    beam_unit_damage: int = 2
    beam_building_damage: int = 20
    storm_duration: int = 15

    # --- hidden (sampled per game; agents must infer in play) ---
    move_cost: int = 1              # energy per rover move (doubled on dust)
    sensor_range: int = 3           # Chebyshev vision radius of units/buildings
    dust_vision_reduction: int = 2  # vision power subtracted on dust tiles
    storm_period: int = 60          # steps between global dust storms
    solar_efficiency: int = 4       # energy per solar array per day step
    beam_cost: int = 8              # energy per beam shot
    beam_range: int = 4             # Chebyshev range of beam targeting
    beam_dropoff: float = 0.5       # damage multiplier on the 8 adjacent tiles
    ice_per_mine: int = 3           # ice gained per mine action
    ore_per_mine: int = 2           # ore gained per mine action

    def cycle_length(self) -> int:
        return self.day_length + self.night_length

    def is_day(self, step: int) -> bool:
        return step % self.cycle_length() < self.day_length


# Sampling ranges for the hidden parameters (S3 env_params_ranges pattern).
HIDDEN_PARAM_RANGES: dict[str, list] = {
    "move_cost": [1, 2, 3],
    "sensor_range": [2, 3, 4],
    "dust_vision_reduction": [1, 2, 3],
    "storm_period": [40, 50, 60, 70, 80],
    "solar_efficiency": [3, 4, 5],
    "beam_cost": [6, 8, 10],
    "beam_range": [3, 4, 5],
    "beam_dropoff": [0.25, 0.5, 1.0],
    "ice_per_mine": [2, 3, 4],
    "ore_per_mine": [1, 2, 3],
}

# Fields agents are allowed to see (everything not listed must be inferred).
REVEALED_PARAMS: tuple[str, ...] = (
    "map_size", "max_steps", "num_teams", "max_units", "max_buildings",
    "day_length", "night_length", "rover_hp", "rover_cargo",
    "cost_rover_metal", "cost_solar_metal",
    "cost_greenhouse_metal", "cost_greenhouse_water",
    "cost_habitat_metal", "cost_habitat_water",
    "cost_atmo_metal", "cost_atmo_water",
    "refine_ice_per_water", "refine_ore_per_metal",
    "tp_per_habitat", "tp_per_greenhouse", "tp_per_atmo",
    "stage2_tp", "stage3_tp", "colonization_tp",
    "energy_cap", "storm_duration",
)


def sample_params(rng: np.random.Generator, num_teams: int = 2) -> EnvParams:
    """Sample one game's parameters (hidden ones drawn from their ranges)."""
    hidden = {k: type(v[0])(rng.choice(v)) for k, v in HIDDEN_PARAM_RANGES.items()}
    return EnvParams(num_teams=num_teams, **hidden)


def revealed_dict(params: EnvParams) -> dict:
    return {k: getattr(params, k) for k in REVEALED_PARAMS}


def full_dict(params: EnvParams) -> dict:
    return dataclasses.asdict(params)
