"""Convert public Akaiwa observations into seat-normalized model inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from akaiwa.params import HABITAT

from .memory import TerrainMemory

SCHEMA_VERSION = 1
TERRAIN_NAMES = ("plain", "ice", "ore", "crater", "dust")
BUILDING_NAMES = ("habitat", "solar", "greenhouse", "atmo")
SPATIAL_FEATURES = (
    "unseen", *TERRAIN_NAMES, "sensor", "own_rovers", "rival_rovers",
    "own_ice", "own_ore", "own_hp", "rival_hp",
    *(f"own_{name}" for name in BUILDING_NAMES),
    *(f"rival_{name}" for name in BUILDING_NAMES),
    *(f"last_{name}" for name in TERRAIN_NAMES), "ever_seen", "last_seen_age",
)
GLOBAL_FEATURES = (
    "energy", "water", "metal", "raw_ice", "raw_ore", "own_tp", "own_stage",
    "rival_max_tp", "rival_max_stage", "rivals_alive", "day", "storm", "elapsed",
    "remaining", "own_rovers", *BUILDING_NAMES,
)
ROVER_FEATURES = (
    "hp", "ice_cargo", "ore_cargo", "free_cargo",
    *(f"on_{terrain}" for terrain in TERRAIN_NAMES), "alive",
)
MEMORY_START = SPATIAL_FEATURES.index("last_plain")

HABITAT_OFFSETS = ((0, 0), (0, 1), (1, 0), (1, 1))

def building_tiles(x: int, y: int, btype: int) -> tuple[tuple[int, int], ...]:
    if btype == HABITAT:
        return tuple((x + dx, y + dy) for dx, dy in HABITAT_OFFSETS)
    return ((x, y),)


@dataclass(frozen=True)
class Observation:
    seat: int
    step: int
    is_day: bool
    storm: bool
    terrain: np.ndarray
    sensor_mask: np.ndarray
    units_pos: np.ndarray
    units_stat: np.ndarray
    units_mask: np.ndarray
    buildings_pos: np.ndarray
    buildings_stat: np.ndarray
    buildings_mask: np.ndarray
    teams_tp: np.ndarray
    teams_stage: np.ndarray
    teams_alive: np.ndarray
    my_energy: int
    my_water: int
    my_metal: int
    my_raw_ice: int
    my_raw_ore: int


@dataclass(frozen=True)
class EncodedObservation:
    observation: Observation
    spatial: np.ndarray
    global_features: np.ndarray
    rover_features: np.ndarray
    known_terrain: np.ndarray

    @property
    def alive(self) -> np.ndarray:
        return self.observation.units_mask[0]

    @property
    def positions(self) -> np.ndarray:
        return self.observation.units_pos[0]


def _array(raw: dict, key: str, shape: tuple[int, ...], *, boolean: bool = False) -> np.ndarray:
    try:
        values = np.asarray(raw[key])
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(f"Invalid or missing observation field {key!r}") from error
    if values.shape != shape:
        raise ValueError(f"{key}: expected shape {shape}, got {values.shape}")
    if boolean:
        if values.dtype.kind not in "biu" or np.any((values != 0) & (values != 1)):
            raise ValueError(f"{key}: expected a boolean mask")
        return values.astype(bool, copy=True)
    if values.dtype.kind not in "iu":
        raise ValueError(f"{key}: expected integers")
    return values


def _stock(value: int, scale: int) -> float:
    return float(np.clip(np.log1p(value) / np.log1p(max(1, scale)), 0, 1))


class ObservationEncoder:
    """One encoder per observing seat and match stream."""

    def __init__(self, agent: str, revealed_params: dict, *, use_memory: bool = True):
        keys = (
            "map_size", "num_teams", "max_units", "max_buildings", "max_steps",
            "rover_hp", "rover_cargo", "energy_cap", "refine_ice_per_water",
            "refine_ore_per_metal", "tp_per_atmo",
        )
        self._p = {key: revealed_params[key] for key in keys}
        p = self._p
        self._size = p["map_size"]
        num_teams = p["num_teams"]
        agents = [f"player_{seat}" for seat in range(num_teams)]
        if not 2 <= num_teams <= 4 or agent not in agents:
            raise ValueError(f"Unsupported Akaiwa seat {agent!r} for {num_teams} teams")
        self.seat = agents.index(agent)
        self._order = [self.seat, *(i for i in range(num_teams) if i != self.seat)]
        self.memory = TerrainMemory(self._size) if use_memory else None

    def reset(self) -> None:
        if self.memory is not None:
            self.memory.reset()

    def _entities(self, raw: dict, key: str, count: int, stats: int,
                  teams_alive: np.ndarray, sensor: np.ndarray) -> tuple:
        shape = (len(self._order), count)
        pos = _array(raw, f"{key}_pos", (*shape, 2))[self._order]
        stat = _array(raw, f"{key}_stat", (*shape, stats))[self._order]
        mask = _array(raw, f"{key}_mask", shape, boolean=True)[self._order]
        mask &= teams_alive[:, None] & ((0 <= pos) & (pos < self._size)).all(axis=-1)

        if key == "units":
            rival_rows, rival_slots = np.nonzero(mask[1:])
            x, y = pos[rival_rows + 1, rival_slots].T
            mask[rival_rows + 1, rival_slots] &= sensor[x, y]
            hp, ice, ore = stat[mask].astype(np.int64).T
            if (np.any(hp <= 0) or np.any(hp > self._p["rover_hp"])
                    or np.any(ice < 0) or np.any(ore < 0)
                    or np.any(ice + ore > self._p["rover_cargo"])):
                raise ValueError("units_stat: invalid HP or cargo in a reported slot")
        else:
            btype, hp = stat[mask].T
            if np.any((btype < 0) | (btype >= len(BUILDING_NAMES)) | (hp <= 0)):
                raise ValueError("buildings_stat: invalid type or HP in a reported slot")
            habitat = stat[..., 0] == HABITAT
            mask &= ~habitat | (pos + 1 < self._size).all(axis=-1)
            for team, slot in zip(*np.nonzero(mask[1:])):
                x, y = pos[team + 1, slot]
                btype = stat[team + 1, slot, 0]
                mask[team + 1, slot] = any(
                    sensor[tile] for tile in building_tiles(int(x), int(y), int(btype))
                )

        # Invalid or padded slots can be gathered safely without indexing fog sentinels.
        pos[~mask] = 0
        stat[~mask] = 0
        return pos.astype(np.int64), stat.astype(np.int64), mask

    def _decode(self, raw: dict) -> Observation:
        p = self._p
        grid_shape = (self._size, self._size)
        team_shape = (len(self._order),)
        sensor = _array(raw, "sensor_mask", grid_shape, boolean=True)
        terrain = _array(raw, "terrain", grid_shape)
        if np.any((terrain[sensor] < 0) | (terrain[sensor] >= len(TERRAIN_NAMES))):
            raise ValueError("terrain: unsupported terrain code in a visible cell")
        terrain = np.where(sensor, terrain, -1).astype(np.int8)
        alive = _array(raw, "teams_alive", team_shape, boolean=True)[self._order]
        tp = _array(raw, "teams_tp", team_shape)[self._order]
        stage = _array(raw, "teams_stage", team_shape)[self._order]
        if np.any(tp < 0) or np.any((stage < 1) | (stage > 3)):
            raise ValueError("teams_tp/teams_stage: expected nonnegative TP and stages 1–3")
        step = int(_array(raw, "step", ()))
        if not 0 <= step <= p["max_steps"]:
            raise ValueError(f"step: expected 0 to {p['max_steps']}, got {step}")
        stocks = [int(_array(raw, key, ())) for key in
                  ("my_energy", "my_water", "my_metal", "my_raw_ice", "my_raw_ore")]
        if min(stocks) < 0:
            raise ValueError("Resource stocks must be nonnegative")
        return Observation(
            self.seat, step, bool(_array(raw, "is_day", (), boolean=True)),
            bool(_array(raw, "storm", (), boolean=True)), terrain, sensor,
            *self._entities(raw, "units", p["max_units"], 3, alive, sensor),
            *self._entities(raw, "buildings", p["max_buildings"], 2, alive, sensor),
            tp, stage, alive, *stocks,
        )

    def encode(self, raw: dict) -> EncodedObservation:
        obs = self._decode(raw)
        spatial = self._spatial(obs)
        known = obs.terrain
        memory = self.memory
        if memory is not None:
            memory.update(obs.terrain, obs.step)
            planes = spatial[MEMORY_START:]
            planes[:5] = memory.last_terrain == np.arange(5)[:, None, None]
            planes[5] = memory.ever_seen
            planes[6] = np.where(
                memory.ever_seen,
                (obs.step - memory.last_seen_step) / (self._p["max_steps"] + 1),
                1.0,
            )
            known = np.where(obs.sensor_mask, obs.terrain, memory.last_terrain)
        return EncodedObservation(obs, spatial, self._globals(obs), self._rovers(obs), known)

    def _spatial(self, obs: Observation) -> np.ndarray:
        p = self._p
        spatial = np.zeros((len(SPATIAL_FEATURES), self._size, self._size), dtype=np.float32)
        spatial[:6] = obs.terrain == np.arange(-1, 5)[:, None, None]
        spatial[6] = obs.sensor_mask
        x, y = obs.units_pos[0, obs.units_mask[0]].T
        hp, ice, ore = obs.units_stat[0, obs.units_mask[0]].T
        n = p["max_units"]
        np.add.at(spatial[7], (x, y), 1 / n)
        np.add.at(spatial[9], (x, y), ice / (n * p["rover_cargo"]))
        np.add.at(spatial[10], (x, y), ore / (n * p["rover_cargo"]))
        np.add.at(spatial[11], (x, y), hp / (n * p["rover_hp"]))

        rival_mask = obs.units_mask[1:]
        x, y = obs.units_pos[1:][rival_mask].T
        rival_capacity = n * (len(self._order) - 1)
        np.add.at(spatial[8], (x, y), 1 / rival_capacity)
        # Sum integer HP before normalizing so opponent seat permutations are exact.
        hp_grid = np.zeros_like(obs.terrain, dtype=np.int64)
        np.add.at(hp_grid, (x, y), obs.units_stat[1:, :, 0][rival_mask])
        spatial[12] = hp_grid / (rival_capacity * p["rover_hp"])

        for team, slot in zip(*np.nonzero(obs.buildings_mask)):
            x, y = obs.buildings_pos[team, slot]
            btype = obs.buildings_stat[team, slot, 0]
            plane = spatial[13 + 4 * (team != 0) + btype]
            for tile in building_tiles(x, y, btype):
                if team == 0 or obs.sensor_mask[tile]:
                    plane[tile] = 1
        return spatial

    def _globals(self, obs: Observation) -> np.ndarray:
        p = self._p
        counts = np.bincount(
            obs.buildings_stat[0, obs.buildings_mask[0], 0], minlength=len(BUILDING_NAMES)
        )
        return np.array([
            np.clip(obs.my_energy / p["energy_cap"], 0, 1),
            _stock(obs.my_water, 300),
            _stock(obs.my_metal, 300),
            _stock(obs.my_raw_ice, p["refine_ice_per_water"] - 1),
            _stock(obs.my_raw_ore, p["refine_ore_per_metal"] - 1),
            _stock(int(obs.teams_tp[0]), p["max_steps"] * p["tp_per_atmo"]),
            obs.teams_stage[0] / 3,
            _stock(int(obs.teams_tp[1:].max()), p["max_steps"] * p["tp_per_atmo"]),
            obs.teams_stage[1:].max() / 3,
            obs.teams_alive[1:].mean(),
            obs.is_day, obs.storm, obs.step / p["max_steps"], 1 - obs.step / p["max_steps"],
            obs.units_mask[0].mean(), *(counts / p["max_buildings"]),
        ], dtype=np.float32)

    def _rovers(self, obs: Observation) -> np.ndarray:
        mask = obs.units_mask[0]
        hp, ice, ore = obs.units_stat[0, mask].T
        x, y = obs.units_pos[0, mask].T
        capacity = self._p["rover_cargo"]
        output = np.zeros((self._p["max_units"], len(ROVER_FEATURES)), dtype=np.float32)
        output[mask, :4] = np.column_stack(
            (hp / self._p["rover_hp"], ice / capacity, ore / capacity, 1 - (ice + ore) / capacity)
        )
        output[mask, 4:9] = obs.terrain[x, y, None] == np.arange(5)
        output[mask, 9] = 1
        return output
