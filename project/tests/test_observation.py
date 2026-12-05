import copy
import json

import numpy as np
import pytest

from akaiwa import AkaiwaEnv
from akaiwa.kit import obs_to_json
from akaiwa.params import EnvParams, revealed_dict
from project.kit.core.obs import (
    GLOBAL_FEATURES, MEMORY_START, ROVER_FEATURES, SPATIAL_FEATURES, ObservationEncoder,
)
from project.kit.kit import obs_from_json

TEAM_KEYS = (
    "units_pos", "units_stat", "units_mask", "buildings_pos", "buildings_stat",
    "buildings_mask", "teams_tp", "teams_stage", "teams_alive",
)


@pytest.fixture
def public_obs():
    p = revealed_dict(EnvParams(num_teams=4))
    n, u, b = p["map_size"], p["max_units"], p["max_buildings"]
    obs = {
        "terrain": np.full((n, n), -1, dtype=np.int8),
        "sensor_mask": np.zeros((n, n), dtype=bool),
        "units_pos": np.full((4, u, 2), -1, dtype=np.int16),
        "units_stat": np.full((4, u, 3), -1, dtype=np.int16),
        "units_mask": np.zeros((4, u), dtype=bool),
        "buildings_pos": np.full((4, b, 2), -1, dtype=np.int16),
        "buildings_stat": np.full((4, b, 2), -1, dtype=np.int16),
        "buildings_mask": np.zeros((4, b), dtype=bool),
        "teams_tp": np.array([3, 5, 245, 900]),
        "teams_stage": np.array([1, 1, 2, 3]),
        "teams_alive": np.array([True, True, True, False]),
        "my_energy": 250, "my_water": 17, "my_metal": 34,
        "my_raw_ice": 3, "my_raw_ore": 4,
        "step": 8, "storm": False, "is_day": True,
    }

    def visible(x, y, tile=0):
        obs["terrain"][x, y] = tile
        obs["sensor_mask"][x, y] = True

    def unit(team, slot, x, y, hp, ice=0, ore=0):
        obs["units_pos"][team, slot] = x, y
        obs["units_stat"][team, slot] = hp, ice, ore
        obs["units_mask"][team, slot] = True

    def building(team, slot, x, y, kind):
        obs["buildings_pos"][team, slot] = x, y
        obs["buildings_stat"][team, slot] = kind, 10
        obs["buildings_mask"][team, slot] = True

    for terrain in range(5):
        visible(2 + terrain, 12, terrain)

    # Own units stack. Opponents supply a stack, a fogged row and a dead-team row.
    unit(2, 0, 3, 12, 4, 5, 8)
    unit(2, 5, 3, 12, 2, 7, 2)
    unit(0, 0, 4, 12, 4)
    unit(1, 14, 4, 12, 1)
    unit(1, 4, 12, 4, 4)
    unit(3, 0, 5, 12, 4)
    unit(2, 8, -1, 31, 4)
    obs["units_pos"][2, 9] = (5, 12)  # masked slot with valid coordinates

    for kind in range(4):
        building(2, kind, 10, 4 + 3 * kind, kind)
        building(1, kind, 20, 4 + 3 * kind, kind)
        visible(21 if kind == 0 else 20, 4 + 3 * kind)
    building(1, 4, 9, 20, 1)
    building(2, 6, 31, 0, 0)  # invalid footprint
    return obs, p


def test_spatial_planes_scatter_fog_footprints_and_axes(public_obs):
    raw, p = public_obs
    f = ObservationEncoder("player_2", p).encode(raw)
    m = dict(zip(SPATIAL_FEATURES, f.spatial))
    assert f.spatial.shape == (28, 32, 32)
    assert f.spatial.dtype == f.global_features.dtype == f.rover_features.dtype == np.float32
    assert np.all(f.spatial[:6].sum(axis=0) == 1)
    for i, terrain in enumerate(("plain", "ice", "ore", "crater", "dust")):
        x = i + 2
        assert m[terrain][x, 12] == m["sensor"][x, 12] == 1
        assert m[terrain][12, x] == m["sensor"][12, x] == 0
        assert m["unseen"][12, x] == 1
    assert m["own_rovers"][3, 12] == pytest.approx(2 / 16)
    assert m["own_ice"][3, 12] == pytest.approx(12 / (16 * 50))
    assert m["own_ore"][3, 12] == pytest.approx(10 / (16 * 50))
    assert m["own_hp"][3, 12] == pytest.approx(6 / (16 * 4))
    assert m["rival_rovers"][4, 12] == pytest.approx(2 / 48)
    assert m["rival_hp"][4, 12] == pytest.approx(5 / (48 * 4))
    assert m["rival_rovers"][12, 4] == m["rival_rovers"][5, 12] == 0
    assert m["own_habitat"].sum() == 4
    assert m["own_habitat"][10:12, 4:6].all()
    assert m["rival_habitat"].sum() == m["rival_habitat"][21, 4] == 1
    assert m["rival_habitat"][20, 4] == 0  # reported anchor in fog
    for i, kind in enumerate(("solar", "greenhouse", "atmo"), start=1):
        assert m[f"own_{kind}"][10, 4 + 3 * i] == m[f"own_{kind}"].sum() == 1
        assert m[f"rival_{kind}"][20, 4 + 3 * i] == m[f"rival_{kind}"].sum() == 1


def test_globals_safe_rover_slots_and_original_input(public_obs):
    raw, p = public_obs
    before = copy.deepcopy(raw)
    f = ObservationEncoder("player_2", p).encode(raw)
    g = dict(zip(GLOBAL_FEATURES, f.global_features))
    assert f.observation.seat == 2
    assert f.observation.teams_tp.tolist() == [245, 3, 5, 900]
    assert g["own_stage"] == pytest.approx(2 / 3)
    assert g["rival_max_stage"] == 1
    assert g["rivals_alive"] == pytest.approx(2 / 3)
    assert g["energy"] == 0.5
    assert g["raw_ice"] == g["raw_ore"] == 1
    assert g["own_rovers"] == 2 / 16
    assert g["atmo"] == pytest.approx(1 / 24)
    assert np.flatnonzero(f.alive).tolist() == [0, 5]
    assert not f.positions[~f.alive].any()
    assert not f.rover_features[~f.alive].any()
    features = dict(zip(ROVER_FEATURES, f.rover_features[0]))
    assert len(features) == len(ROVER_FEATURES)
    assert features["hp"] == features["on_ice"] == features["alive"] == 1
    assert features["ice_cargo"] == pytest.approx(5 / 50)
    assert features["free_cargo"] == pytest.approx(37 / 50)
    assert features["ore_cargo"] == pytest.approx(8 / 50)
    assert features["on_plain"] == 0
    for key in raw:
        np.testing.assert_array_equal(raw[key], before[key], err_msg=key)


def test_opponent_permutation_preserves_policy_features(public_obs):
    raw, p = public_obs
    order = [1, 3, 2, 0]
    other = {key: value[order] if key in TEAM_KEYS else value for key, value in raw.items()}
    f = ObservationEncoder("player_2", p).encode(raw)
    permuted = ObservationEncoder("player_2", p).encode(other)
    np.testing.assert_array_equal(f.spatial, permuted.spatial)
    np.testing.assert_array_equal(f.global_features, permuted.global_features)
    np.testing.assert_array_equal(f.rover_features, permuted.rover_features)


def test_memory_refresh_age_idempotence_reset_and_isolation(public_obs):
    raw, p = public_obs
    a = ObservationEncoder("player_2", p)
    b = ObservationEncoder("player_2", p)
    no_memory = ObservationEncoder("player_2", p, use_memory=False)
    initial = a.encode(raw)
    x, y = 2, 12
    raw["step"] = 12
    raw["sensor_mask"][x, y] = False
    raw["terrain"][x, y] = 4  # Sentinel behavior follows the mask, not the hidden value.
    hidden = a.encode(raw)
    repeated = a.encode(raw)
    plain, age = SPATIAL_FEATURES.index("last_plain"), SPATIAL_FEATURES.index("last_seen_age")
    assert hidden.spatial[0, x, y] == hidden.spatial[plain, x, y] == 1
    assert hidden.spatial[age, x, y] == pytest.approx(4 / 1025)
    assert repeated.known_terrain[x, y] == 0
    assert hidden.spatial[age, 8, 8] == 1
    assert not b.encode(raw).spatial[plain, x, y]
    ablation = no_memory.encode(raw)
    np.testing.assert_array_equal(ablation.spatial[:MEMORY_START], hidden.spatial[:MEMORY_START])
    np.testing.assert_array_equal(ablation.spatial[MEMORY_START:], 0)
    np.testing.assert_array_equal(hidden.spatial, repeated.spatial)
    assert ablation.spatial.shape == hidden.spatial.shape
    assert ablation.known_terrain[x, y] == -1 and no_memory.memory is None

    raw["step"] = 14
    raw["sensor_mask"][x, y] = True
    assert a.encode(raw).known_terrain[x, y] == 4
    assert a.encode(raw).spatial[age, x, y] == 0
    assert initial.known_terrain[x, y] == 0  # Retained frame is independent of future updates.
    raw["step"] = 13
    with pytest.raises(ValueError, match="clock moved backward"):
        a.encode(raw)
    raw["step"] = 0
    raw["sensor_mask"][x, y] = False
    assert a.encode(raw).known_terrain[x, y] == -1
    raw["sensor_mask"][x, y] = True
    a.reset()
    assert a.encode(raw).known_terrain[x, y] == 4
    raw["sensor_mask"][x, y] = False
    a.reset()
    assert a.encode(raw).known_terrain[x, y] == -1


@pytest.mark.parametrize("teams", [2, 3, 4])
@pytest.mark.parametrize("seed", [7, 42, 801])
def test_real_engine_seats_reset_step_parallel_instances_and_wire_parity(teams, seed):
    env = AkaiwaEnv(num_teams=teams)
    raw, infos = env.reset(seed=seed)
    encoders = {key: ObservationEncoder(key, infos[key]["revealed_params"]) for key in raw}
    wire_encoders = {key: ObservationEncoder(key, infos[key]["revealed_params"]) for key in raw}
    for _ in range(3):
        for seat, (key, obs) in enumerate(raw.items()):
            frame = encoders[key].encode(obs)
            wire = json.loads(json.dumps(obs_to_json(obs)))
            decoded = wire_encoders[key].encode(obs_from_json(wire))
            listed = encoders[key].encode(wire)
            assert frame.observation.seat == seat
            np.testing.assert_array_equal(frame.alive, obs["units_mask"][seat])
            np.testing.assert_array_equal(
                frame.positions[frame.alive], obs["units_pos"][seat, frame.alive]
            )
            for field, shape in (("spatial", (28, 32, 32)),
                                 ("global_features", (19,)), ("rover_features", (16, 10))):
                value = getattr(frame, field)
                assert value.shape == shape and np.isfinite(value).all()
                np.testing.assert_array_equal(value, getattr(decoded, field))
                np.testing.assert_array_equal(value, getattr(listed, field))
            assert not np.shares_memory(encoders[key].memory.last_terrain,
                                        wire_encoders[key].memory.last_terrain)
        raw, *_ = env.step({})


def test_all_dead_and_malformed_shapes(public_obs):
    raw, p = public_obs
    raw["teams_alive"][:] = False
    encoder = ObservationEncoder("player_2", p)
    f = encoder.encode(raw)
    assert not f.alive.any() and not f.positions.any() and not f.rover_features.any()
    np.testing.assert_array_equal(f.spatial[7:MEMORY_START], 0)
    raw["units_mask"] = raw["units_mask"][:, :-1]
    with pytest.raises(ValueError, match="units_mask: expected shape"):
        encoder.encode(raw)


def test_bad_public_codes_have_useful_errors(public_obs):
    raw, p = public_obs
    raw["terrain"] = raw["terrain"].astype(int)
    raw["terrain"][2, 12] = 256  # Validate before converting to int8.
    with pytest.raises(ValueError, match="terrain: unsupported"):
        ObservationEncoder("player_2", p).encode(raw)


def test_interleaved_engine_instances_keep_separate_memories():
    games = [AkaiwaEnv(), AkaiwaEnv()]
    obs_a, info_a = games[0].reset(seed=10)
    obs_b, info_b = games[1].reset(seed=41)
    agent = "player_0"
    enc_a = ObservationEncoder(agent, info_a[agent]["revealed_params"])
    enc_b = ObservationEncoder(agent, info_b[agent]["revealed_params"])
    a0 = enc_a.encode(obs_a[agent])
    b0 = enc_b.encode(obs_b[agent])
    assert np.any(a0.known_terrain != b0.known_terrain)
    obs_a, *_ = games[0].step({})
    enc_a.encode(obs_a[agent])
    assert enc_a.memory.step == 1 and enc_b.memory.step == 0
    np.testing.assert_array_equal(enc_b.encode(obs_b[agent]).known_terrain, b0.known_terrain)
