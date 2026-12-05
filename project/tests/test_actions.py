import copy

import numpy as np
import pytest

from akaiwa import AkaiwaEnv
from akaiwa.params import (
    A_BUILD_ATMO, A_BUILD_GREENHOUSE, A_BUILD_HABITAT, A_BUILD_SOLAR, A_EAST,
    A_MINE, A_NORTH, A_SOUTH, A_TRANSFER, A_WEST, ATMO, CRATER, GREENHOUSE,
    HABITAT, ICE, ORE, PLAIN, SOLAR,
)
from project.kit.core.actions import observe_actions, resolve_actions
from project.kit.core.obs import ObservationEncoder
from project.kit.core.planner import Macro, MacroPlanner


class Scenario:
    """Small, explicit public observation fixtures using the official slot sizes."""

    def __init__(self, *, seat=0, teams=2):
        env = AkaiwaEnv(num_teams=teams)
        raw, infos = env.reset(seed=16)
        self.seat = seat
        self.agent = f"player_{seat}"
        self.obs = raw[self.agent]
        self.params = infos[self.agent]["revealed_params"]
        self.obs["sensor_mask"].fill(True)
        self.obs["terrain"].fill(CRATER)
        for key in ("units", "buildings"):
            self.obs[f"{key}_mask"].fill(False)
            self.obs[f"{key}_pos"].fill(-1)
            self.obs[f"{key}_stat"].fill(-1)
        self.obs["my_metal"], self.obs["my_water"] = 0, 0
        self.encoder = ObservationEncoder(self.agent, self.params)
        self.planner = MacroPlanner(self.params)

    def tile(self, x, y, terrain=PLAIN):
        self.obs["terrain"][x, y] = terrain

    def rover(self, slot, x, y, *, team=None, ice=0, ore=0):
        team = self.seat if team is None else team
        self.obs["units_mask"][team, slot] = True
        self.obs["units_pos"][team, slot] = (x, y)
        self.obs["units_stat"][team, slot] = (4, ice, ore)

    def building(self, slot, x, y, kind=HABITAT, *, team=None):
        team = self.seat if team is None else team
        self.obs["buildings_mask"][team, slot] = True
        self.obs["buildings_pos"][team, slot] = (x, y)
        self.obs["buildings_stat"][team, slot] = (kind, 20)

    def plan(self):
        return self.planner.plan(self.encoder.encode(self.obs))

    def resources(self, metal=120, water=50, stage=3):
        self.obs["my_metal"] = metal
        self.obs["my_water"] = water
        self.obs["teams_stage"][self.seat] = stage


def choose(plan, choices, **kwargs):
    indices = np.zeros(len(plan.candidates), dtype=np.int64)
    for slot, macro in choices.items():
        indices[slot] = macro
    return resolve_actions(plan, indices, **kwargs)


def test_torus_collectors_blocked_walk_and_full_cargo():
    s = Scenario()
    s.rover(0, 0, 4)
    s.tile(0, 4)
    s.tile(31, 4, ORE)
    s.tile(1, 4)
    s.tile(2, 4, ORE)
    s.tile(3, 4, ICE)
    assert s.plan().candidates[0][Macro.ORE].action == (A_WEST, 0, 0)
    assert s.plan().candidates[0][Macro.ICE].distance == 3
    s.rover(4, 31, 4, team=1)  # Visible rival rover blocks the short route.
    assert s.plan().candidates[0][Macro.ORE].action == (A_EAST, 0, 0)
    s.building(5, 1, 4, SOLAR)
    assert not s.plan().mask[0, Macro.ORE]
    assert not s.plan().mask[0, Macro.ICE]
    s.tile(0, 4, ORE)
    assert s.plan().candidates[0][Macro.ORE].action == (A_MINE, 0, 0)
    s.rover(0, 0, 4, ice=29, ore=21)
    assert not s.plan().mask[0, Macro.ORE]
    np.testing.assert_array_equal(s.plan().mask[5], [True] + [False] * 8)


def test_transfer_chebyshev_wrap_and_route():
    s = Scenario()
    s.building(0, 0, 10)
    s.rover(2, 31, 9, ore=7)
    s.tile(31, 9)
    s.tile(30, 9)
    assert s.plan().candidates[2][Macro.DELIVER].action == (A_TRANSFER, 0, 0)
    s.rover(2, 30, 9, ore=7)
    deliver = s.plan().candidates[2][Macro.DELIVER]
    assert deliver.action == (A_EAST, 0, 0) and deliver.distance == 1
    s.tile(31, 9, CRATER)
    assert not s.plan().mask[2, Macro.DELIVER]
    s.rover(2, 30, 9)
    assert not s.plan().mask[2, Macro.DELIVER]


def test_explore_only_adjacent_unknown_and_memory_blocks_remembered_crater():
    s = Scenario()
    s.rover(0, 1, 1)
    s.tile(1, 1)
    s.tile(2, 1)
    s.obs["sensor_mask"][3, 1] = False
    s.obs["sensor_mask"][4, 1] = False
    p0 = s.plan()
    assert p0.candidates[0][Macro.EXPLORE].action == (A_EAST, 0, 0)
    assert p0.candidates[0][Macro.EXPLORE].distance == 2
    s.rover(0, 2, 1)
    s.obs["step"] = 1
    assert s.plan().candidates[0][Macro.EXPLORE].action == (A_EAST, 0, 0)
    s.obs["sensor_mask"][3, 1] = True
    s.obs["step"] = 2
    assert not s.plan().mask[0, Macro.EXPLORE]
    s.obs["sensor_mask"][3, 1] = False
    s.obs["step"] = 3
    assert not s.plan().mask[0, Macro.EXPLORE]
    disabled = ObservationEncoder(s.agent, s.params, use_memory=False)
    assert s.planner.plan(disabled.encode(s.obs)).mask[0, Macro.EXPLORE]


BUILDS = [
    (Macro.SOLAR, A_BUILD_SOLAR, SOLAR, 1, 15, 0),
    (Macro.GREENHOUSE, A_BUILD_GREENHOUSE, GREENHOUSE, 2, 20, 10),
    (Macro.HABITAT, A_BUILD_HABITAT, HABITAT, 2, 50, 20),
    (Macro.ATMO, A_BUILD_ATMO, ATMO, 3, 80, 40),
]


@pytest.mark.parametrize("macro,code,kind,stage,metal,water", BUILDS)
def test_build_gates_costs_visible_plain_and_footprint(macro, code, kind, stage, metal, water):
    s = Scenario()
    s.rover(0, 6, 8)
    s.tile(6, 8)
    for x in range(7, 9):
        for y in range(8, 10):
            s.tile(x, y)
    s.resources(metal=metal, water=water, stage=stage)
    c = s.plan().candidates[0][macro]
    assert c.action == (code, 1, 0)
    assert c.target == (7, 8)
    assert c.distance == 0 and not c.moves
    assert (c.metal, c.water) == (metal, water)
    assert len(c.footprint) == (4 if kind == HABITAT else 1)

    s.resources(metal=metal - 1, water=water, stage=stage)
    assert not s.plan().mask[0, macro]
    if water:
        s.resources(metal=metal, water=water - 1, stage=stage)
        assert not s.plan().mask[0, macro]
    if stage > 1:
        s.resources(metal=metal, water=water, stage=stage - 1)
        assert not s.plan().mask[0, macro]
    s.resources(metal=metal, water=water, stage=stage)
    s.obs["sensor_mask"][7:9, 8:10] = False
    # Memory sees the old plain tiles, yet construction requires current vision.
    s.obs["step"] = 1
    assert not s.plan().mask[0, macro]
    s.obs["sensor_mask"][7:9, 8:10] = True
    s.obs["terrain"][7:9, 8:10] = ORE
    assert not s.plan().mask[0, macro]
    s.obs["terrain"][7:9, 8:10] = PLAIN
    s.obs["step"] = 2
    assert s.plan().mask[0, macro]


def test_build_moves_to_adjacent_site_and_habitat_anchor_wrap():
    s = Scenario()
    s.rover(0, 31, 10)
    s.tile(31, 10)
    s.obs["terrain"][0:2, 10:12] = PLAIN
    s.resources()
    c = s.plan().candidates[0][Macro.HABITAT]
    assert c.action == (A_BUILD_HABITAT, 1, 0)
    assert c.footprint == ((0, 10), (0, 11), (1, 10), (1, 11))

    s.rover(0, 30, 10)
    s.tile(30, 10)
    c = s.plan().candidates[0][Macro.HABITAT]
    assert c.action == (A_EAST, 0, 0) and c.distance == 1
    # Keep one plain column on either side of the seam. No legal 2x2.
    s.obs["terrain"][1, 10:12] = CRATER
    s.tile(31, 11)
    assert not s.plan().mask[0, Macro.HABITAT]


def test_full_building_slots_and_spawn_rules():
    s = Scenario()
    s.rover(0, 4, 10)
    s.obs["terrain"][4:12, 10:14] = PLAIN
    s.resources()
    for slot in range(24):
        x, y = divmod(slot, 3)
        s.building(slot, x + 12, y + 10, SOLAR)
    assert not s.plan().mask[0, Macro.SOLAR]
    s.building(0, 2, 8, team=1)
    assert not choose(s.plan(), {}).spawn.any()
    s.building(0, 6, 10)
    s.building(3, 10, 10)
    assert np.flatnonzero(choose(s.plan(), {}).spawn).tolist() == [0]
    assert not choose(s.plan(), {}, spawn_target=1).spawn.any()
    s.resources(metal=19)
    assert not choose(s.plan(), {}).spawn.any()
    assert np.flatnonzero(choose(s.plan(), {}, metal_buffer=9).spawn).tolist() == [0]
    s.resources()
    for slot, tile in enumerate(((6, 10), (6, 11), (7, 10), (7, 11)), start=1):
        s.rover(slot, *tile)
    assert np.flatnonzero(choose(s.plan(), {}).spawn).tolist() == [3]
    for slot in range(5, 16):
        s.rover(slot, 4, 10)
    assert not choose(s.plan(), {}, spawn_target=20).spawn.any()


def test_reserves_footprints_moved_into_and_shared_metal_for_spawns():
    s = Scenario()
    s.rover(0, 9, 8)
    s.rover(1, 11, 8)
    s.building(0, 15, 15)
    for x in range(9, 12):
        s.tile(x, 8)
    s.obs["sensor_mask"][10, 7] = False
    s.resources(metal=35, water=0, stage=1)
    p = s.plan()
    assert p.candidates[0][Macro.SOLAR].target == p.candidates[1][Macro.SOLAR].target == (10, 8)
    joint = choose(p, {0: Macro.SOLAR, 1: Macro.SOLAR})
    assert joint.units[0].tolist() == [A_BUILD_SOLAR, 1, 0]
    assert not joint.units[1].any()
    assert joint.rejections[0].reason == "construction footprint reserved"
    assert np.flatnonzero(joint.spawn).tolist() == [0]

    s.obs["step"] = 1
    s.resources(metal=34, water=0, stage=1)
    joint = choose(s.plan(), {0: Macro.SOLAR, 1: Macro.SOLAR})
    assert not joint.units[0].any()
    assert joint.units[1].tolist() == [A_BUILD_SOLAR, -1, 0]
    assert not joint.spawn.any()

    s.obs["step"] = 2
    p = s.plan()
    assert p.candidates[1][Macro.EXPLORE].action == (A_WEST, 0, 0)
    joint = choose(p, {0: Macro.SOLAR, 1: Macro.EXPLORE}, spawn_target=0)
    assert joint.units[0, 0] == 0 and joint.units[1, 0] == A_WEST
    assert joint.rejections[0].reason == "construction footprint reserved"


@pytest.mark.parametrize("tight", ["metal", "water", "slots"])
def test_joint_construction_cost_and_free_slot_reservations(tight):
    s = Scenario()
    s.rover(0, 2, 4)
    s.rover(1, 20, 24)
    for x, y in ((2, 4), (3, 4), (20, 24), (21, 24)):
        s.tile(x, y)
    s.resources(metal=39 if tight == "metal" else 40, water=19 if tight == "water" else 20, stage=2)
    if tight == "slots":
        for slot in range(23):
            s.building(slot, slot, 30, SOLAR)
    p = s.plan()
    assert p.mask[0, Macro.GREENHOUSE] and p.mask[1, Macro.GREENHOUSE]
    joint = choose(p, {0: Macro.GREENHOUSE, 1: Macro.GREENHOUSE})
    assert joint.units[0, 0] == A_BUILD_GREENHOUSE and joint.units[1, 0] == 0
    assert joint.rejections[0].reason == "construction slots or resources reserved"


def test_moves_reserve_destination_try_equal_route_and_permit_habitat_stacks():
    s = Scenario()
    s.rover(0, 3, 5)
    s.rover(1, 4, 6)
    for x, y in ((3, 5), (4, 5), (4, 6), (5, 5), (5, 6)):
        s.tile(x, y)
    s.tile(5, 5, ORE)
    p = s.plan()
    assert p.candidates[0][Macro.ORE].action == (A_EAST, 0, 0)
    assert p.candidates[1][Macro.ORE].action == (A_NORTH, 0, 0)
    joint = choose(p, {0: Macro.ORE, 1: Macro.ORE})
    assert joint.units[0, 0] == A_EAST and joint.units[1, 0] == A_EAST
    s.tile(5, 6, CRATER)
    collision = choose(s.plan(), {0: Macro.ORE, 1: Macro.ORE})
    assert collision.units[0, 0] == A_EAST and not collision.units[1].any()
    assert collision.rejections[0].reason == "move destination reserved"

    # Both approaches can enter the same vacant own habitat cell.
    s.rover(1, 4, 4)
    s.tile(4, 4)
    s.tile(5, 5)
    s.tile(4, 6)
    s.tile(5, 6)
    s.tile(4, 7, ORE)
    s.building(0, 4, 5)
    stacked = choose(s.plan(), {0: Macro.ORE, 1: Macro.ORE})
    assert stacked.units[0, 0] == A_EAST and stacked.units[1, 0] == A_SOUTH


def test_unavailable_choices_never_select_a_different_macro():
    s = Scenario()
    s.rover(0, 6, 8)
    s.tile(6, 8, ORE)
    p = s.plan()
    chosen = choose(p, {0: Macro.ICE, 3: Macro.ORE})
    assert not chosen.units.any()
    assert len(chosen.rejections) == 1 and chosen.rejections[0].reason == "unavailable"
    assert not choose(p, {0: -1}).units.any()
    assert not choose(p, {0: 999}).units.any()
    with pytest.raises(ValueError, match="one integer macro"):
        resolve_actions(p, np.zeros(2))


@pytest.mark.parametrize("teams", [2, 3, 4])
def test_seat_normalized_plans_match_on_equivalent_observations(teams):
    s = Scenario(teams=teams)
    s.rover(0, 3, 4)
    s.building(0, 8, 8)
    s.tile(3, 4, ICE)
    s.resources(stage=2)
    expected = s.plan()
    for seat in range(teams):
        raw = copy.deepcopy(s.obs)
        for key in ("units_pos", "units_stat", "units_mask", "buildings_pos", "buildings_stat",
                    "buildings_mask", "teams_alive", "teams_stage", "teams_tp"):
            raw[key] = np.roll(raw[key], seat, axis=0)
        frame = ObservationEncoder(f"player_{seat}", s.params).encode(raw)
        plan = s.planner.plan(frame)
        assert plan.candidates == expected.candidates
        np.testing.assert_array_equal(plan.features, expected.features)
        np.testing.assert_array_equal(choose(plan, {0: Macro.ICE}).units,
                                      choose(expected, {0: Macro.ICE}).units)


def test_hidden_engine_changes_do_not_change_plans():
    env_a = AkaiwaEnv(num_teams=4)
    env_b = AkaiwaEnv(num_teams=4)
    raw_a, info = env_a.reset(seed=110)
    env_b.reset(seed=110)
    agent = "player_3"
    params = info[agent]["revealed_params"]
    encoder_a = ObservationEncoder(agent, params)
    encoder_b = ObservationEncoder(agent, params)
    encoder_a.encode(raw_a[agent])
    encoder_b.encode(env_b._observations()[agent])
    hidden = ~raw_a[agent]["sensor_mask"]
    env_b.state.params.move_cost += 2
    env_b.state.params.ore_per_mine += 1
    # Do not toggle hidden dust, which affects the engine's sensor boundary.
    change = hidden & (env_b.state.terrain == PLAIN)
    assert change.any()
    env_b.state.terrain[change] = CRATER
    env_b.state.teams[0].metal += 1200
    for env in (env_a, env_b):
        env.state.step += 1
    obs_a, obs_b = (env._observations()[agent] for env in (env_a, env_b))
    for key in obs_a:
        np.testing.assert_array_equal(obs_a[key], obs_b[key])
    planner = MacroPlanner(params)
    plan_a = planner.plan(encoder_a.encode(obs_a))
    plan_b = planner.plan(encoder_b.encode(obs_b))
    assert plan_a.candidates == plan_b.candidates
    np.testing.assert_array_equal(plan_a.mask, plan_b.mask)
    np.testing.assert_array_equal(plan_a.features, plan_b.features)


def _engine_fixture(seat):
    env = AkaiwaEnv()
    _, infos = env.reset(seed=118)
    st = env.state
    st.terrain.fill(PLAIN)
    unit, extra = st.team_units(seat)
    env._remove_unit(extra)
    home, = st.team_buildings(seat, HABITAT)
    unit.x, unit.y = home.x - 1, home.y - 1
    st.teams[seat].metal = 100
    st.teams[seat].water = 100
    agent = f"player_{seat}"
    params = infos[agent]["revealed_params"]
    return env, agent, unit, ObservationEncoder(agent, params), MacroPlanner(params)


@pytest.mark.parametrize("seat", [0, 1])
def test_real_engine_move_mine_transfer_build_spawn_with_action_evidence(seat):
    env, agent, unit, encoder, planner = _engine_fixture(seat)
    st = env.state
    st.terrain[unit.x, unit.y] = ORE
    st.terrain[unit.x, unit.y - 1] = ICE
    frame = encoder.encode(env._observations()[agent])

    for macro, category in ((Macro.ORE, "mine"), (Macro.DELIVER, "transfer"),
                            (Macro.SOLAR, "build"), (Macro.ICE, "move"), (Macro.IDLE, "spawn")):
        previous_pos = (unit.x, unit.y)
        previous_cargo = unit.cargo
        previous_metal = st.teams[seat].metal
        plan = planner.plan(frame)
        act = choose(plan, {unit.slot: macro}, spawn_target=6 if category == "spawn" else 0)
        next_raw, *_ = env.step({agent: act.as_dict()})
        next_frame = encoder.encode(next_raw[agent])
        evidence = observe_actions(frame.observation, act, next_frame.observation)
        assert evidence.issued[category] == evidence.observed[category] == 1
        assert not evidence.unconfirmed_moves
        if category == "mine":
            assert unit.ore > 0
        elif category == "transfer":
            assert previous_cargo > 0 and unit.cargo == 0
            assert st.teams[seat].raw_ore > 0
        elif category == "build":
            assert len(st.team_buildings(seat, SOLAR)) == 1
        elif category == "move":
            assert (unit.x, unit.y) != previous_pos and st.terrain[unit.x, unit.y] == ICE
        else:
            assert len(st.team_units(seat)) == 2
            assert previous_metal - st.teams[seat].metal == st.params.cost_rover_metal
        frame = next_frame


@pytest.mark.parametrize("macro,code,kind,stage,metal,water", BUILDS)
def test_real_engine_constructs_each_type(macro, code, kind, stage, metal, water):
    env, agent, unit, encoder, planner = _engine_fixture(0)
    st = env.state
    st.teams[0].stage = stage
    st.teams[0].metal, st.teams[0].water = metal, water
    prior = len(st.team_buildings(0, kind))
    frame = encoder.encode(env._observations()[agent])
    plan = planner.plan(frame)
    act = choose(plan, {unit.slot: macro}, spawn_target=0)
    assert act.units[unit.slot, 0] == code
    raw, *_ = env.step({agent: act.as_dict()})
    after = encoder.encode(raw[agent])
    built = st.team_buildings(0, kind)
    assert len(built) == prior + 1
    assert (built[-1].x, built[-1].y) == plan.candidates[unit.slot][macro].target
    assert set(built[-1].tiles()) == set(plan.candidates[unit.slot][macro].footprint)
    assert st.teams[0].metal == st.teams[0].water == 0
    assert observe_actions(frame.observation, act, after.observation).observed["build"] == 1


def test_unconfirmed_move_from_hidden_obstacle_is_reported():
    env, agent, unit, encoder, planner = _engine_fixture(0)
    obs = env._observations()[agent]
    # Simulate a frontier at the nearest east tile, whose hidden terrain is a crater.
    target = (unit.x + 1, unit.y)
    env.state.terrain[target] = CRATER
    obs["sensor_mask"][:] = True
    obs["sensor_mask"][target] = False
    obs["terrain"][obs["terrain"] < 0] = PLAIN
    obs["terrain"][target] = -1
    frame = encoder.encode(obs)
    act = choose(planner.plan(frame), {unit.slot: Macro.EXPLORE}, spawn_target=0)
    assert act.units[unit.slot, 0] == A_EAST
    raw, *_ = env.step({agent: act.as_dict()})
    after = encoder.encode(raw[agent])
    evidence = observe_actions(frame.observation, act, after.observation)
    assert evidence.issued["move"] == 1 and evidence.observed["move"] == 0
    assert evidence.unconfirmed_moves == (unit.slot,)
    assert after.known_terrain[target] == CRATER


def test_shared_build_routes_keep_selected_code_and_revealed_costs():
    s = Scenario()
    s.rover(0, 6, 8)
    s.tile(6, 8)
    s.tile(7, 8)
    s.resources(metal=90, water=40, stage=3)
    s.params["cost_greenhouse_metal"] = 91
    s.params["cost_atmo_metal"] = 89
    s.planner = MacroPlanner(s.params)
    p = s.plan()
    assert p.mask[0, Macro.SOLAR] and not p.mask[0, Macro.GREENHOUSE]
    solar, atmo = (p.candidates[0][macro] for macro in (Macro.SOLAR, Macro.ATMO))
    assert solar.target == atmo.target and solar.distance == atmo.distance == 0
    assert solar.action == (A_BUILD_SOLAR, 1, 0)
    assert atmo.action == (A_BUILD_ATMO, 1, 0)
    assert atmo.metal == 89
    assert choose(p, {0: Macro.ATMO}).units[0].tolist() == [A_BUILD_ATMO, 1, 0]


def test_remembered_deposits_can_route_but_require_current_vision_to_mine():
    s = Scenario()
    s.rover(0, 8, 8)
    s.tile(8, 8)
    s.tile(9, 8, ORE)
    s.plan()
    s.obs["step"] = 1
    s.obs["sensor_mask"][9, 8] = False
    assert s.plan().candidates[0][Macro.ORE].action == (A_EAST, 0, 0)
    current_only = ObservationEncoder(s.agent, s.params, use_memory=False)
    assert not s.planner.plan(current_only.encode(s.obs)).mask[0, Macro.ORE]
    s.rover(0, 9, 8)
    assert not s.plan().mask[0, Macro.ORE]
    s.obs["step"] = 2
    s.obs["sensor_mask"][9, 8] = True
    assert s.plan().candidates[0][Macro.ORE].action == (A_MINE, 0, 0)


def test_partial_enemy_habitat_blocks_known_path_across_fog():
    s = Scenario()
    s.rover(0, 6, 8)
    s.tile(6, 8)
    s.tile(7, 8)
    s.tile(8, 8)
    s.tile(9, 8, ORE)
    assert s.plan().candidates[0][Macro.ORE].distance == 3
    s.building(0, 7, 8, team=1)
    s.obs["step"] = 1
    s.obs["sensor_mask"][7:9, 8:10] = False
    s.obs["sensor_mask"][8, 9] = True
    plan = s.plan()
    assert not plan.mask[0, Macro.ORE]
    assert not plan.mask[0, Macro.EXPLORE]
