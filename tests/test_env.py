import numpy as np
import pytest

from akaiwa import AkaiwaEnv, RecordEpisode
from akaiwa.params import (
    EnvParams, NUM_UNIT_ACTIONS, A_NORTH, A_EAST, A_SOUTH, A_WEST, A_MINE,
    A_TRANSFER, A_BEAM, A_BUILD_SOLAR, A_NOOP, ICE, PLAIN, HABITAT, SOLAR,
)


def noop_actions(env):
    p = env.state.params
    return {a: {"units": np.zeros((p.max_units, 3), dtype=int),
                "spawn": np.zeros(p.max_buildings, dtype=int)}
            for a in env.agents}


def unit_action(env, agent, slot, atype, dx=0, dy=0):
    acts = noop_actions(env)
    acts[agent]["units"][slot] = (atype, dx, dy)
    return acts


@pytest.mark.parametrize("num_teams", [2, 3, 4])
def test_full_random_match_runs(num_teams):
    env = AkaiwaEnv(num_teams=num_teams)
    obs, infos = env.reset(seed=1)
    rng = np.random.default_rng(1)
    p = env.state.params
    assert set(obs) == {f"player_{i}" for i in range(num_teams)}
    steps = 0
    while env.agents:
        acts = {a: {"units": np.stack([
                        rng.integers(0, NUM_UNIT_ACTIONS, p.max_units),
                        rng.integers(-1, 2, p.max_units),
                        rng.integers(-1, 2, p.max_units)], axis=1),
                    "spawn": rng.integers(0, 2, p.max_buildings)}
                for a in env.agents}
        obs, rewards, term, trunc, infos = env.step(acts)
        steps += 1
        assert steps <= p.max_steps
    assert all(0.0 <= r <= 1.0 for r in rewards.values())
    assert any(i.get("ranks") for i in infos.values())


def test_movement_and_energy():
    env = AkaiwaEnv(num_teams=2, params=EnvParams(move_cost=2))
    env.reset(seed=0)
    u = env.state.team_units(0)[0]
    x0, y0 = u.x, u.y
    e0 = env.state.teams[0].energy
    env.step(unit_action(env, "player_0", u.slot, A_SOUTH))
    assert (u.x, u.y) == (x0, y0 + 1)
    # economy adds habitat RTG energy after the move cost
    assert env.state.teams[0].energy == e0 - 2 + env.state.params.habitat_energy


def test_head_on_conflict_bounces_enemies():
    env = AkaiwaEnv(num_teams=2)
    env.reset(seed=0)
    st = env.state
    # craft the scenario: two enemy units flanking one empty plain tile
    a = st.team_units(0)[0]
    b = st.team_units(1)[0]
    a.x, a.y = 15, 16
    b.x, b.y = 17, 16
    st.terrain[14:20, 14:20] = PLAIN
    acts = noop_actions(env)
    acts["player_0"]["units"][a.slot] = (A_EAST, 0, 0)
    acts["player_1"]["units"][b.slot] = (A_WEST, 0, 0)
    env.step(acts)
    assert (a.x, a.y) == (15, 16)
    assert (b.x, b.y) == (17, 16)


def test_mine_and_transfer_and_refine():
    env = AkaiwaEnv(num_teams=2, params=EnvParams(ice_per_mine=3))
    env.reset(seed=0)
    st = env.state
    u = st.team_units(0)[0]
    st.terrain[u.x, u.y] = ICE
    env.step(unit_action(env, "player_0", u.slot, A_MINE))
    assert u.ice == 3
    # standing next to own habitat (start position) → transfer, refine 4:1
    u.ice = 8
    w0 = st.teams[0].water
    env.step(unit_action(env, "player_0", u.slot, A_TRANSFER))
    assert u.ice == 0
    assert st.teams[0].water == w0 + 2
    assert st.teams[0].raw_ice == 0


def test_build_solar_costs_metal_and_stage_gates_greenhouse():
    env = AkaiwaEnv(num_teams=2)
    env.reset(seed=0)
    st = env.state
    u = st.team_units(0)[0]
    # build west: east of the first rover is its own habitat tile
    st.terrain[u.x - 1, u.y] = PLAIN
    m0 = st.teams[0].metal
    env.step(unit_action(env, "player_0", u.slot, A_BUILD_SOLAR, -1, 0))
    solars = st.team_buildings(0, SOLAR)
    assert len(solars) == 1 and (solars[0].x, solars[0].y) == (u.x - 1, u.y)
    assert st.teams[0].metal == m0 - st.params.cost_solar_metal
    # greenhouse requires stage 2
    from akaiwa.params import A_BUILD_GREENHOUSE, GREENHOUSE
    st.teams[0].metal, st.teams[0].water = 100, 100
    st.terrain[u.x, u.y + 1] = PLAIN
    env.step(unit_action(env, "player_0", u.slot, A_BUILD_GREENHOUSE, 0, 1))
    assert not st.team_buildings(0, GREENHOUSE)
    st.teams[0].stage = 2
    env.step(unit_action(env, "player_0", u.slot, A_BUILD_GREENHOUSE, 0, 1))
    assert len(st.team_buildings(0, GREENHOUSE)) == 1


def test_spawn_rover():
    env = AkaiwaEnv(num_teams=2)
    env.reset(seed=0)
    st = env.state
    st.teams[0].metal = 50
    n0 = len(st.team_units(0))
    acts = noop_actions(env)
    hab = st.team_buildings(0, HABITAT)[0]
    acts["player_0"]["spawn"][hab.slot] = 1
    env.step(acts)
    assert len(st.team_units(0)) == n0 + 1
    assert st.teams[0].metal == 50 - st.params.cost_rover_metal


def test_beam_kills_and_domination_victory():
    env = AkaiwaEnv(num_teams=2, params=EnvParams(beam_cost=1, beam_range=5))
    env.reset(seed=0)
    st = env.state
    u = st.team_units(0)[0]
    hab1 = st.team_buildings(1, HABITAT)[0]
    u.x, u.y = hab1.x - 2, hab1.y  # in beam range of enemy habitat
    st.teams[0].energy = 500
    steps = 0
    while st.team_buildings(1, HABITAT) and steps < 20:
        env.step(unit_action(env, "player_0", u.slot, A_BEAM, 2, 0))
        steps += 1
    assert not st.teams[1].alive
    assert st.done and st.winner == 0
    assert not env.agents


def test_fog_hides_enemy_but_not_self():
    env = AkaiwaEnv(num_teams=2, fog=True)
    obs, _ = env.reset(seed=0)
    o = obs["player_0"]
    assert o["units_mask"][0].sum() == 2       # sees own two rovers
    assert o["units_mask"][1].sum() == 0       # enemy spawn is across the map
    assert (o["terrain"] == -1).any()          # some tiles unseen
    full = AkaiwaEnv(num_teams=2, fog=False)
    obs2, _ = full.reset(seed=0)
    assert (obs2["player_0"]["terrain"] != -1).all()


def test_replay_roundtrip(tmp_path):
    import json
    env = RecordEpisode(AkaiwaEnv(num_teams=2))
    env.reset(seed=0)
    for _ in range(5):
        env.step(noop_actions(env.env))
    path = env.save(tmp_path / "r.json")
    data = json.loads(path.read_text())
    assert data["engine"] == "akaiwa"
    assert len(data["states"]) == 6 and len(data["actions"]) == 5
    assert np.asarray(data["terrain"]).shape == (32, 32)
