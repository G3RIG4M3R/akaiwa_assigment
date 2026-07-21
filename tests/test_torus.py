import numpy as np

from akaiwa import AkaiwaEnv
from akaiwa.params import A_BEAM, A_WEST, EnvParams, PLAIN


def noop_actions(env):
    p = env.state.params
    return {a: {"units": np.zeros((p.max_units, 3), dtype=int),
                "spawn": np.zeros(p.max_buildings, dtype=int)}
            for a in env.agents}


def test_movement_wraps_across_seam():
    env = AkaiwaEnv(num_teams=2)
    env.reset(seed=0)
    st = env.state
    n = st.params.map_size
    u = st.team_units(0)[0]
    u.x, u.y = 0, 12
    st.terrain[n - 1, 12] = PLAIN
    st.terrain[0, 12] = PLAIN
    acts = noop_actions(env)
    acts["player_0"]["units"][u.slot] = (A_WEST, 0, 0)
    env.step(acts)
    assert (u.x, u.y) == (n - 1, 12)


def test_vision_wraps_across_seam():
    env = AkaiwaEnv(num_teams=2, params=EnvParams(sensor_range=3))
    env.reset(seed=0)
    st = env.state
    n = st.params.map_size
    u = st.team_units(0)[0]
    u.x, u.y = 0, 0
    mask = env._vision(0)
    assert mask[n - 1, n - 1]  # diagonal neighbour across both seams
    assert mask[n - 2, 0]


def test_beam_wraps_across_seam():
    env = AkaiwaEnv(num_teams=2,
                    params=EnvParams(beam_cost=1, beam_range=4))
    env.reset(seed=0)
    st = env.state
    n = st.params.map_size
    a = st.team_units(0)[0]
    b = st.team_units(1)[0]
    a.x, a.y = 1, 10
    b.x, b.y = n - 1, 10   # 2 tiles away across the seam
    st.teams[0].energy = 100
    hp0 = b.hp
    acts = noop_actions(env)
    acts["player_0"]["units"][a.slot] = (A_BEAM, -2, 0)
    env.step(acts)
    assert b.hp < hp0


def test_default_match_length_is_1024():
    assert EnvParams().max_steps == 1024
