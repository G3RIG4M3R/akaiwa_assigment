import numpy as np

from akaiwa import AkaiwaEnv
from akaiwa.params import A_BEAM, EnvParams, HABITAT


def _noop(env):
    p = env.state.params
    return {a: {"units": np.zeros((p.max_units, 3), dtype=int),
                "spawn": np.zeros(p.max_buildings, dtype=int)}
            for a in env.agents}


def test_beams_have_no_friendly_fire():
    env = AkaiwaEnv(num_teams=2, params=EnvParams(beam_cost=1, beam_range=5))
    env.reset(seed=0)
    st = env.state
    shooter, ally = st.team_units(0)
    hab = st.team_buildings(0, HABITAT)[0]
    # ally and own habitat inside the blast, enemy absent
    shooter.x, shooter.y = hab.x - 2, hab.y
    ally.x, ally.y = hab.x - 1, hab.y
    st.teams[0].energy = 100
    ally_hp, hab_hp = ally.hp, hab.hp
    acts = _noop(env)
    acts["player_0"]["units"][shooter.slot] = (A_BEAM, 2, 0)
    env.step(acts)
    assert ally.hp == ally_hp
    assert hab.hp == hab_hp


def test_beams_still_damage_enemies():
    env = AkaiwaEnv(num_teams=2, params=EnvParams(beam_cost=1, beam_range=5))
    env.reset(seed=0)
    st = env.state
    a = st.team_units(0)[0]
    b = st.team_units(1)[0]
    b.x, b.y = a.x + 2, a.y
    st.teams[0].energy = 100
    hp0 = b.hp
    acts = _noop(env)
    acts["player_0"]["units"][a.slot] = (A_BEAM, 2, 0)
    env.step(acts)
    assert b.hp < hp0
