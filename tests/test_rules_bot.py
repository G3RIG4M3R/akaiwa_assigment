import numpy as np
import pytest

from akaiwa import AkaiwaEnv
from akaiwa.bots import RulesBot
from akaiwa.params import NUM_UNIT_ACTIONS


def play(seed, mirror=False):
    env = AkaiwaEnv(num_teams=2)
    obs, infos = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    p = env.state.params
    bots = {a: RulesBot(a, infos[a]["revealed_params"], seed=i)
            for i, a in enumerate(env.agents) if a == "player_0" or mirror}
    while env.agents:
        acts = {}
        for a in env.agents:
            if a in bots:
                acts[a] = bots[a].act(obs[a])
            else:
                acts[a] = {"units": np.stack(
                    [rng.integers(0, NUM_UNIT_ACTIONS, p.max_units),
                     rng.integers(-1, 2, p.max_units),
                     rng.integers(-1, 2, p.max_units)], axis=1),
                    "spawn": rng.integers(0, 2, p.max_buildings)}
        obs, *_ = env.step(acts)
        for t in env.state.teams:  # engine invariant: no energy overdraft
            assert t.energy >= 0, f"negative energy at step {env.state.step}"
    return env.state


@pytest.mark.parametrize("seed", [0, 2, 4])
def test_rules_bot_beats_random(seed):
    st = play(seed)
    assert st.winner == 0


def test_rules_bot_mirror_terraforms():
    st = play(0, mirror=True)
    assert all(t.stage >= 2 for t in st.teams)
    assert any(t.stage == 3 for t in st.teams)
    # greenhouse economy ran: TP well above the habitat trickle alone
    assert max(t.tp for t in st.teams) > st.step + 100
