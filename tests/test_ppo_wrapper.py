import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "baselines" / "ppo"))

from wrappers import AkaiwaSoloEnv, MAP_PLANES, N_SCALARS, N_SLOT_ACTIONS  # noqa: E402


def test_solo_env_api_and_shapes():
    env = AkaiwaSoloEnv(num_teams=2, seed=0)
    obs = env.reset()
    n = env.p["map_size"]
    assert obs["map"].shape == (MAP_PLANES, n, n)
    assert obs["map"].dtype == np.float32
    assert obs["scalars"].shape == (N_SCALARS,)
    rng = np.random.default_rng(0)
    total = 0.0
    for _ in range(30):
        act = rng.integers(0, N_SLOT_ACTIONS, env.p["max_units"])
        obs, rew, done, info = env.step(act)
        total += rew
        assert not done
    assert obs["map"].shape == (MAP_PLANES, n, n)
    assert np.isfinite(total)


def test_solo_env_episode_terminates():
    env = AkaiwaSoloEnv(num_teams=2, seed=1)
    env.reset()
    noop = np.zeros(env.p["max_units"], dtype=np.int64)
    done, steps, info = False, 0, {}
    while not done:
        _obs, _rew, done, info = env.step(noop)
        steps += 1
        assert steps <= env.p["max_steps"]
    assert "tp" in info and "ranks" in info


def test_policy_forward_backward():
    torch = pytest.importorskip("torch")
    from policy import Policy

    env = AkaiwaSoloEnv(num_teams=2, seed=2)
    obs = env.reset()
    policy = Policy(map_size=env.p["map_size"], max_units=env.p["max_units"])
    mp = torch.as_tensor(np.stack([obs["map"]] * 3))
    sc = torch.as_tensor(np.stack([obs["scalars"]] * 3))
    act, logp, ent, val = policy.act(mp, sc)
    assert act.shape == (3, env.p["max_units"])
    assert logp.shape == ent.shape == val.shape == (3,)
    (-logp.mean() + val.mean()).backward()
    grads = [p.grad for p in policy.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_kit_agent_seat_swap():
    """The PPO kit must work from any seat, not just player_0."""
    torch = pytest.importorskip("torch")  # noqa: F841
    from policy import Policy

    env = AkaiwaSoloEnv(num_teams=3, seed=3)
    env.reset()
    obs1 = env.obs_raw["player_1"]

    sys.path.insert(0, str(Path(__file__).parent.parent / "baselines" / "ppo" / "kit"))
    import agent as kit_agent

    class NoLoadAgent(kit_agent.Agent):
        def __init__(self, agent_id, revealed):
            self.me = int(agent_id.split("_")[1])
            self.p = revealed
            self.codec = AkaiwaSoloEnv.__new__(AkaiwaSoloEnv)
            self.codec.p = revealed
            self.codec.num_teams = revealed["num_teams"]
            self.codec.spawn_target = 8
            self.policy = Policy(map_size=revealed["map_size"],
                                 max_units=revealed["max_units"])
            self.policy.eval()

    from akaiwa.params import revealed_dict
    a = NoLoadAgent("player_1", revealed_dict(env.env.state.params))
    actions = a.act(obs1, 60.0)
    assert actions["units"].shape == (env.p["max_units"], 3)
    assert actions["spawn"].shape == (env.p["max_buildings"],)
