"""Phase-1 smoke test: random-vs-random match, writes a replay JSON.

Usage: python examples/random_match.py [num_teams] [seed]
"""

import sys

import numpy as np

from akaiwa import AkaiwaEnv, RecordEpisode
from akaiwa.params import NUM_UNIT_ACTIONS


def random_actions(env: AkaiwaEnv, rng: np.random.Generator) -> dict:
    p = env.state.params
    acts = {}
    for agent in env.agents:
        units = np.stack([
            rng.integers(0, NUM_UNIT_ACTIONS, size=p.max_units),
            rng.integers(-1, 2, size=p.max_units),
            rng.integers(-1, 2, size=p.max_units),
        ], axis=1)
        spawn = rng.integers(0, 2, size=p.max_buildings)
        acts[agent] = {"units": units, "spawn": spawn}
    return acts


def main():
    num_teams = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    rng = np.random.default_rng(seed)

    env = RecordEpisode(AkaiwaEnv(num_teams=num_teams))
    obs, infos = env.reset(seed=seed)
    steps, rewards = 0, {}
    while env.env.agents:
        obs, rewards, term, trunc, infos = env.step(random_actions(env.env, rng))
        steps += 1
    out = env.save("replays/random_match.json")

    st = env.env.state
    print(f"match over after {steps} steps, winner: {st.winner}")
    for t in st.teams:
        print(f"  team {t.team}: alive={t.alive} stage={t.stage} tp={t.tp} "
              f"energy={t.energy} water={t.water} metal={t.metal}")
    print(f"replay: {out}")


if __name__ == "__main__":
    main()
