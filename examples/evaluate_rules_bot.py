"""Balance validation: rules bot vs random, and rules bot mirror matches.

Usage: python examples/evaluate_rules_bot.py [num_seeds]
Reports win rates and terraforming milestones (the SPEC balance target:
colonization around step 300-380 for two competent bots).
"""

import sys

import numpy as np

from akaiwa import AkaiwaEnv
from akaiwa.bots import RulesBot
from akaiwa.params import NUM_UNIT_ACTIONS


def random_action(env, rng):
    p = env.state.params
    return {"units": np.stack([rng.integers(0, NUM_UNIT_ACTIONS, p.max_units),
                               rng.integers(-1, 2, p.max_units),
                               rng.integers(-1, 2, p.max_units)], axis=1),
            "spawn": rng.integers(0, 2, p.max_buildings)}


def play(seed, opponents="random", num_teams=2, aggressive=False):
    """opponents: 'random' (player_1.. random) or 'mirror' (all RulesBot)."""
    env = AkaiwaEnv(num_teams=num_teams)
    obs, infos = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    bots = {}
    for a in env.agents:
        if a == "player_0" or opponents == "mirror":
            bots[a] = RulesBot(a, infos[a]["revealed_params"],
                               seed=seed + int(a.split("_")[1]),
                               aggressive=aggressive)
    milestones = {a: {} for a in env.agents}
    ranks = None
    while env.agents:
        acts = {a: (bots[a].act(obs[a]) if a in bots else random_action(env, rng))
                for a in env.agents}
        obs, rewards, term, trunc, infos = env.step(acts)
        st = env.state
        for i, t in enumerate(st.teams):
            a = f"player_{i}"
            for s in (2, 3):
                if t.stage >= s and f"stage{s}" not in milestones[a]:
                    milestones[a][f"stage{s}"] = st.step
        if any("ranks" in i for i in infos.values()):
            ranks = next(i["ranks"] for i in infos.values() if "ranks" in i)
    st = env.state
    return {"winner": st.winner, "steps": st.step, "ranks": ranks,
            "milestones": milestones,
            "tp": [t.tp for t in st.teams], "stage": [t.stage for t in st.teams],
            "hidden": {k: getattr(st.params, k) for k in
                       ("move_cost", "solar_efficiency", "sensor_range")}}


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5

    print("=== rules bot (player_0) vs random ===")
    wins = 0
    for s in range(seeds):
        r = play(s, "random")
        wins += r["winner"] == 0
        print(f"seed {s}: winner={r['winner']} steps={r['steps']} "
              f"tp={r['tp']} stage={r['stage']} "
              f"m0={r['milestones']['player_0']} hidden={r['hidden']}")
    print(f"win rate: {wins}/{seeds}\n")

    print("=== rules bot mirror (2 teams) ===")
    for s in range(seeds):
        r = play(s, "mirror")
        print(f"seed {s}: winner={r['winner']} steps={r['steps']} "
              f"tp={r['tp']} stage={r['stage']} "
              f"m0={r['milestones']['player_0']} hidden={r['hidden']}")

    print("\n=== rules bot mirror (4 teams, aggressive) ===")
    r = play(0, "mirror", num_teams=4, aggressive=True)
    print(f"winner={r['winner']} steps={r['steps']} tp={r['tp']} "
          f"stage={r['stage']} ranks={r['ranks']}")


if __name__ == "__main__":
    main()
