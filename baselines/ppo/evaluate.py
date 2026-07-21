"""Evaluate trained PPO weights vs the scripted RulesBot.

    python evaluate.py --model model.pt --episodes 20
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from policy import Policy
from wrappers import AkaiwaSoloEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.pt")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--num-teams", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    env = AkaiwaSoloEnv(num_teams=args.num_teams, seed=args.seed)
    obs = env.reset()
    policy = Policy(map_size=obs["map"].shape[1], max_units=env.p["max_units"])
    policy.load_state_dict(torch.load(args.model, map_location="cpu"))
    policy.eval()

    wins, tps, stages = 0, [], []
    for ep in range(args.episodes):
        done, info = False, {}
        while not done:
            with torch.no_grad():
                mp = torch.as_tensor(obs["map"]).unsqueeze(0)
                sc = torch.as_tensor(obs["scalars"]).unsqueeze(0)
                logits, _ = policy.forward(mp, sc)
                act = logits.argmax(-1).squeeze(0).numpy()  # greedy at eval
            obs, _r, done, info = env.step(act)
        won = info.get("winner") == 0
        wins += won
        tps.append(info["tp"])
        stages.append(info["stage"])
        print(f"ep {ep}: {'WIN ' if won else 'loss'} "
              f"tp={info['tp']:.0f} stage={info['stage']:.0f}")
        obs = env.reset()

    print(f"\nwin rate vs RulesBot: {wins}/{args.episodes} "
          f"({100 * wins / args.episodes:.0f}%) | "
          f"mean tp {np.mean(tps):.0f} | mean stage {np.mean(stages):.2f}")


if __name__ == "__main__":
    main()
