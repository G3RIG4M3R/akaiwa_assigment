"""CleanRL-style PPO for Akaiwa (self-contained: torch + numpy only).

    python train.py --total-steps 3000000 --num-envs 8

Writes model.pt (checkpointed every update) and log.csv. On Colab a T4 or
even CPU runs this; ~2-4M steps is the phase-5 gate budget (~2 h).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from policy import Policy
from wrappers import AkaiwaSoloEnv, N_SLOT_ACTIONS  # noqa: F401


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-steps", type=int, default=2_000_000)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--num-steps", type=int, default=256, help="rollout length")
    ap.add_argument("--lr", type=float, default=2.5e-4)
    # 1024-step episodes: gamma 0.999 keeps the terminal win bonus visible
    # from the early game (0.995 would discount it to ~1% by step 900)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--num-teams", type=int, default=2)
    ap.add_argument("--no-fog", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="model.pt")
    ap.add_argument("--log", default="log.csv")
    ap.add_argument("--resume", default=None, help="load weights before training")
    return ap.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")

    envs = [AkaiwaSoloEnv(num_teams=args.num_teams, fog=not args.no_fog,
                          seed=args.seed * 1000 + i)
            for i in range(args.num_envs)]
    obs = [e.reset() for e in envs]
    map_size = obs[0]["map"].shape[1]
    max_units = envs[0].p["max_units"]

    policy = Policy(map_size=map_size, max_units=max_units).to(device)
    if args.resume:
        policy.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"resumed from {args.resume}")
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    B, T = args.num_envs, args.num_steps
    b_map = torch.zeros((T, B, *obs[0]["map"].shape), device=device)
    b_scal = torch.zeros((T, B, len(obs[0]["scalars"])), device=device)
    b_act = torch.zeros((T, B, max_units), dtype=torch.long, device=device)
    b_logp = torch.zeros((T, B), device=device)
    b_rew = torch.zeros((T, B), device=device)
    b_done = torch.zeros((T, B), device=device)
    b_val = torch.zeros((T, B), device=device)

    log_path = Path(args.log)
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["global_step", "sps", "ep_return", "ep_tp", "ep_stage", "loss"])

    global_step = 0
    ep_returns, ep_tps, ep_stages = [], [], []
    run_return = np.zeros(B)
    t_start = time.time()
    next_done = torch.zeros(B, device=device)

    while global_step < args.total_steps:
        for t in range(T):
            mp = torch.as_tensor(
                np.stack([o["map"] for o in obs]), device=device)
            sc = torch.as_tensor(
                np.stack([o["scalars"] for o in obs]), device=device)
            with torch.no_grad():
                act, logp, _, val = policy.act(mp, sc)
            b_map[t], b_scal[t], b_act[t] = mp, sc, act
            b_logp[t], b_val[t], b_done[t] = logp, val, next_done

            acts_np = act.cpu().numpy()
            dones = np.zeros(B, dtype=np.float32)
            for i, env in enumerate(envs):
                o, r, d, info = env.step(acts_np[i])
                b_rew[t, i] = r
                run_return[i] += r
                if d:
                    ep_returns.append(run_return[i])
                    ep_tps.append(info["tp"])
                    ep_stages.append(info["stage"])
                    run_return[i] = 0.0
                    o = env.reset()
                    dones[i] = 1.0
                obs[i] = o
            next_done = torch.as_tensor(dones, device=device)
            global_step += B

        with torch.no_grad():
            mp = torch.as_tensor(np.stack([o["map"] for o in obs]), device=device)
            sc = torch.as_tensor(np.stack([o["scalars"] for o in obs]), device=device)
            _, next_val = policy.forward(mp, sc)
            adv = torch.zeros_like(b_rew)
            lastgae = torch.zeros(B, device=device)
            for t in reversed(range(T)):
                nextnonterm = 1.0 - (next_done if t == T - 1 else b_done[t + 1])
                nextval = next_val if t == T - 1 else b_val[t + 1]
                delta = b_rew[t] + args.gamma * nextval * nextnonterm - b_val[t]
                lastgae = delta + args.gamma * args.gae_lambda * nextnonterm * lastgae
                adv[t] = lastgae
            ret = adv + b_val

        f_map = b_map.flatten(0, 1)
        f_scal = b_scal.flatten(0, 1)
        f_act = b_act.flatten(0, 1)
        f_logp = b_logp.flatten(0, 1)
        f_adv = adv.flatten(0, 1)
        f_ret = ret.flatten(0, 1)
        n = B * T
        idx = np.arange(n)
        last_loss = 0.0
        for _ in range(args.epochs):
            np.random.shuffle(idx)
            for mb in np.array_split(idx, args.minibatches):
                mb = torch.as_tensor(mb, device=device)
                _, logp, ent, val = policy.act(
                    f_map[mb], f_scal[mb], action=f_act[mb])
                ratio = (logp - f_logp[mb]).exp()
                madv = f_adv[mb]
                madv = (madv - madv.mean()) / (madv.std() + 1e-8)
                pg = torch.max(-madv * ratio,
                               -madv * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                vloss = 0.5 * ((val - f_ret[mb]) ** 2).mean()
                loss = pg - args.ent_coef * ent.mean() + args.vf_coef * vloss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                opt.step()
                last_loss = float(loss.item())

        torch.save(policy.state_dict(), args.out)
        sps = int(global_step / (time.time() - t_start))
        if ep_returns:
            mret = float(np.mean(ep_returns[-20:]))
            mtp = float(np.mean(ep_tps[-20:]))
            mstage = float(np.mean(ep_stages[-20:]))
        else:
            mret = mtp = mstage = float("nan")
        print(f"step {global_step:>9,} | {sps:>5} sps | "
              f"return {mret:7.2f} | tp {mtp:6.0f} | stage {mstage:.2f}")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [global_step, sps, f"{mret:.3f}", f"{mtp:.1f}",
                 f"{mstage:.2f}", f"{last_loss:.4f}"])

    print(f"done. weights: {args.out}, log: {args.log}")


if __name__ == "__main__":
    main()
