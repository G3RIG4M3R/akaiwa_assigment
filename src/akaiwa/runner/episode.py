"""Match and game (best-of-N series) orchestration.

A *game* is best-of-N matches on the SAME map and hidden parameters (same
seed), with bots rotating seats between matches - the SPEC's fairness fix
for 3-player games, and what makes in-game parameter inference pay off.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np

from ..env import AkaiwaEnv
from ..kit import PROTOCOL_VERSION, obs_to_json
from ..params import EnvParams, revealed_dict
from ..replay import RecordEpisode
from .bot_process import BotProcess


def _noop(p: EnvParams) -> dict:
    return {"units": np.zeros((p.max_units, 3), dtype=np.int64),
            "spawn": np.zeros(p.max_buildings, dtype=np.int64)}


async def run_match(bot_paths: list[str], names: list[str], seed: int,
                    out: str | Path | None = None, fog: bool = True,
                    params: EnvParams | None = None,
                    soft_limit: float = 3.0, overage: float = 60.0,
                    log_dir: str | Path | None = None,
                    verbose: int = 1) -> dict:
    """One match. bot_paths[i] plays player_i. Returns a result dict."""
    num_teams = len(bot_paths)
    env = RecordEpisode(AkaiwaEnv(num_teams=num_teams, fog=fog, params=params))
    obs, infos = env.reset(seed=seed)
    st = env.env.state
    p = st.params
    env.replay["teams_meta"] = [
        {"agent": f"player_{i}", "name": names[i], "path": str(bot_paths[i])}
        for i in range(num_teams)]

    bots = [BotProcess(path, agent=f"player_{i}", soft_limit=soft_limit,
                       overage=overage, log_dir=log_dir)
            for i, path in enumerate(bot_paths)]

    rewards, first = {}, True
    try:
        # inside try: a failed start must still close the bots that did spawn
        started = await asyncio.gather(*(b.start() for b in bots),
                                       return_exceptions=True)
        for b, res in zip(bots, started):
            if isinstance(res, BaseException):
                b.frozen = True
                b.freeze_reason = f"failed to start: {res}"
        while env.env.agents:
            msgs = []
            for i, a in enumerate(env.env.possible_agents):
                msg = {"agent": a, "step": st.step,
                       "obs": obs_to_json(obs[a]),
                       "remainingOverageTime": round(bots[i].overage_left, 3)}
                if first:
                    msg["protocol"] = PROTOCOL_VERSION
                    msg["revealed_params"] = revealed_dict(p)
                msgs.append(msg)
            first = False
            responses = await asyncio.gather(
                *(bots[i].step(msgs[i]) for i in range(num_teams)))
            acts = {a: (responses[i] if responses[i] is not None else _noop(p))
                    for i, a in enumerate(env.env.possible_agents)}
            obs, rewards, term, trunc, infos = env.step(acts)
            if verbose >= 2 and st.step % 50 == 0:
                print(f"  step {st.step}: "
                      + " ".join(f"T{t.team}(s{t.stage},{t.tp}tp)" for t in st.teams))
    finally:
        await asyncio.gather(*(b.close({"done": True}) for b in bots),
                             return_exceptions=True)

    result = {
        "seed": seed, "steps": st.step, "winner": st.winner,
        "ranks": next((i["ranks"] for i in infos.values() if "ranks" in i), None),
        "rewards": [rewards.get(f"player_{i}", 0.0) for i in range(num_teams)],
        "teams": [{"stage": t.stage, "tp": t.tp, "alive": t.alive}
                  for t in st.teams],
        "frozen": {b.agent: b.freeze_reason for b in bots if b.frozen},
        "timing": {b.agent: {"max_step_s": round(b.max_step_time, 3),
                             "overage_left_s": round(b.overage_left, 1)}
                   for b in bots},
    }
    if out:
        env.replay["result"] = result
        result["replay"] = str(env.save(out))
    return result


async def run_game(bot_paths: list[str], seed: int, best_of: int = 3,
                   out_prefix: str | Path | None = None, **kwargs) -> dict:
    """Best-of-N series with seat rotation: in match m, player_i is played by
    bot (i + m) % n. Same seed => same map and hidden params every match."""
    n = len(bot_paths)
    names = [Path(pth).resolve().parent.name for pth in bot_paths]
    counts: dict[str, int] = {}
    for i, name in enumerate(names):  # two kits/main.py -> kit, kit-2
        counts[name] = counts.get(name, 0) + 1
        if counts[name] > 1:
            names[i] = f"{name}-{counts[name]}"
    wins = [0] * n
    total_reward = [0.0] * n
    matches = []
    for m in range(best_of):
        seat_bot = [(i + m) % n for i in range(n)]  # seat i -> bot index
        out = f"{out_prefix}_m{m}.json" if out_prefix else None
        res = await run_match([bot_paths[b] for b in seat_bot],
                              [names[b] for b in seat_bot],
                              seed=seed, out=out, **kwargs)
        res["seats"] = {f"player_{i}": names[seat_bot[i]] for i in range(n)}
        if res["winner"] is not None:
            wins[seat_bot[res["winner"]]] += 1
        for i in range(n):
            total_reward[seat_bot[i]] += res["rewards"][i]
        matches.append(res)
    order = sorted(range(n), key=lambda b: (wins[b], total_reward[b]),
                   reverse=True)
    return {"names": names, "wins": wins, "total_reward": total_reward,
            "game_winner": names[order[0]], "standings": [names[b] for b in order],
            "matches": matches}
