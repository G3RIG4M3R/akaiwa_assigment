"""Single-elimination bracket tournament for the watch party.

Flow: students upload zipped kits to Canvas; you drop the downloaded zips
(or unzipped folders) into one directory and run

    akaiwa bracket submissions/ -o party/ --seeds 3 --seed 42

Each bracket pairing is a best-of-3 on THREE DIFFERENT map seeds (seats swap
between games). tournament.json is rewritten after every game, so the viewer
(`?tournament=...`) live-updates the bracket during the party. All replays
land next to it.
"""

from __future__ import annotations

import asyncio
import json
import zipfile
from pathlib import Path

import numpy as np

from .episode import run_match


def _extract_zips(subs_dir: Path):
    for z in sorted(subs_dir.glob("*.zip")):
        target = subs_dir / z.stem
        if target.exists():
            continue
        with zipfile.ZipFile(z) as zf:
            zf.extractall(target)


def discover_players(subs_dir: str | Path) -> dict[str, Path]:
    """name -> main.py path. Accepts folders and Canvas zip downloads; a
    kit's main.py may sit at the folder root or one level deeper (zips often
    wrap an inner folder)."""
    subs_dir = Path(subs_dir)
    _extract_zips(subs_dir)
    players: dict[str, Path] = {}
    for d in sorted(p for p in subs_dir.iterdir() if p.is_dir()):
        direct = d / "main.py"
        nested = sorted(d.glob("*/main.py"))
        main = direct if direct.exists() else (nested[0] if nested else None)
        if main is not None:
            players[d.name] = main
    return players


def _round_pairs(entrants: list[str | None]) -> list[tuple[str, str | None]]:
    return [(entrants[i], entrants[i + 1] if i + 1 < len(entrants) else None)
            for i in range(0, len(entrants), 2)]


async def run_bracket(subs_dir: str | Path, out_dir: str | Path,
                      num_seeds: int = 3, seed: int = 42,
                      play_all: bool = False, **match_kwargs) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    players = discover_players(subs_dir)
    if len(players) < 2:
        raise SystemExit(f"need >=2 kits in {subs_dir}, found {len(players)}")

    rng = np.random.default_rng(seed)
    order = list(players)
    rng.shuffle(order)
    map_seeds = [int(s) for s in rng.integers(0, 1_000_000, size=num_seeds)]
    wins_needed = num_seeds // 2 + 1

    tournament: dict = {
        "name": Path(subs_dir).name,
        "seed": seed,
        "map_seeds": map_seeds,
        "players": order,
        "rounds": [],
        "champion": None,
    }

    def save():
        with open(out_dir / "tournament.json", "w") as f:
            json.dump(tournament, f, indent=1)

    entrants = order
    rnd = 0
    while len(entrants) > 1:
        pairs = _round_pairs(entrants)
        round_matches = []
        for m, (p1, p2) in enumerate(pairs):
            round_matches.append({"id": f"r{rnd}m{m}", "p1": p1, "p2": p2,
                                  "games": [], "score": [0, 0],
                                  "winner": p2 is None and p1 or None})
        tournament["rounds"].append(round_matches)
        save()

        next_entrants = []
        for m, match in enumerate(round_matches):
            p1, p2 = match["p1"], match["p2"]
            if p2 is None:  # bye
                next_entrants.append(p1)
                continue
            totals = {p1: 0.0, p2: 0.0}
            for g, mseed in enumerate(map_seeds):
                decided = (not play_all
                           and max(match["score"]) >= wins_needed)
                if decided:
                    break
                seat_bots = [p1, p2] if g % 2 == 0 else [p2, p1]
                replay_name = f"{match['id']}_g{g}.json"
                res = await run_match(
                    [str(players[b]) for b in seat_bots], seat_bots,
                    seed=mseed, out=out_dir / replay_name, **match_kwargs)
                winner_bot = (seat_bots[res["winner"]]
                              if res["winner"] is not None else None)
                for i, b in enumerate(seat_bots):
                    totals[b] += res["rewards"][i]
                match["games"].append(
                    {"seed": mseed, "replay": replay_name,
                     "winner": winner_bot, "steps": res["steps"],
                     "frozen": res["frozen"]})
                if winner_bot == p1:
                    match["score"][0] += 1
                elif winner_bot == p2:
                    match["score"][1] += 1
                save()
            if match["score"][0] != match["score"][1]:
                match["winner"] = p1 if match["score"][0] > match["score"][1] else p2
            elif totals[p1] != totals[p2]:  # all draws / split: shaped tiebreak
                match["winner"] = p1 if totals[p1] > totals[p2] else p2
            else:
                match["winner"] = [p1, p2][int(rng.integers(0, 2))]
            next_entrants.append(match["winner"])
            save()
        entrants = next_entrants
        rnd += 1

    tournament["champion"] = entrants[0]
    save()
    return tournament
