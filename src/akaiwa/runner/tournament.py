"""Single-elimination bracket tournament.

Flow: collect submitted kits (zip archives or folders) into one directory
and run

    akaiwa bracket submissions/ -o tournament/ --seeds 3 --seed 42

Each bracket pairing is a best-of-3 on THREE DIFFERENT map seeds (seats swap
between games; which side takes the extra seat in an odd-length series is
randomized per pairing). tournament.json is rewritten atomically after every
game, so the viewer (`?tournament=...`) live-updates the bracket while games
run. Byes exist only in round 1 (the field is padded to a power of two), so
no team can advance twice without playing. A game that crashes the runner is
recorded as an error and scored as a draw; the bracket always finishes.

Zip archives are extracted (fresh, every run) into <out_dir>/kits/, never
into the submissions directory, so submissions can be mounted read-only.
"""

from __future__ import annotations

import asyncio
import json
import os
import zipfile
from pathlib import Path

import numpy as np

from .episode import run_match

MAX_EXTRACTED_MB = 500  # per-kit decompression-bomb budget
MAX_ZIP_MEMBERS = 5000


def _safe_extract(zip_path: Path, target: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_MEMBERS:
            raise SystemExit(
                f"{zip_path.name}: {len(infos)} members exceeds the "
                f"{MAX_ZIP_MEMBERS} limit")
        total_mb = sum(i.file_size for i in infos) / 1e6
        if total_mb > MAX_EXTRACTED_MB:
            raise SystemExit(
                f"{zip_path.name}: decompresses to {total_mb:.0f} MB, "
                f"limit is {MAX_EXTRACTED_MB} MB")
        zf.extractall(target)


def discover_players(subs_dir: str | Path,
                     work_dir: str | Path) -> dict[str, Path]:
    """name -> main.py path. Kit folders are used in place; zip archives are
    extracted (fresh) into work_dir. A name collision between a folder and a
    zip, or two entries whose kits lack a usable main.py, fails loudly."""
    subs_dir = Path(subs_dir)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    roots: dict[str, Path] = {}
    for d in sorted(p for p in subs_dir.iterdir() if p.is_dir()):
        roots[d.name] = d
    for z in sorted(subs_dir.glob("*.zip")):
        if z.stem in roots:
            raise SystemExit(
                f"submission name collision: both a folder and a zip are "
                f"named {z.stem!r}")
        target = work_dir / z.stem
        if target.exists():  # always re-extract: stale kits must never play
            import shutil
            shutil.rmtree(target)
        _safe_extract(z, target)
        roots[z.stem] = target

    players: dict[str, Path] = {}
    for name, root in sorted(roots.items()):
        direct = root / "main.py"
        nested = sorted(root.glob("*/main.py"))
        if direct.exists():
            players[name] = direct
        elif len(nested) == 1:
            players[name] = nested[0]
        elif len(nested) > 1:
            raise SystemExit(
                f"{name}: multiple main.py candidates "
                f"({[str(p) for p in nested]}); fix the kit layout")
        else:
            print(f"warning: {name} has no main.py, skipping")
    return players


def _first_round_pairs(order: list[str]) -> list[tuple[str, str | None]]:
    """Pad the field to a power of two; the first (pot - n) entrants get
    round-1 byes, so later rounds always have even, bye-free fields."""
    n = len(order)
    pot = 1
    while pot < n:
        pot *= 2
    byes = pot - n
    pairs: list[tuple[str, str | None]] = [(order[i], None) for i in range(byes)]
    rest = order[byes:]
    pairs += [(rest[i], rest[i + 1]) for i in range(0, len(rest), 2)]
    return pairs


def _round_pairs(entrants: list[str]) -> list[tuple[str, str | None]]:
    return [(entrants[i], entrants[i + 1] if i + 1 < len(entrants) else None)
            for i in range(0, len(entrants), 2)]


async def run_bracket(subs_dir: str | Path, out_dir: str | Path,
                      num_seeds: int = 3, seed: int = 42,
                      play_all: bool = False, log_dir=None,
                      **match_kwargs) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    players = discover_players(subs_dir, out_dir / "kits")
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
        tmp = out_dir / "tournament.json.tmp"
        with open(tmp, "w") as f:
            json.dump(tournament, f, indent=1)
        os.replace(tmp, out_dir / "tournament.json")  # atomic for pollers

    entrants = order
    rnd = 0
    while len(entrants) > 1:
        pairs = _first_round_pairs(entrants) if rnd == 0 else _round_pairs(entrants)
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
            if p2 is None:  # bye (round 1 only, by construction)
                next_entrants.append(p1)
                continue
            totals = {p1: 0.0, p2: 0.0}
            flip = int(rng.integers(0, 2))  # who takes the extra odd seat
            for g, mseed in enumerate(map_seeds):
                decided = (not play_all
                           and max(match["score"]) >= wins_needed)
                if decided:
                    break
                seat_bots = [p1, p2] if (g + flip) % 2 == 0 else [p2, p1]
                replay_name = f"{match['id']}_g{g}.json"
                game_log = (Path(log_dir) / f"{match['id']}_g{g}"
                            if log_dir else None)
                try:
                    res = await run_match(
                        [str(players[b]) for b in seat_bots], seat_bots,
                        seed=mseed, out=out_dir / replay_name,
                        log_dir=game_log, **match_kwargs)
                except Exception as e:  # noqa: BLE001 - the show must go on
                    print(f"  {match['id']} game {g} errored: {e!r}; "
                          f"scored as a draw")
                    match["games"].append(
                        {"seed": mseed, "replay": None, "winner": None,
                         "steps": 0, "frozen": {}, "error": str(e)})
                    save()
                    continue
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
            elif totals[p1] != totals[p2]:
                # placement-reward tiebreak (encodes stage/TP/resource rank)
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