"""The `akaiwa` command.

Match mode:
    akaiwa kits/starter/main.py kits/rules/main.py \
        --seed 42 --best-of 3 -o replays/game

Bracket tournament mode (zip archives or kit folders):
    akaiwa bracket submissions/ -o tournament/ --seeds 3 --seed 42

Submission check:
    akaiwa validate teamname.zip
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys


def bracket_main(argv):
    from .tournament import run_bracket

    ap = argparse.ArgumentParser(
        prog="akaiwa bracket",
        description="Single-elimination bracket tournament. Each pairing is "
                    "a best-of-N on N different map seeds, seats swapping.")
    ap.add_argument("submissions", help="dir of kit folders and/or zip archives")
    ap.add_argument("-o", "--out", required=True,
                    help="output dir (tournament.json + replays)")
    ap.add_argument("--seeds", type=int, default=3,
                    help="games per pairing, each on its own map seed (default 3)")
    ap.add_argument("--seed", type=int, default=42, help="tournament seed")
    ap.add_argument("--play-all", action="store_true",
                    help="play every game even after the pairing is decided")
    ap.add_argument("--soft-limit", type=float, default=3.0)
    ap.add_argument("--overage", type=float, default=60.0)
    args = ap.parse_args(argv)

    t = asyncio.run(run_bracket(
        args.submissions, args.out, num_seeds=args.seeds, seed=args.seed,
        play_all=args.play_all, soft_limit=args.soft_limit,
        overage=args.overage, log_dir=f"{args.out}/logs"))
    for r, matches in enumerate(t["rounds"]):
        for m in matches:
            print(f"round {r}: {m['p1']} vs {m['p2'] or '(bye)'} "
                  f"-> {m['winner']} ({m['score'][0]}-{m['score'][1]})")
    print(f"\nchampion: {t['champion']}")
    print(f"bracket + replays: {args.out}/  (open the viewer with "
          f"?tournament=.../tournament.json)")


def validate_main(argv):
    from .validate import validate

    ap = argparse.ArgumentParser(
        prog="akaiwa validate",
        description="Check a submission zip/folder: structure, protocol, "
                    "both seats, timing. Run inside the eval Docker image.")
    ap.add_argument("submission", help="path to teamname.zip or a kit folder")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--soft-limit", type=float, default=3.0)
    args = ap.parse_args(argv)
    raise SystemExit(validate(args.submission, steps=args.steps,
                              soft_limit=args.soft_limit))


def main(argv=None):
    from .episode import run_game

    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "bracket":
        return bracket_main(argv[1:])
    if argv and argv[0] == "validate":
        return validate_main(argv[1:])
    ap = argparse.ArgumentParser(
        prog="akaiwa",
        description="Project Akaiwa match runner (2-4 bots, best-of-N series)")
    ap.add_argument("bots", nargs="+", help="paths to bot main.py files (2-4)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--best-of", type=int, default=3,
                    help="matches per game, seats rotate (default 3)")
    ap.add_argument("-o", "--out", default=None,
                    help="replay path prefix (writes <prefix>_mN.json)")
    ap.add_argument("--no-fog", action="store_true",
                    help="full observability (debugging)")
    ap.add_argument("--soft-limit", type=float, default=3.0,
                    help="free seconds per step (default 3)")
    ap.add_argument("--overage", type=float, default=60.0,
                    help="overage bank seconds per match (default 60)")
    ap.add_argument("--log-dir", default=None,
                    help="directory for per-agent stderr logs")
    ap.add_argument("-v", "--verbose", action="count", default=1)
    args = ap.parse_args(argv)

    if not 2 <= len(args.bots) <= 4:
        ap.error("need 2-4 bots")

    result = asyncio.run(run_game(
        args.bots, seed=args.seed, best_of=args.best_of,
        out_prefix=args.out, fog=not args.no_fog,
        soft_limit=args.soft_limit, overage=args.overage,
        log_dir=args.log_dir, verbose=args.verbose))

    for m, res in enumerate(result["matches"]):
        seats = ", ".join(f"{a}={n}" for a, n in res["seats"].items())
        wname = (res["seats"][f"player_{res['winner']}"]
                 if res["winner"] is not None else "draw")
        line = f"match {m}: winner={wname} steps={res['steps']} ({seats})"
        if res["frozen"]:
            line += f" frozen={res['frozen']}"
        print(line)
    print(f"\ngame winner: {result['game_winner']}  "
          f"wins={dict(zip(result['names'], result['wins']))}")
    if args.out:
        summary = f"{args.out}_series.json"
        with open(summary, "w") as f:
            json.dump(result, f, indent=1)
        print(f"series summary: {summary}")


if __name__ == "__main__":
    main()
