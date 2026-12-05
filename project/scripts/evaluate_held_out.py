"""Run predeclared paired matches through the unchanged official subprocess runner."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path
import shutil
import subprocess

from akaiwa import AkaiwaEnv
from akaiwa.params import EnvParams
from akaiwa.replay import load_replay
from akaiwa.runner.episode import run_match

from project.scripts.audit_actions import audit
from project.scripts.seeds import SEED_RANGES
from project.training.train import sha256, source_metadata, write_json

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "project"
FROZEN = PROJECT / "artifacts/frozen"
ENGINE_REVISION = "a8b892b6f599b173d02b430770d5b344c47a20a8"
VARIANTS = ("memory", "no_memory")
RULES = Path("kits/rules/main.py")
MANIFEST = PROJECT / "configs/held_out.json"
RESOURCE_KEYS = ("energy", "water", "metal", "raw_ice", "raw_ore")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_members(kind: str) -> dict[str, Path]:
    """Resolve and verify the exact runtime member allowlist from the freeze."""
    freeze = read_json(FROZEN / "manifest.json")
    variant = freeze["variants"][kind]
    members = {
        name: (FROZEN / kind if name in ("model.json", "weights.pt") else PROJECT / "kit") / name
        for name in variant["kit_files_sha256"]
    }
    for name, path in members.items():
        validated = Path(name)
        if validated.is_absolute() or ".." in validated.parts or path.is_symlink():
            raise ValueError(f"Unsafe runtime member: {name}")
        if sha256(path) != variant["kit_files_sha256"][name]:
            raise ValueError(f"Frozen runtime digest changed: {name}")
    metadata = read_json(members["model.json"])
    if (metadata["artifact_kind"] != "ppo" or metadata["use_memory"] is not (kind == "memory")
            or metadata["steps"] != variant["selected_steps"]
            or sha256(FROZEN / kind / "config_resolved.json") != variant["config_sha256"]):
        raise ValueError(f"Incorrect frozen configuration: {kind}")
    return members


def materialize(kind: str, dest: Path) -> Path:
    for name, source in frozen_members(kind).items():
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return dest / "main.py"


def checked_manifest() -> dict:
    freeze = read_json(FROZEN / "manifest.json")
    if sha256(MANIFEST) != freeze["held_out_sha256"]:
        raise ValueError("Held-out manifest digest changed")
    source = source_metadata()
    if source["source_sha256"] != freeze["training_source_sha256"]:
        raise ValueError("Frozen training/runtime or engine source changed")
    if source["git_head"] is not None:
        subprocess.run(["git", "diff", "--exit-code", ENGINE_REVISION, "--", "src", "kits", "Dockerfile"],
                       cwd=ROOT, check=True)
    else:
        verify = read_json(PROJECT / "artifacts/evaluation/protocol.json")
        if verify["engine_revision"] != ENGINE_REVISION or verify["rules_sha256"] != sha256(ROOT / RULES):
            raise ValueError("Engine or official rules kit differs from the exported pin")
    if not Path(__import__(AkaiwaEnv.__module__, fromlist=["__file__"]).__file__).is_relative_to(ROOT / "src"):
        raise ValueError("Installed engine is not imported from the pinned checkout")
    seeds = set()
    prior = set()
    for path in (PROJECT / "artifacts").rglob("*.csv"):
        if path.name not in ("seeds.csv", "demonstrations.csv", "episodes.csv"):
            continue
        with path.open(encoding="utf-8") as file:
            prior.update(int(row["map_seed"]) for row in csv.DictReader(file) if "map_seed" in row)
    prior.update(case["map_seed"] for case in read_json(PROJECT / "configs/development.json")["cases"])
    # The entire debug partition is excluded, including untrained protocol and planning smoke seeds.
    cases = []
    for i, raw in enumerate(read_json(MANIFEST)["cases"]):
        seed, seat = raw["map_seed"], raw["learner_seat"]
        if seed in prior or seed in seeds or seed not in SEED_RANGES["held_out"] or seat != i % 2:
            raise ValueError(f"Unexpected or previously used held-out case: {raw}")
        seeds.add(seed)
        cases.append({"case_id": f"case-{i + 1:02d}", **raw, "opponent_seed": 1 - seat})
    if len(cases) != 24:
        raise ValueError("Expected 24 fixed held-out cases")
    return {
        "cases": cases, "engine_revision": ENGINE_REVISION, "rules_path": str(RULES),
        "rules_sha256": sha256(ROOT / RULES), "rules_implementation_sha256": sha256(ROOT / "src/akaiwa/bots/rules_bot.py"),
        "freeze_sha256": sha256(FROZEN / "manifest.json"), "held_out_sha256": sha256(MANIFEST),
        "weights_sha256": {kind: freeze["variants"][kind]["weights_sha256"] for kind in VARIANTS},
        "runner": "akaiwa.runner.episode.run_match", "mode": "greedy", "fog": True,
        "max_steps": 1024, "soft_limit": 3.0, "overage": 60.0, "opponent_rng": "official opponent seat",
    }


def classify(winner: int | None, seat: int) -> str:
    if winner not in (0, 1, None) or seat not in (0, 1):
        raise ValueError("Unexpected two-team winner or seat")
    return "D" if winner is None else "W" if winner == seat else "L"


def read_case(replay: Path, case: dict, kind: str) -> dict:
    raw = load_replay(replay)
    official = raw["result"]
    final = raw["states"][-1]
    seat = case["learner_seat"]
    alive = sum(team["alive"] for team in final["teams"])
    if (official["seed"] != case["map_seed"] or raw["num_teams"] != 2 or not final["done"]
            or final["step"] != official["steps"] or final["winner"] != official["winner"]
            or raw["teams_meta"][seat]["name"] != kind or raw["teams_meta"][1 - seat]["name"] != "rules"
            or (alive > 1 and official["steps"] != 1024)
            or raw["revealed_params"]["max_steps"] != 1024):
        raise ValueError(f"Inconsistent official replay: {replay}")
    teams = {key: final["teams"][i] for key, i in (("learner", seat), ("opponent", 1 - seat))}
    for key, i in (("learner", seat), ("opponent", 1 - seat)):
        if any(teams[key][f] != official["teams"][i][f] for f in ("tp", "stage", "alive")):
            raise ValueError(f"Terminal stats do not match official result: {replay}")
    actions = audit(replay, seat)
    return {**case, "variant": kind, "winner": official["winner"],
            "outcome": classify(official["winner"], seat), "steps": official["steps"],
            "termination": "domination" if alive <= 1 else "step_limit",
            "learner_tp": teams["learner"]["tp"], "opponent_tp": teams["opponent"]["tp"],
            "learner_stage": teams["learner"]["stage"], "opponent_stage": teams["opponent"]["stage"],
            "resources": {name: {key: stats[key] for key in RESOURCE_KEYS} for name, stats in teams.items()},
            "issued": actions["issued"], "confirmed": actions["confirmed"], "frozen": official["frozen"],
            "timing": official["timing"], "replay_sha256": sha256(replay)}


async def run(output: Path, workers: int) -> list:
    protocol = checked_manifest()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)
    slots = asyncio.Semaphore(workers)
    kits = {kind: materialize(kind, output / "kits" / kind) for kind in VARIANTS}

    async def game(case, kind):
        async with slots:
            path = output / kind / case["case_id"]
            path.mkdir(parents=True)
            seat = case["learner_seat"]
            bots, names = [kits[kind], RULES], [kind, "rules"]
            if seat:
                bots.reverse()
                names.reverse()
            attempt = []
            for index in (1, 2):
                run_dir = path / f"attempt-{index}"
                run_dir.mkdir()
                replay = run_dir / "replay.json"
                try:
                    official = await run_match(bots, names, seed=case["map_seed"], out=replay, fog=True,
                                               soft_limit=3.0, overage=60.0, log_dir=run_dir,
                                               verbose=0)
                except OSError as error:
                    attempt.append({"attempt": index, "runner_error": repr(error)})
                    write_json(path / "attempts.json", {"attempts": attempt})
                    if replay.exists() or index == 2:
                        raise
                    continue
                break
            row = read_case(replay, case, kind)
            if official["seed"] != row["map_seed"] or official["winner"] != row["winner"]:
                raise ValueError("Official return and serialized replay disagree")
            row.update(weights_sha256=protocol["weights_sha256"][kind],
                       replay=str(replay.relative_to(output)),
                       stderr_dir=str(run_dir.relative_to(output)), attempts=attempt,
                       stderr_bytes={str(log.name): log.stat().st_size for log in sorted(run_dir.glob("*.log"))})
            write_json(path / "result.json", row)
            print(f"{kind:9s} {case['case_id']} {row['outcome']} TP={row['learner_tp']} "
                  f"seed={row['map_seed']} frozen={row['frozen']}", flush=True)
            return row

    jobs = [game(case, kind) for case in protocol["cases"] for kind in VARIANTS]
    results = await asyncio.gather(*jobs, return_exceptions=True)
    errors = [repr(result) for result in results if isinstance(result, BaseException)]
    rows = [result for result in results if isinstance(result, dict)]
    write_json(output / "matches.json", {"matches": rows, "errors": errors})
    if errors:
        raise RuntimeError(f"{len(errors)} unresolved match failures; see matches.json")
    return rows


async def debug(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    kit = materialize("memory", output / "kit")
    runs = []
    for name, count in (("repeat-a", 2), ("repeat-b", 2), ("three-team", 3), ("four-team", 4)):
        run_dir = output / name
        run_dir.mkdir()
        replay = run_dir / "replay.json"
        result = await run_match([RULES] * (count - 1) + [kit],
                                 [f"rules-{i}" for i in range(count - 1)] + ["memory"],
                                 seed=31, out=replay, fog=True, params=EnvParams(max_steps=96),
                                 log_dir=run_dir, verbose=0)
        if result["frozen"] or result["steps"] != 96:
            raise ValueError(f"Debug rollout failed: {result}")
        runs.append({"debug": name, "teams": count, **result})
    left, right = (load_replay(output / name / "replay.json") for name in ("repeat-a", "repeat-b"))
    for field in ("actions", "states", "terrain"):
        if left[field] != right[field]:
            raise ValueError(f"Greedy debug rerun differs in {field}")
    return {"runs": runs, "greedy_debug_trace_equal": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.debug:
        print(json.dumps(asyncio.run(debug(args.out)), indent=2))
    else:
        print(f"Completed {len(asyncio.run(run(args.out, args.workers)))} official matches")
