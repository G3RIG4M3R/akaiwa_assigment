"""Verify the paired development protocol and freeze selected checkpoint bytes."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil
import tempfile

import torch

from project.kit.core.checkpoint import load_inference
from project.scripts.audit_actions import audit
from project.scripts.evaluate_development import development_cases
from project.scripts.seeds import SEED_RANGES
from project.training.train import sha256, source_metadata, write_json

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / "configs"
KINDS = ("memory", "no_memory")


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def select_checkpoint(evaluations: list[dict]) -> dict:
    return max(evaluations, key=lambda e: (e["wins"], e["mean_tp"], -e["metadata"]["steps"]))


def _verified_evaluations(runs: Path, kind: str, protocol: dict, cases: list) -> list:
    evaluated = []
    for step in protocol["checkpoint_steps"]:
        directory = runs / f"dev-{kind}-{step}"
        result = _json(directory / "evaluation.json")
        check = runs / f"final-{kind}" / "checkpoints" / f"{step:09d}"
        if (result["development_sha256"] != protocol["development_sha256"] or not result["greedy"]
                or result["metadata"]["steps"] != step or result["games"] != len(cases)
                or result["metadata"]["use_memory"] is not (kind == "memory")
                or result["weights_sha256"] != sha256(check / "weights.pt")):
            raise ValueError(f"Development evaluation did not use the frozen protocol: {directory}")
        for expected, played in zip(cases, result["cases"], strict=True):
            if (any(played[key] != value for key, value in expected.items())
                    or played["opponent_rng_seed"] != 1 - played["learner_seat"]
                    or (played["steps"] != 1024 and not played["terminated"])):
                raise ValueError(f"Incorrect or incomplete development match: {directory}")
        wins = sum(r["winner"] == r["learner_seat"] for r in result["cases"])
        tp = sum(r["tp"] for r in result["cases"]) / len(cases)
        if wins != result["wins"] or tp != result["mean_tp"]:
            raise ValueError(f"Development scores did not match case rows: {directory}")
        evaluated.append(result)
    return evaluated


def _verified_runs(runs: Path, protocol: dict) -> dict:
    configs, streams, demo_streams, totals = {}, {}, {}, {}
    for kind in KINDS:
        root = runs / f"final-{kind}"
        warm = runs / f"warm-{kind}"
        config = _json(root / "config_resolved.json")
        manifest = _json(root / "environment.json")
        stats = _json(root / "summary.json")
        demonstration = _json(warm / "initialization.json")
        expected_warm = protocol["warm_start"]
        if (sha256(CONFIG / f"experiment_{kind}.json") != protocol[f"{kind}_config_sha256"]
                or config["use_memory"] is not (kind == "memory")
                or config["seed"] != protocol["paired_training_seeds"][0]
                or manifest["source_sha256"] != protocol["training_source_sha256"]
                or stats["env_steps"] != protocol["ppo_steps_per_variant"]
                or stats["start_steps"] != 0 or stats["optimizer_steps"] < 1
                or config["initialization"]["metadata_sha256"] != sha256(warm / "initialization.json")
                or config["initialization"]["weights_sha256"] != sha256(warm / "warm_start.pt")
                or demonstration["demonstrations_sha256"] != sha256(warm / "demonstrations.csv")
                or any(demonstration[key] != value for key, value in expected_warm.items())):
            raise ValueError(f"Run does not match the paired protocol: {root}")
        configs[kind] = {k: v for k, v in config.items() if k not in ("use_memory", "initialization")}
        streams[kind] = {(r["worker"], r["episode"], r["map_seed"], r["learner_seat"], r["opponent_seed"])
                         for r in _csv(root / "seeds.csv")}
        demo_streams[kind] = [(r["map_seed"], r["learner_seat"], r["opponent_seed"])
                              for r in _csv(warm / "demonstrations.csv")]
        training_seeds = {int(r[2]) for r in streams[kind]}
        demo_seeds = {int(r[0]) for r in demo_streams[kind]}
        if training_seeds & demo_seeds or not all(
                seed in SEED_RANGES["train"] for seed in training_seeds | demo_seeds):
            raise ValueError(f"Seed leakage between phase streams: {kind}")
        totals[kind] = demonstration["demonstration_steps"]
    if (configs["memory"] != configs["no_memory"] or streams["memory"] != streams["no_memory"]
            or demo_streams["memory"] != demo_streams["no_memory"] or totals["memory"] != totals["no_memory"]):
        raise ValueError("Final runs differ outside the memory intervention")
    return {"protocol": "paired", "config_difference": "use_memory only, plus model initialization hashes",
            "matched_worker_episode_assignments": len(streams["memory"]),
            "matched_demonstration_cases": len(demo_streams["memory"]),
            "demonstration_steps_per_variant": totals["memory"]}


def _copy_checkpoint(runs, out, kind, selected, kit_files) -> dict:
    step = selected["metadata"]["steps"]
    run_root = runs / f"final-{kind}"
    checkpoint = run_root / "checkpoints" / f"{step:09d}"
    policy, metadata = load_inference(checkpoint)
    trainer = torch.load(checkpoint / "train.pt", map_location="cpu", weights_only=True)
    lineage = _json(checkpoint / "lineage.json")
    if (metadata.steps != step or metadata.artifact_kind != "ppo"
            or trainer["steps"] != step or trainer["source_sha256"] != lineage["source_sha256"]
            or lineage["train_checkpoint_sha256"] != sha256(checkpoint / "train.pt")
            or lineage["weights_sha256"] != sha256(checkpoint / "weights.pt")
            or lineage["metadata_sha256"] != sha256(checkpoint / "model.json")
            or not all(torch.equal(value, trainer["model"][key])
                       for key, value in policy.state_dict().items())):
        raise ValueError(f"Selected checkpoint and CPU export differ: {checkpoint}")
    target = out / kind
    target.mkdir()
    for name in ("weights.pt", "model.json", "train.pt", "lineage.json"):
        shutil.copyfile(checkpoint / name, target / name)
    shutil.copyfile(run_root / "config_resolved.json", target / "config_resolved.json")
    return {
        "run_id": metadata.run_id, "selected_steps": step, "weights_sha256": lineage["weights_sha256"],
        "train_checkpoint_sha256": lineage["train_checkpoint_sha256"],
        "kit_files_sha256": {**kit_files, **{name: sha256(target / name)
                                               for name in ("weights.pt", "model.json")}},
        "inference_dir": kind, "config_sha256": sha256(target / "config_resolved.json"),
        "development_summary": {key: selected[key] for key in ("games", "wins", "draws", "losses", "mean_tp")},
        "development_evaluation_sha256": sha256(runs / f"dev-{kind}-{step}" / "evaluation.json"),
    }


def freeze(runs: Path, out: Path) -> dict:
    protocol = _json(CONFIG / "experiment_protocol.json")
    if (protocol["training_source_sha256"] != source_metadata()["source_sha256"]
            or protocol["held_out_sha256"] != sha256(CONFIG / "held_out.json")
            or protocol["development_sha256"] != sha256(CONFIG / "development.json")
            or protocol["warm_start"]["teacher_source_sha256"] != sha256(PROJECT / "scripts" / "warm_start.py")):
        raise ValueError("Source or manifest changed after the paired protocol was set")
    matched = _verified_runs(runs, protocol)
    cases = development_cases(CONFIG / "development.json")
    evaluations = {kind: _verified_evaluations(runs, kind, protocol, cases) for kind in KINDS}
    selected = {kind: select_checkpoint(evaluations[kind]) for kind in KINDS}
    selected_memory = selected["memory"]
    proof_dir = runs / f"dev-memory-{selected_memory['metadata']['steps']}"
    proof = None
    for case in sorted(selected_memory["cases"], key=lambda row: (-row["tp"], row["map_seed"])):
        if not all(case["observed"].values()):
            continue
        path = proof_dir / case["replay"]
        if sha256(path) != case["replay_sha256"]:
            raise ValueError(f"Development replay hash changed: {path}")
        evidence = audit(path, case["learner_seat"])
        if all(evidence["confirmed"].values()):
            proof = path, case, evidence
            break
    if proof is None:
        raise RuntimeError("The selected memory checkpoint has no full development match with all five actions")
    kit_files = {str(f.relative_to(PROJECT / "kit")): sha256(f)
                 for f in sorted((PROJECT / "kit").rglob("*.py"))}
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".freeze-") as tmp:
        frozen = Path(tmp) / "complete"
        frozen.mkdir()
        variants = {kind: _copy_checkpoint(runs, frozen, kind, selected[kind], kit_files) for kind in KINDS}
        replay, case, evidence = proof
        zipped = frozen / "development-proof.json.gz"
        zipped.write_bytes(gzip.compress(replay.read_bytes(), mtime=0))
        write_json(frozen / "development-proof.json", {
            "map_seed": case["map_seed"], "weights_sha256": variants["memory"]["weights_sha256"],
            "replay_sha256": case["replay_sha256"], "compressed_sha256": sha256(zipped), **evidence,
        })
        result = {
            "format": 1, "training_source_sha256": protocol["training_source_sha256"],
            "selection_rule": protocol["selection_rule"],
            "checkpoint_steps": protocol["checkpoint_steps"], "matched": matched,
            "experiment_protocol_sha256": sha256(CONFIG / "experiment_protocol.json"),
            "held_out_sha256": protocol["held_out_sha256"],
            "development_sha256": protocol["development_sha256"],
            "development_proof_sha256": sha256(frozen / "development-proof.json"),
            "variants": variants,
        }
        write_json(frozen / "manifest.json", result)
        frozen.rename(out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze(args.runs, args.out), indent=2))
