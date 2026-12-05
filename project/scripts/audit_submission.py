"""Independently audit the evidence and assemble the exact Moodle submission."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import tarfile
import tempfile
from zipfile import ZipFile

import torch

from akaiwa.replay import decompress_replay
from project.scripts.audit_actions import audit
from project.scripts.check_documents import verify as verify_documents
from project.scripts.evaluate_held_out import ENGINE_REVISION, PROJECT, ROOT, VARIANTS, read_json
from project.scripts.package_agent import agent_bytes, deterministic_zip, neptun_name, safe_zip_entries
from project.scripts.plot_learning import plot
from project.training.train import sha256, source_metadata, write_json

ART = PROJECT / "artifacts"
EVAL = ART / "evaluation"
FROZEN = ART / "frozen"
DOCS = ART / "presentation"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rows(path: Path) -> list:
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def check_games() -> dict:
    frozen = read_json(FROZEN / "manifest.json")
    holdout = read_json(PROJECT / "configs/held_out.json")["cases"]
    protocol = read_json(EVAL / "protocol.json")
    results = read_json(EVAL / "matches.json")
    summary = read_json(EVAL / "summary.json")
    if (len(results["matches"]) != 48 or results["errors"] or len(holdout) != 24
            or protocol["engine_revision"] != ENGINE_REVISION
            or sha256(PROJECT / "configs/held_out.json") != frozen["held_out_sha256"]
            or sha256(ROOT / "kits/rules/main.py") != protocol["rules_sha256"]
            or sha256(ROOT / "src/akaiwa/bots/rules_bot.py") != protocol["rules_implementation_sha256"]):
        raise ValueError("Held-out manifest or official runner lineage mismatch")
    cold = {c["map_seed"] for c in holdout}
    seen_earlier = {c["map_seed"] for c in read_json(PROJECT / "configs/development.json")["cases"]}
    for file in ART.rglob("*.csv"):
        if file.name in ("seeds.csv", "demonstrations.csv", "episodes.csv"):
            seen_earlier.update(int(row["map_seed"]) for row in _rows(file) if "map_seed" in row)
    if len(cold) != 24 or cold & seen_earlier or any(not 300_000_000 <= seed < 400_000_000 for seed in cold):
        raise ValueError("Evaluation cases overlap earlier data or the reserved split is invalid")

    counts = {kind: Counter(dict.fromkeys(("wins", "losses", "draws"), 0)) for kind in VARIANTS}
    points = {kind: [] for kind in VARIANTS}
    stages = {kind: Counter() for kind in VARIANTS}
    cases = {kind: {} for kind in VARIANTS}
    found_proof = False
    proof = read_json(EVAL / "action-proof.json")
    with tarfile.open(EVAL / "raw-replays.tar.gz", "r:gz") as raw:
        for record in results["matches"]:
            variant, seat = record["variant"], record["learner_seat"]
            member = raw.getmember(record["replay"])
            if not member.isfile() or not 0 < member.size <= 10_000_000:
                raise ValueError("Unexpected replay archive member")
            with raw.extractfile(member) as file:
                data = file.read()
            if digest(data) != record["replay_sha256"]:
                raise ValueError("Replay byte digest changed")
            replay = decompress_replay(json.loads(data))
            official, final = replay["result"], replay["states"][-1]
            winner, seed = official["winner"], official["seed"]
            kind = "draws" if winner is None else "wins" if winner == seat else "losses"
            if (not final["done"] or final["step"] != official["steps"] or final["winner"] != winner
                    or seed in cases[variant] or seed not in cold or seed != record["map_seed"]
                    or official["frozen"] or replay["teams_meta"][seat]["name"] != variant
                    or replay["teams_meta"][1 - seat]["name"] != "rules"
                    or record["weights_sha256"] != frozen["variants"][variant]["weights_sha256"]
                    or len(replay["actions"]) != official["steps"]
                    or (official["steps"] != 1024 and sum(t["alive"] for t in final["teams"]) > 1)):
                raise ValueError("Replay runner, seat, weights, step or win data do not match")
            counts[variant][kind] += 1
            cases[variant][seed] = seat
            points[variant].append(final["teams"][seat]["tp"])
            stages[variant][str(final["teams"][seat]["stage"])] += 1
            if variant == "memory" and seed == proof["map_seed"]:
                with tempfile.TemporaryDirectory() as work:
                    replay_path = Path(work) / "proof.json"
                    replay_path.write_bytes(data)
                    action = audit(replay_path, seat)
                found_proof = all(action["confirmed"].values())
                if (action["confirmed"] != proof["confirmed"] or digest(data) != proof["replay_sha256"]
                        or gzip.decompress((EVAL / "action-proof.json.gz").read_bytes()) != data):
                    raise ValueError("Action-proof replay or counts differ")

    expected = {c["map_seed"]: c["learner_seat"] for c in holdout}
    if not found_proof or any(cases[kind] != expected for kind in VARIANTS):
        raise ValueError("Missing complete action proof or mismatched held-out cases")
    for kind in VARIANTS:
        reference = summary["variants"][kind]
        if (reference["n"] != 24 or reference["win_rate"] != counts[kind]["wins"] / 24
                or any(reference[key] != counts[kind][key] for key in ("wins", "losses", "draws"))
                or reference["mean_tp"] != sum(points[kind]) / 24
                or reference["median_tp"] != median(points[kind])
                or reference["stage_distribution"] != dict(stages[kind])):
            raise ValueError("Independent replay totals disagree with the published results")
    return {"official_matches": 48, "distinct_seeds": len(cold), "memory": dict(counts["memory"]),
            "no_memory": dict(counts["no_memory"]), "action_proof": proof["confirmed"]}


def check_training() -> dict:
    frozen = read_json(FROZEN / "manifest.json")
    source = source_metadata()
    if source["source_sha256"] != frozen["training_source_sha256"]:
        raise ValueError("Runtime and training source differ from frozen lineage")
    variants = {}
    for kind in VARIANTS:
        checkpoint = FROZEN / kind
        details = frozen["variants"][kind]
        state = torch.load(checkpoint / "train.pt", map_location="cpu", weights_only=True)
        weights = torch.load(checkpoint / "weights.pt", map_location="cpu", weights_only=True)
        if (not state["optimizer"]["state"] or state["steps"] != details["selected_steps"]
                or sha256(checkpoint / "weights.pt") != details["weights_sha256"]
                or sha256(checkpoint / "train.pt") != details["train_checkpoint_sha256"]
                or sha256(checkpoint / "config_resolved.json") != details["config_sha256"]
                or weights.keys() != state["model"].keys()
                or not all(torch.equal(value, state["model"][key]) for key, value in weights.items())):
            raise ValueError("Selected policy weights and optimizer checkpoint disagree")
        stats = read_json(ART / "experiments" / kind / "summary.json")
        updates = _rows(ART / "experiments" / kind / "updates.csv")
        episodes = _rows(ART / "experiments" / kind / "episodes.csv")
        if (len(updates) != 96 or len(episodes) != stats["episodes"] or stats["env_steps"] != 24576
                or int(updates[-1]["env_steps"]) != stats["env_steps"]
                or sum(int(row["optimizer_steps"]) for row in updates) != stats["optimizer_steps"]):
            raise ValueError("PPO episode logs, updates and recorded budget disagree")
        variants[kind] = {"steps": stats["env_steps"], "optimizer_steps": stats["optimizer_steps"],
                          "selected_steps": state["steps"], "weights_sha256": details["weights_sha256"]}
    with tempfile.TemporaryDirectory() as work:
        actual = plot(ART / "experiments/memory/episodes.csv", ART / "experiments/no_memory/episodes.csv",
                      Path(work), window=8)
        if actual != read_json(ART / "experiments/plot-inputs.json"):
            raise ValueError("Regenerated learning curve inputs differ")
    return variants


def verified_agent(archive: Path, validation: dict) -> None:
    if (archive.suffix != ".zip" or sha256(archive) != validation["agent_zip_sha256"]
            or not validation["local_pass"] or safe_zip_entries(archive) != agent_bytes()):
        raise ValueError("Agent is not the exact locally validated frozen kit")
    runtime = {"network": "none", "memory": "2g", "cpus": 2, "agent_mount": "read-only"}
    log = ART / "stages/07-logs/docker-validation.log"
    if (not validation["docker_pass"] or validation["docker_build_exit"] != 0
            or validation["docker_validate_exit"] != 0 or validation["docker_runtime"] != runtime
            or not str(validation["docker_image_id"]).startswith("sha256:") or not log.is_file()
            or "result: PASS" not in log.read_text(encoding="utf-8")
            or any(f"seat {seat}: completed" not in log.read_text(encoding="utf-8") for seat in (0, 1))):
        raise ValueError("Official Docker PASS evidence is required for the Moodle archive")


def assemble(agent: Path, training: Path, output: Path, evidence: Path) -> dict:
    neptun = neptun_name(agent.stem)
    validation = read_json(ART / "stages/07-logs/validation.json")
    verified_agent(agent, validation)
    report = verify_documents(DOCS)
    if not read_json(DOCS / "documents.json")["docker_pass_at_render"]:
        raise ValueError("Report needs the verified official Docker status")
    games, learning = check_games(), check_training()
    training_info = read_json(ART / "stages/07-logs/reproduction-smoke.json")
    if sha256(training) != training_info["archive_sha256"]:
        raise ValueError("Training source archive differs from the clean-smoke bytes")

    training_files = safe_zip_entries(training)
    for name in ("project/training/train.py", "project/configs/experiment_memory.json",
                 "project/configs/experiment_no_memory.json", "REPRODUCE.md"):
        if name not in training_files:
            raise ValueError(f"Training archive missing {name}")
    members = {f"training/{name}": data for name, data in training_files.items()}
    members[agent.name] = agent.read_bytes()
    for name in ("mini_report.pdf", "presentation.pdf", "presentation.pptx", "replay_clip.mp4"):
        members[name] = (DOCS / name).read_bytes()
    notes = (DOCS / "presenter-notes.md").read_text(encoding="utf-8")
    members["presenter-notes.md"] = (notes.replace("../../kit/", "training/project/kit/")
                                    .replace("../../training/", "training/project/training/")
                                    .replace("../frozen/", "evidence/frozen/")).encode()
    evidence_sources = [
        EVAL / name for name in ("matches.csv", "paired.csv", "protocol.json", "summary.json",
                                "action-proof.json", "action-proof.json.gz", "held-out-results.pdf")
    ] + [
        ART / "experiments" / name for name in ("learning-curves.pdf", "plot-inputs.json")
    ] + [
        ART / "experiments" / kind / name for kind in VARIANTS
        for name in ("episodes.csv", "updates.csv", "seeds.csv", "demonstrations.csv", "imitation.csv")
    ] + [
        ART / "stages/07-logs" / name for name in
        ("validation.json", "local-validation.log", "docker-validation.log", "reproduction-smoke.json")
    ] + [FROZEN / "manifest.json", DOCS / "documents.json",
         ART / "stages/08-logs/viewer-export.json"]
    for file in evidence_sources:
        members[f"evidence/{file.relative_to(ART).as_posix()}"] = file.read_bytes()
    members["README.md"] = (
        "# Akaiwa assignment submission\n\n"
        "The NEPTUN-named ZIP is the exact memory-enabled kit validated in the pinned official Docker image. "
        "Leave that nested archive intact. The mini report and six-slide presentation are at the archive root. "
        "Slide 4 embeds the replay excerpt, which is also available as replay_clip.mp4.\n\n"
        "Read training/REPRODUCE.md for the source, dependencies, seed manifests, resolved settings and training commands. "
        "The evidence folder contains held-out results, the action-proof replay, learning curves and validator logs.\n\n"
        f"Engine revision {ENGINE_REVISION}. The frozen memory policy won {games['memory']['wins']} "
        f"of {games['distinct_seeds']} official held-out games. The matched no-memory policy won "
        f"{games['no_memory']['wins']}. The comparison used one training seed pair. {report['tournament']}.\n"
    ).encode()
    file_manifest = {name: digest(data) for name, data in sorted(members.items())}
    members["SHA256SUMS.json"] = (json.dumps(file_manifest, indent=2) + "\n").encode()
    archive = output / f"Akaiwa_{neptun}_Submission.zip"
    deterministic_zip(archive, members)
    recovered = safe_zip_entries(archive, byte_limit=150_000_000)
    if recovered.keys() != members.keys() or recovered[agent.name] != agent.read_bytes():
        raise ValueError("Outer ZIP changed the nested agent or file inventory")
    with tempfile.TemporaryDirectory(prefix="akaiwa-moodle-") as work:
        fresh = Path(work)
        for name, data in recovered.items():
            dest = fresh / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        for name, expected in file_manifest.items():
            if sha256(fresh / name) != expected:
                raise ValueError(f"Extracted outer file hash mismatch: {name}")
        if sha256(fresh / agent.name) != validation["agent_zip_sha256"]:
            raise ValueError("Extracted nested ZIP digest differs from the Docker-validated bytes")
        with ZipFile(fresh / "presentation.pptx") as ppt:
            if ppt.testzip() is not None:
                raise ValueError("Extracted PPTX has a CRC failure")
    data = {"status": "verified", "outer_zip_sha256": sha256(archive), "outer_zip_bytes": archive.stat().st_size,
            "outer_file_count": len(file_manifest) + 1, "agent_sha256": validation["agent_zip_sha256"],
            "docker_image_id": validation["docker_image_id"], "report_and_slide_checks": report,
            "replay_checks": games, "training_checks": learning, "course_upload_size_limit": None}
    write_json(evidence, data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(assemble(args.agent, args.training, args.out, args.evidence), indent=2))
