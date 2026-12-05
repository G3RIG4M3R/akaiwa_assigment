"""Regenerate paired statistics and action proof from official held-out replay files."""

import argparse
from collections import Counter
import csv
import gzip
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median

import numpy as np

from akaiwa.replay import load_replay
from project.kit.core.obs import building_tiles
from project.scripts.audit_actions import audit
from project.scripts.evaluate_held_out import RESOURCE_KEYS, VARIANTS, classify, read_case, read_json
from project.training.train import sha256, write_json

ANALYSIS_SEED = 2746


def wilson(wins: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if not 0 <= wins <= n or n == 0:
        raise ValueError("Invalid binary counts for Wilson interval")
    p = wins / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def summarize(rows: list[dict]) -> dict:
    wins, losses, draws = (sum(row["outcome"] == value for row in rows) for value in ("W", "L", "D"))
    if wins + losses + draws != len(rows):
        raise ValueError("Unexpected match outcome")
    tp = [row["learner_tp"] for row in rows]
    return {"n": len(rows), "wins": wins, "losses": losses, "draws": draws, "win_rate": wins / len(rows),
            "wilson_95": wilson(wins, len(rows)), "mean_tp": mean(tp), "median_tp": median(tp),
            "mean_opponent_tp": mean(row["opponent_tp"] for row in rows),
            "stage_distribution": dict(Counter(row["learner_stage"] for row in rows)),
            "freezes": sum(bool(row.get("frozen", {})) for row in rows)}


def analyze(rows: list[dict], protocol: dict) -> tuple[dict, list[dict]]:
    groups = {(row["variant"], row["case_id"]): row for row in rows}
    keys = {(variant, case["case_id"]) for variant in VARIANTS for case in protocol["cases"]}
    if len(groups) != len(rows) or groups.keys() != keys:
        raise ValueError("Matches must contain one result for every declared variant and case")
    summaries = {}
    for variant in VARIANTS:
        subset = [groups[variant, case["case_id"]] for case in protocol["cases"]]
        for case, row in zip(protocol["cases"], subset, strict=True):
            if (any(row[key] != value for key, value in case.items())
                    or row["weights_sha256"] != protocol["weights_sha256"][variant]
                    or row["outcome"] != classify(row["winner"], row["learner_seat"])):
                raise ValueError(f"Case, weights or winner changed: {case['case_id']}")
        summaries[variant] = summarize(subset)
        summaries[variant]["per_seat"] = {
            str(seat): summarize([row for row in subset if row["learner_seat"] == seat]) for seat in (0, 1)
        }
        for kind in ("issued", "confirmed"):
            totals = Counter()
            for row in subset:
                totals.update(row[kind])
            summaries[variant][kind] = dict(totals)
        summaries[variant]["all_actions_games"] = sum(all(row["confirmed"].values()) for row in subset)
        summaries[variant]["max_step_s"] = max(
            x["timing"][f"player_{x['learner_seat']}"]["max_step_s"] for x in subset
        )

    paired = []
    for case in protocol["cases"]:
        key = case["case_id"]
        memory, ablation = (groups[variant, key] for variant in VARIANTS)
        paired.append({**case, "memory_outcome": memory["outcome"], "no_memory_outcome": ablation["outcome"],
                       "memory_tp": memory["learner_tp"], "no_memory_tp": ablation["learner_tp"],
                       "tp_delta": memory["learner_tp"] - ablation["learner_tp"],
                       "win_delta": int(memory["outcome"] == "W") - int(ablation["outcome"] == "W")})
    p = np.array([[row["win_delta"] * 100, row["tp_delta"]] for row in paired], dtype=np.float64)
    draws = np.random.default_rng(ANALYSIS_SEED).integers(0, len(p), (10000, len(p)))
    intervals = np.percentile(p[draws].mean(axis=1), (2.5, 97.5), axis=0).T
    return {"variants": summaries, "paired": {
        "win_rate_difference_pp": float(p[:, 0].mean()), "mean_tp_difference": float(p[:, 1].mean()),
        "win_difference_bootstrap_95_pp": intervals[0].tolist(),
        "tp_difference_bootstrap_95": intervals[1].tolist(),
        "bootstrap_seed": ANALYSIS_SEED, "bootstrap_draws": len(draws),
    }}, paired


def action_proof(rows, raw: Path, output: Path) -> dict:
    eligible = [r for r in rows if r["variant"] == "memory" and all(r["confirmed"].values())]
    if not eligible:
        raise ValueError("No complete held-out action-proof match")
    case = max(eligible, key=lambda row: (row["outcome"] == "W", row["learner_tp"], -row["map_seed"]))
    path = raw / case["replay"]
    seat = case["learner_seat"]
    proof = audit(path, seat)
    replay = load_replay(path)
    for kind, event in proof["first"].items():
        step, slot = event["step"], event["slot"]
        prior, current = replay["states"][step:step + 2]
        commands = replay["actions"][step][f"player_{seat}"]
        event["issued"] = {"spawn_slot": slot} if kind == "spawn" else commands["units"][str(slot)]
        if kind in ("mine", "transfer", "build", "spawn"):
            event["stock_before"] = {key: prior["teams"][seat][key] for key in RESOURCE_KEYS}
            event["stock_after"] = {key: current["teams"][seat][key] for key in RESOURCE_KEYS}
        if kind == "build":
            built = event["after"]
            event["footprint"] = building_tiles(built["x"], built["y"], built["btype"])
    target = output / "action-proof.json.gz"
    target.write_bytes(gzip.compress(path.read_bytes(), mtime=0))
    return {**proof, "case_id": case["case_id"], "map_seed": case["map_seed"],
            "weights_sha256": case["weights_sha256"], "replay_sha256": sha256(path),
            "compressed_sha256": sha256(target), "learner_tp": case["learner_tp"],
            "opponent_tp": case["opponent_tp"]}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def regenerate(raw: Path, output: Path) -> dict:
    protocol = read_json(raw / "protocol.json")
    bundle = read_json(raw / "matches.json")
    if bundle["errors"]:
        raise ValueError("Unresolved official runner failures")
    rows = bundle["matches"]
    for row in rows:
        path = raw / row["replay"]
        reference = read_case(path, row, row["variant"])
        for key in ("winner", "outcome", "steps", "learner_tp", "opponent_tp", "learner_stage",
                    "replay_sha256", "issued", "confirmed", "frozen", "timing"):
            if reference[key] != row[key]:
                raise ValueError(f"Replay verification failed for {path}, {key}")
    summary, paired = analyze(rows, protocol)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)
    write_json(output / "matches.json", bundle)
    write_csv(output / "paired.csv", paired)
    flat_fields = ("case_id", "variant", "map_seed", "learner_seat", "opponent_seed", "outcome",
                   "winner", "steps", "termination", "learner_tp", "opponent_tp",
                   "learner_stage", "opponent_stage", "weights_sha256", "replay", "replay_sha256",
                   "stderr_dir", "frozen")
    write_csv(output / "matches.csv", [{key: row[key] for key in flat_fields} for row in rows])
    proof = action_proof(rows, raw, output)
    write_json(output / "action-proof.json", proof)
    summary.update(protocol_sha256=sha256(output / "protocol.json"),
                   matches_sha256=sha256(output / "matches.json"),
                   action_proof_sha256=sha256(output / "action-proof.json"))
    write_json(output / "summary.json", summary)
    return summary


def plot(summary: dict, paired_csv: Path, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    with paired_csv.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    variants = [summary["variants"][kind] for kind in VARIANTS]
    colors = ("#00796b", "#bb4d12")
    fig, (wins, tp) = plt.subplots(1, 2, figsize=(7.8, 3.5), layout="constrained")
    labels = ["Memory", "No memory"]
    for i, method in enumerate(variants):
        p = method["win_rate"] * 100
        lo, hi = (100 * bound for bound in method["wilson_95"])
        wins.errorbar(i, p, yerr=[[p - lo], [hi - p]], fmt="o", color=colors[i], capsize=5)
        wins.annotate(f'{method["wins"]}/{method["n"]}', (i, p), xytext=(8, 0), textcoords="offset points")
    wins.set(xticks=(0, 1), xticklabels=labels, xlim=(-0.4, 1.4),
             ylabel="Win rate (%) · Wilson 95% interval")
    wins.set_ylim(bottom=0)
    for row in rows:
        tp.plot((0, 1), (int(row["memory_tp"]), int(row["no_memory_tp"])),
                color="#6b7280", alpha=0.28, marker=".", linewidth=0.8)
    tp.set(xticks=(0, 1), xticklabels=labels, ylabel="Final terraform points")
    for axis in (wins, tp):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"held-out-results.{suffix}", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = regenerate(args.raw, args.out)
    plot(summary, args.out / "paired.csv", args.out)
    print(json.dumps(summary, indent=2))
