"""Plot measured complete-episode return and TP from two matched PPO runs."""

import argparse
import csv
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from project.training.train import sha256, write_json

COLORS = ("#00796b", "#bb4d12")


def plot(memory: Path, no_memory: Path, output: Path, window: int = 8) -> dict:
    if window < 1:
        raise ValueError("Window must be positive")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.1, 5.3), layout="constrained")
    checks = {"trailing_completed_episode_window": window, "runs": {}}
    fields = ("shaped_return", "final_tp")
    for label, path, color in zip(("Memory", "No memory"), (memory, no_memory), COLORS):
        with path.open(encoding="utf-8") as file:
            data = list(csv.DictReader(file))
        if not data:
            raise ValueError(f"No completed episodes in {path}")
        steps = [int(row["env_steps"]) for row in data]
        if steps != sorted(steps):
            raise ValueError(f"Unordered episode steps in {path}")
        checks["runs"][label] = {
            "csv_sha256": sha256(path), "completed_episodes": len(data), "first_step": steps[0],
            "last_step": steps[-1], **{f"last_{key}": float(data[-1][key]) for key in fields},
        }
        for axis, key in zip(axes, fields):
            values = [float(row[key]) for row in data]
            recent = deque(maxlen=window)
            smooth = []
            for value in values:
                recent.append(value)
                smooth.append(sum(recent) / len(recent))
            axis.scatter(steps, values, s=12, color=color, alpha=0.36)
            axis.plot(steps, smooth, color=color, lw=1.8, label=label)
    axes[0].set_ylabel("Shaped episode return")
    axes[1].set_ylabel("Final terraform points")
    axes[1].set_xlabel("Learner environment transitions")
    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="best")
    axes[0].set_title(f"Matched PPO runs · points are episodes, lines are trailing {window}-episode means",
                      fontsize=10)
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"learning-curves.{extension}", dpi=160)
    plt.close(fig)
    write_json(output / "plot-inputs.json", checks)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--no-memory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=8)
    args = parser.parse_args()
    plot(args.memory, args.no_memory, args.out, args.window)
