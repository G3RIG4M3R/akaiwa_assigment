"""Exercise the actual stdio kit using clearly marked untrained debug weights."""

import argparse
import asyncio
import json
from pathlib import Path
import shutil

import torch

from akaiwa.params import EnvParams
from akaiwa.runner.episode import run_match
from project.kit.core.checkpoint import ModelMetadata, save_inference
from project.kit.core.policy import Policy


async def run(output: Path) -> list:
    output.mkdir(parents=True, exist_ok=False)
    kit = output / "debug-untrained-kit"
    shutil.copytree(Path(__file__).resolve().parents[1] / "kit", kit,
                    ignore=shutil.ignore_patterns("__pycache__", "weights.pt", "model.json"))
    torch.manual_seed(39)
    save_inference(kit, Policy(), ModelMetadata("stdio-debug-39", 0, True, "debug-untrained"))
    opponent = Path("kits/rules/main.py")
    results = []
    for seat in (0, 1):
        bots = [kit / "main.py", opponent]
        names = ["debug-untrained", "rules"]
        if seat:
            bots.reverse()
            names.reverse()
        logs = output / f"bot-logs-{seat}"
        result = await run_match(bots, names, seed=39 + seat, params=EnvParams(max_steps=96),
                                 out=output / f"seat-{seat}.json", log_dir=logs, verbose=0)
        assert not result["frozen"] and result["steps"] == 96
        assert not (logs / f"player_{seat}.log").read_text().strip()
        results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.out)), indent=2))
