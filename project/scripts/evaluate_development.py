"""Run full matches on the project development split against the official RulesBot."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing as mp
from pathlib import Path
from statistics import mean

import torch

from akaiwa.replay import RecordEpisode
from project.kit.core.checkpoint import load_inference
from project.scripts.seeds import SEED_RANGES
from project.training.episode import SoloEpisode
from project.training.train import sha256, write_json

_POLICY = None
_METADATA = None


def development_cases(path: Path) -> list:
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    seeds = [case["map_seed"] for case in cases]
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(seed not in SEED_RANGES["development"] for seed in seeds)
            or any(case["learner_seat"] not in (0, 1) for case in cases)):
        raise ValueError("Development cases must have distinct development-only seeds and valid seats")
    return cases


def _initialize(checkpoint: Path):
    global _POLICY, _METADATA
    torch.set_num_threads(1)
    _POLICY, _METADATA = load_inference(checkpoint)
    if _METADATA.artifact_kind != "ppo":
        raise ValueError("Development checkpoints must be trained with PPO")


def _match(case, output: Path, greedy: bool) -> dict:
    seed, seat = case["map_seed"], case["learner_seat"]
    torch.manual_seed(seed)
    episode = SoloEpisode(use_memory=_METADATA.use_memory, spawn_target=_METADATA.spawn_target,
                          metal_buffer=_METADATA.metal_buffer)
    recorder = RecordEpisode(episode.env)
    episode.env = recorder
    turn = episode.reset(seed, seat, rules_seed=1 - seat)
    recorder.replay["teams_meta"] = [
        {"agent": f"player_{i}", "name": _METADATA.run_id if i == seat else "rules"}
        for i in (0, 1)
    ]
    issued, observed, rejections, macros_count = Counter(), Counter(), Counter(), Counter()
    shaped_return = 0.0
    with torch.inference_mode():
        while turn is not None:
            selection = _POLICY.select(turn.batch(), greedy=greedy)
            macros = selection.macros[0].numpy()
            macros_count.update(macros[turn.frame.alive].tolist())
            transition, actions = episode.step(macros)
            turn = transition.turn
            shaped_return += transition.reward.shaped
            issued.update(transition.evidence.issued)
            observed.update(transition.evidence.observed)
            rejections.update(r.reason for r in actions.rejections)
    o = transition.observation
    final = recorder.replay
    result = {
        **case, "opponent_rng_seed": episode.rules_seed,
        "steps": o.step, "winner": transition.winner,
        "tp": int(o.teams_tp[0]), "opponent_tp": int(o.teams_tp[1]),
        "stage": int(o.teams_stage[0]), "shaped_return": shaped_return,
        "terminated": transition.terminated, "truncated": transition.truncated,
        "issued": dict(issued), "observed": dict(observed), "macro_counts": dict(macros_count),
        "rejections": dict(rejections), "replay": f"seed-{seed}.json",
    }
    final["result"] = result
    path = recorder.save(output / result["replay"])
    return {**result, "replay_sha256": sha256(path)}


def evaluate(checkpoint: Path, manifest: Path, output: Path, workers: int, greedy: bool) -> dict:
    cases = development_cases(manifest)
    _initialize(checkpoint)
    output.mkdir(parents=True, exist_ok=False)
    if workers == 1:
        results = [_match(case, output, greedy) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=_initialize, initargs=(checkpoint,)) as pool:
            jobs = [pool.submit(_match, c, output, greedy) for c in cases]
            results = [job.result() for job in jobs]
    wins = sum(r["winner"] == r["learner_seat"] for r in results)
    draws = sum(r["winner"] is None for r in results)
    payload = {
        "metadata": asdict(_METADATA), "weights_sha256": sha256(checkpoint / "weights.pt"),
        "development_sha256": sha256(manifest), "official_opponent": "RulesBot, RNG seed=opponent seat",
        "greedy": greedy, "games": len(results), "wins": wins, "draws": draws,
        "losses": len(results) - wins - draws, "mean_tp": mean(g["tp"] for g in results),
        "cases": results,
    }
    write_json(output / "evaluation.json", payload)
    return {key: value for key, value in payload.items() if key != "cases"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sampled", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.checkpoint, args.manifest, args.out, args.workers, not args.sampled),
                     indent=2))
