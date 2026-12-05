"""Train the shared model with synchronous PPO against the official RulesBot."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path
import platform
import random
import resource
import subprocess
from time import perf_counter

import numpy as np
import torch

from project.kit.core.checkpoint import ModelMetadata, save_inference
from project.kit.core.policy import Policy, PolicyBatch
from project.kit.core.runtime import batch_turns
from .config import TrainConfig, load_config
from .episode import SoloEpisode, training_case
from .ppo import Rollout, optimize

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_FORMAT = 1
CATEGORIES = ("move", "mine", "transfer", "build", "spawn")
REWARD_FIELDS = ("mined_units", "delivered_units", "extra_tp", "stage_delta", "terminal_reward")


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else (
            hashlib.sha256(file.read()).hexdigest()
        )


def source_metadata() -> dict:
    paths = [ROOT / "src" / "akaiwa", ROOT / "project" / "kit", ROOT / "project" / "training"]
    hashes = {str(f.relative_to(ROOT)): sha256(f) for path in paths for f in sorted(path.rglob("*.py"))}
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return {
        "source_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "files": hashes, "git_head": git.stdout.strip() if git.returncode == 0 else None,
    }


def append_row(path: Path, row: dict) -> None:
    initial = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if initial:
            writer.writeheader()
        writer.writerow(row)


def _checkpoint(output, policy, optimizer, config, rng, steps, next_episodes, lengths, run_source):
    directory = output / "checkpoints" / f"{steps:09d}"
    directory.mkdir(parents=True)
    checkpoint = directory / "train.pt"
    torch.save({
        "format": CHECKPOINT_FORMAT, "steps": steps, "model": policy.state_dict(),
        "optimizer": optimizer.state_dict(), "numpy_rng": rng.bit_generator.state,
        "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if next(policy.parameters()).is_cuda else [],
        "next_episodes": next_episodes.copy(), "active_lengths": lengths,
        "config": asdict(config), "source_sha256": run_source,
    }, checkpoint)
    save_inference(directory, policy, ModelMetadata(output.name, steps, config.use_memory, "ppo",
                                                   config.spawn_target, config.metal_buffer))
    write_json(directory / "lineage.json", {
        "run_id": output.name, "steps": steps, "source_sha256": run_source,
        "train_checkpoint_sha256": sha256(checkpoint),
        "weights_sha256": sha256(directory / "weights.pt"),
        "metadata_sha256": sha256(directory / "model.json"),
        "resume_semantics": "new environments from next worker episode indices",
        "active_lengths_at_save": lengths,
    })
    return f"checkpoints/{steps:09d}"


def _restore(path, policy, optimizer, config, rng, source_hash):
    state = torch.load(path, map_location="cpu", weights_only=True)
    config_keys = set(asdict(config)) - {"total_steps", "checkpoint_every"}
    if (state["format"] != CHECKPOINT_FORMAT or state["source_sha256"] != source_hash
            or any(state["config"][key] != getattr(config, key) for key in config_keys)):
        raise ValueError("Resume requires compatible training source and configuration")
    policy.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    rng.bit_generator.state = state["numpy_rng"]
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state


def _record_episode(output, stats, env_index, case, start_step, counter, transition):
    seed, seat, rules_seed = case
    final = transition.observation
    row = {
        "env_steps": counter, "worker": env_index, "map_seed": seed, "learner_seat": seat,
        "opponent_seed": rules_seed, "start_env_steps": start_step, "ep_length": final.step,
        "shaped_return": stats["shaped_return"], **{key: stats[key] for key in REWARD_FIELDS},
        "final_tp": int(final.teams_tp[0]), "final_stage": int(final.teams_stage[0]),
        "winner": transition.winner if transition.winner is not None else "draw",
        "win": int(transition.winner == seat),
        "ended_by": "domination" if transition.terminated else "step_limit",
        **{f"{kind}_{key}": stats[f"{kind}_{key}"]
           for kind in ("issued", "observed") for key in CATEGORIES},
        "unconfirmed_moves": stats["unconfirmed_moves"], "rejections": stats["rejections"],
    }
    append_row(output / "episodes.csv", row)


def train(config: TrainConfig, output: Path, resume: Path | None = None,
          initialization: Path | None = None) -> dict:
    config.validate()
    start = perf_counter()
    torch.set_num_threads(config.cpu_threads)
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else config.device
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA selected but unavailable")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    policy = Policy().to(device)
    init_info = None
    if initialization:
        if resume:
            raise ValueError("Choose either initialization or resume")
        metadata_path = initialization.with_name("initialization.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata["kind"] != "training-only-imitation"
                or metadata["use_memory"] is not config.use_memory or metadata["seed"] != config.seed
                or metadata["weights_sha256"] != sha256(initialization)):
            raise ValueError("Warm start metadata does not match the model variant, seed or file hash")
        policy.load_state_dict(torch.load(initialization, map_location="cpu", weights_only=True))
        init_info = {"weights_sha256": metadata["weights_sha256"],
                     "metadata_sha256": sha256(metadata_path), "kind": metadata["kind"]}
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)
    source = source_metadata()
    step, next_episodes = 0, [0] * config.num_envs
    resume_info = None
    if resume:
        state = _restore(resume, policy, optimizer, config, rng, source["source_sha256"])
        step, next_episodes = state["steps"], state["next_episodes"]
        resume_info = {"checkpoint_sha256": sha256(resume), "from_steps": step,
                       "discarded_partial_episode_lengths": state["active_lengths"]}
    if step >= config.resolved_steps:
        raise ValueError("Training budget must extend beyond the checkpoint")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config_resolved.json", {
        **asdict(config), "resolved_steps": config.resolved_steps, "resolved_device": str(device),
        "resumed": resume_info, "initialization": init_info,
    })
    write_json(output / "environment.json", {
        **source, "python": platform.python_version(), "machine": platform.machine(),
        "numpy": np.__version__, "torch": torch.__version__, "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "determinism": "Seeded synchronous collection and CPU updates. CUDA kernels may vary.",
    })

    envs = [SoloEpisode(use_memory=config.use_memory, spawn_target=config.spawn_target,
                        metal_buffer=config.metal_buffer) for _ in range(config.num_envs)]
    cases: list = [None] * config.num_envs
    episode_starts = [0] * config.num_envs
    stats = [Counter() for _ in envs]

    def reset(i, at_step):
        episode = next_episodes[i]
        seed, seat = training_case(config.seed, i, episode, config.num_envs)
        next_episodes[i] += 1
        envs[i].reset(seed, seat)
        rules_seed = envs[i].rules_seed
        cases[i] = (seed, seat, rules_seed)
        episode_starts[i] = at_step
        stats[i].clear()
        append_row(output / "seeds.csv", {"env_steps": at_step, "worker": i, "episode": episode,
                                        "map_seed": seed, "learner_seat": seat,
                                        "opponent_seed": rules_seed})

    for i in range(len(envs)):
        reset(i, step)
    example = batch_turns([env.turn for env in envs], torch.device("cpu"))
    feature_bytes = sum(getattr(example, f.name).nbytes for f in fields(PolicyBatch))
    step_bytes = feature_bytes + config.num_envs * (8 * example.alive.shape[1] + 13)
    print(f"device={device} rollout_bytes={config.horizon * step_bytes} budget={config.resolved_steps}",
          flush=True)
    rollout = Rollout(example, config.horizon)
    next_checkpoint = (step // config.checkpoint_every + 1) * config.checkpoint_every
    completed = update_count = optimizer_steps = 0
    last_checkpoint = None
    start_step = step

    while step < config.resolved_steps:
        for t in range(config.horizon):
            batch = batch_turns([env.turn for env in envs], device)
            with torch.no_grad():
                selected = policy.select(batch)
            macros = selected.macros.cpu().numpy()
            rewards, done = [], []
            for i, env in enumerate(envs):
                transition, action = env.step(macros[i])
                step += 1
                rewards.append(transition.reward.shaped)
                done.append(transition.done)
                stats[i]["shaped_return"] += transition.reward.shaped
                stats[i].update(asdict(transition.reward))
                for kind, counts in (("issued", transition.evidence.issued),
                                     ("observed", transition.evidence.observed)):
                    stats[i].update({f"{kind}_{key}": count for key, count in counts.items()})
                stats[i]["unconfirmed_moves"] += len(transition.evidence.unconfirmed_moves)
                stats[i]["rejections"] += len(action.rejections)
                if transition.done:
                    completed += 1
                    _record_episode(output, stats[i], i, cases[i], episode_starts[i], step, transition)
                    reset(i, step)
            rollout.record(t, batch, selected, rewards, done)

        next_batch = batch_turns([env.turn for env in envs], device)
        with torch.no_grad():
            bootstrap = policy(next_batch)[1].cpu()
        metrics = optimize(policy, optimizer, rollout, bootstrap, config, rng, device)
        optimizer_steps += int(metrics["optimizer_steps"])
        update_count += 1
        trace = hashlib.sha256(rollout.macros.numpy().tobytes() + rollout.reward.numpy().tobytes())
        elapsed = perf_counter() - start
        append_row(output / "updates.csv", {"env_steps": step, "update": update_count,
                                           **metrics, "rollout_trace_sha256": trace.hexdigest(),
                                           "elapsed_seconds": elapsed,
                                           "steps_per_second": (step - start_step) / elapsed})
        if step >= next_checkpoint or step == config.resolved_steps:
            last_checkpoint = _checkpoint(output, policy, optimizer, config, rng, step, next_episodes,
                                          [env.turn.frame.observation.step for env in envs],
                                          source["source_sha256"])
            next_checkpoint = (step // config.checkpoint_every + 1) * config.checkpoint_every
        if update_count == 1 or update_count % 10 == 0 or step == config.resolved_steps:
            print(f"steps={step} episodes={completed} loss={metrics['loss']:.5f} "
                  f"sps={(step - start_step) / elapsed:.1f}", flush=True)

    elapsed = perf_counter() - start
    summary = {
        "run_id": output.name, "start_steps": start_step, "env_steps": step, "episodes": completed,
        "updates": update_count, "optimizer_steps": optimizer_steps, "elapsed_seconds": elapsed,
        "steps_per_second": (step - start_step) / elapsed,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "rollout_bytes": rollout.size_bytes, "last_checkpoint": last_checkpoint,
    }
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initialization", type=Path)
    args = parser.parse_args()
    print(json.dumps(train(load_config(args.config), args.out, args.resume, args.initialization), indent=2))
