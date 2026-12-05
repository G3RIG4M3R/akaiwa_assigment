"""Generate training-only own demonstrations and fit masked macro imitation."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from project.kit.core.policy import Policy
from project.kit.core.runtime import batch_turns
from project.kit.core.planner import Macro
from project.training.config import load_config
from project.training.episode import SoloEpisode, training_case
from project.training.train import append_row, sha256, source_metadata, write_json

TEACHER_VERSION = 1
TEACHER_OFFSET = 20_000


def demonstrate(turn) -> np.ndarray:
    """Choose supervised labels from public cargo, stocks and candidate routes."""
    obs = turn.frame.observation
    choices = np.zeros(len(turn.plan.candidates), dtype=np.int64)
    slots = np.flatnonzero(turn.frame.alive)
    buildings = obs.buildings_stat[0, obs.buildings_mask[0], 0]
    building_priority = []
    if len(slots) >= 3 and obs.my_energy < 190 and not np.any(buildings == 1):
        building_priority.append(Macro.SOLAR)
    building_priority.extend((Macro.ATMO, Macro.HABITAT, Macro.GREENHOUSE))
    if np.count_nonzero(buildings == 0) >= 2:
        building_priority.remove(Macro.HABITAT)
    builder = None
    for macro in building_priority:
        eligible = [(turn.plan.candidates[i][macro].distance, i) for i in slots
                    if turn.plan.candidates[i][macro] is not None]
        if eligible and min(eligible)[0] <= 3:
            _, builder = min(eligible)
            choices[builder] = macro
            break

    for slot in slots:
        if slot == builder:
            continue
        row = turn.plan.candidates[slot]
        ice, ore = map(int, obs.units_stat[0, slot, 1:])
        cargo = ice + ore
        delivery = row[Macro.DELIVER]
        if delivery is not None and (cargo >= 40 or delivery.distance == 0 and cargo >= 12):
            choices[slot] = Macro.DELIVER
            continue
        scores = []
        if row[Macro.ORE] is not None:
            scores.append((row[Macro.ORE].distance + (3 if obs.my_metal >= 65 else 0)
                           - (3 if ore else 0), Macro.ORE))
        if row[Macro.ICE] is not None:
            scores.append((row[Macro.ICE].distance + (6 if obs.my_water >= 25 else 1)
                           - (3 if ice else 0), Macro.ICE))
        if scores:
            choices[slot] = min(scores)[1]
        elif delivery is not None:
            choices[slot] = Macro.DELIVER
        elif row[Macro.EXPLORE] is not None:
            choices[slot] = Macro.EXPLORE
    return choices


def warm_start(config, output: Path, games: int, epochs: int, stride: int) -> dict:
    if min(games, epochs, stride) < 1:
        raise ValueError("Games, epochs and sampling stride must be positive")
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.cpu_threads)
    rng = np.random.default_rng(config.seed)
    device = torch.device("cpu")
    model = Policy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    episode = SoloEpisode(use_memory=config.use_memory, spawn_target=config.spawn_target,
                          metal_buffer=config.metal_buffer)
    turns, labels = [], []
    transitions = 0

    for i in range(games):
        seed, seat = training_case(config.seed, 0, TEACHER_OFFSET + i, 1)
        turn = episode.reset(seed, seat)
        counts = Counter()
        start_length = len(turns)
        while turn is not None:
            chosen = demonstrate(turn)
            if turn.frame.observation.step % stride == 0 or any(
                choice in (Macro.SOLAR, Macro.GREENHOUSE, Macro.HABITAT, Macro.ATMO)
                and turn.plan.candidates[slot][choice].distance == 0
                for slot, choice in enumerate(chosen)
            ):
                turns.append(turn)
                labels.append(chosen)
            transition, _ = episode.step(chosen)
            transitions += 1
            counts.update(transition.evidence.observed)
            turn = transition.turn
        append_row(output / "demonstrations.csv", {
            "map_seed": seed, "learner_seat": seat, "opponent_seed": episode.rules_seed,
            "steps": transition.observation.step, "saved_frames": len(turns) - start_length,
            "tp": int(transition.observation.teams_tp[0]), "win": int(transition.winner == seat),
            **{f"observed_{key}": counts[key] for key in ("move", "mine", "transfer", "build", "spawn")},
        })
    labels = np.stack(labels)
    counts = np.bincount(np.concatenate([a[t.frame.alive] for a, t in zip(labels, turns)]),
                         minlength=len(Macro))
    if not counts.any():
        raise ValueError("No live teacher labels")
    class_weights = torch.from_numpy((counts.max() / counts.clip(min=1)) ** 0.6).float()
    for epoch in range(epochs):
        total_loss = correct = active = 0
        for indices in np.array_split(rng.permutation(len(turns)), (len(turns) + 63) // 64):
            batch = batch_turns([turns[i] for i in indices], device)
            logits, _ = model(batch)
            if not batch.alive.any():
                continue
            legal = logits.masked_fill(~batch.mask, -torch.inf)[batch.alive]
            target = torch.from_numpy(labels[indices])[batch.alive]
            loss = torch.nn.functional.cross_entropy(legal, target, weight=class_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite imitation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item() * len(target)
            correct += int((legal.argmax(dim=-1) == target).sum())
            active += len(target)
        append_row(output / "imitation.csv", {
            "epoch": epoch + 1, "mean_cross_entropy": total_loss / active, "accuracy": correct / active,
        })
        print(f"epoch={epoch + 1} cross_entropy={total_loss / active:.4f} accuracy={correct / active:.3f}",
              flush=True)
    artifact = output / "warm_start.pt"
    torch.save(model.state_dict(), artifact)
    info = {"kind": "training-only-imitation", "teacher_version": TEACHER_VERSION,
            "use_memory": config.use_memory, "seed": config.seed, "epochs": epochs, "games": games,
            "stride": stride, "demonstration_steps": transitions, "dataset_frames": len(turns),
            "learner_macro_counts": counts.tolist(), "weights_sha256": sha256(artifact),
            "demonstrations_sha256": sha256(output / "demonstrations.csv"),
            "imitation_log_sha256": sha256(output / "imitation.csv"),
            "teacher_source_sha256": sha256(Path(__file__)),
            "training_source_sha256": source_metadata()["source_sha256"],
            "elapsed_seconds": perf_counter() - start}
    write_json(output / "initialization.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(warm_start(load_config(args.config), args.out, args.games, args.epochs,
                                args.stride), indent=2))
