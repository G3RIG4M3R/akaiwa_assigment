# In-process PPO training

With the [project environment](../README.md) installed, run from the repository root.

```bash
.venv/bin/python -m project.training.train --config project/configs/smoke.json --out replays/smoke
.venv/bin/python -m project.training.train --config project/configs/full.json --out replays/full
.venv/bin/python -m project.training.train --config project/configs/no_memory.json --out replays/no-memory
```

Each output directory is created once. Use a new directory when retrying, comparing variants or resuming. Budgets round upward to full synchronous rollouts. Each worker uses a distinct training seed stream, resets to the opposite seat each episode and uses the official `RulesBot` class. Its RNG is derived independently from the map seed and opponent seat. This differs from the official stdio wrapper's fixed seat-derived opponent seed. The learner receives the same public observations and revealed parameters as the CPU kit.

## Reward and PPO

Reward v1 pays 0.01 per confirmed mined cargo unit, 0.02 per confirmed delivered cargo unit, 0.02 per TP gained above one starting habitat's trickle, 0.5 per stage gained, and 10 times the official placement reward on match completion. Cargo changes require public slot and position continuity. A transfer on a habitat with a same-tick spawn is treated as ambiguous. Stock spending has no direct penalty.

Each rollout stores exact float32 features, position and live masks, action feasibility, sampled macro IDs, joint log probabilities, values, rewards and done flags. Timeout and domination both end an episode and zero GAE bootstrapping. Only a collector horizon ending during an active match bootstraps its current value. The optimizer recomputes probabilities under the stored mask, uses a clipped joint ratio, normalizes rollout advantages and uses value MSE. The entropy bonus averages over live slots per sample. Update diagnostics include KL, clip fraction, explained variance, pre-clip gradient norms and joint ratio limits.

## Evidence and resume

The run records source hashes, resolved configuration, seed/seat assignments, actual episode metrics, update diagnostics and trace hashes. Each periodic checkpoint includes optimizer and RNG states plus the next worker episode indices. Its inference export has CPU tensors, strict metadata and a lineage file. Large run directories remain under local `replays/`. Stage evidence retains the metrics and hash chain.

To resume, pass `--resume replays/full/checkpoints/<step>/train.pt` and a config with a total budget above the checkpoint step. Specify another output directory. Resuming restores optimizer, model, rollout shuffle, Python/Torch RNG, and next episode indices. It resets all workers, discards active partial episodes, and logs their lengths. It preserves the transition counter and therefore differs from an uninterrupted continuation. CPU reproducibility was verified on the same host and package versions. CUDA execution is optional and its kernels may introduce differences.
