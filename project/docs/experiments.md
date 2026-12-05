# Stage 05 experiment protocol and reproduction

Stage 05 uses a PPO-only pilot, then one paired comparison trained independently from scratch with the same initialization seed, training cases, optimizer, budgets and checkpoint selection rule. The second variant disables the memory planes and routing on remembered terrain. [Predeclared settings](../configs/experiment_protocol.json)

The fixed development set contains 12 distinct map seeds, with six matches per learner seat. All matches run to an official engine ending against the `RulesBot` class. Evaluation seeds the opponent by its seat, matching the official rules kit. The pilot scored zero wins at both greedy checkpoints, with sparse construction and a mean of 1,024 TP. The paired runs used a training-only imitation warm start to learn the logistics sequence before PPO. The teacher labels public macro candidates from observable cargo, stock, route costs and stages. Both variants use the same teacher settings and demonstration map seeds. Their available routes and actions can differ because of memory.

The matched runs use 24,576 PPO transitions per variant, based on the measured CPU budget. They evaluate the 8,192, 16,384 and 24,576 step checkpoints against the same 12 development cases. Selection uses win count, then mean TP, then earliest step. Each variant is evaluated independently under the same rule. The comparison measures the combined effect of memory channels and remembered routing for one training seed.

## Reproduce the pilot

From the repository root with the [project environment](../README.md):

```bash
base=replays/reproduce-stage-05
.venv/bin/python -m project.training.train --config project/configs/pilot.json --out "$base/pilot"
for step in 8192 16384; do
    checkpoint="$base/pilot/checkpoints/$(printf '%09d' "$step")"
    .venv/bin/python -m project.scripts.evaluate_development --checkpoint "$checkpoint" \
        --manifest project/configs/development.json --out "$base/pilot-dev-$step"
done
.venv/bin/python -m project.scripts.evaluate_development \
    --checkpoint "$base/pilot/checkpoints/000016384" --manifest project/configs/development.json \
    --out "$base/pilot-sampled-16384" --sampled
```

The recorded pilot ran the Stage 04 training code from commit `980d0bd`, before the warm-start option was added. The current trainer still starts from seeded random weights when given the pilot command.

## Reproduce the paired runs

```bash
base=replays/reproduce-stage-05
for kind in memory no_memory; do
    config="project/configs/experiment_${kind}.json"
    .venv/bin/python -m project.scripts.warm_start --config "$config" \
        --out "$base/warm-$kind" --games 10 --epochs 10 --stride 4
    .venv/bin/python -m project.training.train --config "$config" --out "$base/final-$kind" \
        --initialization "$base/warm-$kind/warm_start.pt"
    for step in 8192 16384 24576; do
        checkpoint="$base/final-$kind/checkpoints/$(printf '%09d' "$step")"
        .venv/bin/python -m project.scripts.evaluate_development --checkpoint "$checkpoint" \
            --manifest project/configs/development.json --out "$base/dev-$kind-$step" --workers 3
    done
done
.venv/bin/python -m project.scripts.freeze_experiment --runs "$base" --out "$base/frozen"
.venv/bin/python -m pip install -r project/requirements-plots.txt
.venv/bin/python -m project.scripts.plot_learning --memory "$base/final-memory/episodes.csv" \
    --no-memory "$base/final-no_memory/episodes.csv" --out "$base/plots" --window 8
```

The run directories include intermediate checkpoints and all development replays. The [frozen manifest](../artifacts/frozen/manifest.json) records the source, config, selected checkpoint, kit member and held-out digests. The replay proof includes issued and confirmed action counts plus the first entity-ID transition in each category. Full hold-out evaluation belongs to Stage 06.
