# Akaiwa learned agent project

Project source is isolated from the official engine, starter kit, PPO baseline and rules opponent. See the [pinned interface](docs/interface.md), [baseline comparison](docs/baseline.md) and [stage evidence](artifacts/stages/00.md).

Run from the repository root with Python 3.12 for the recorded Linux CPU environment.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -c project/requirements-dev.lock -e '.[dev]'
.venv/bin/python -m pip install -r project/requirements-cpu.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest -q project/tests
```

`project/kit/main.py` and `project/kit/kit.py` are immutable copies of the upstream protocol. Runtime modules are placed under `project/kit/core/`. Training, packaging and final validation are later stages. Keep hardware-specific PyTorch installs in separate virtual environments.

The held-out [case manifest](configs/held_out.json) reserves 24 unique seeds and balances seats. Map seed ranges are debug 0–99,999, training 100,000–199,999,999, development 200,000,000–299,999,999, and held-out 300,000,000–399,999,999, all inclusive. Draw duplicates are skipped. To regenerate the manifest, run `.venv/bin/python -m project.scripts.seeds` from the repository root. Keep the held-out cases unused until evaluation is frozen. Stage summaries and raw logs live under `project/artifacts/stages/`. Large debug replays live locally under the ignored `replays/` directory.

The [observation schema](docs/observations.md) describes the 28 map planes, global and per-rover inputs, and match-local terrain memory. [Stage 01 results](artifacts/stages/01.md)

The [macro action schema](docs/actions.md) describes the candidate masks, feature tensor, routing and shared resolver. Profile the action path with `.venv/bin/python -m project.scripts.profile_planner --seed 91 --teams 4 --seat 3 --buildings 23 --ticks 100`. [Stage 02 results](artifacts/stages/02.md)

The [shared policy](docs/policy.md) documents the model, masked categorical action selection and CPU checkpoint format. [Stage 03 results](artifacts/stages/03.md)

The [PPO trainer](docs/training.md) runs against the official RulesBot with fog enabled. It logs real episode metrics, update diagnostics and checkpoint lineage. [Stage 04 results](artifacts/stages/04.md)

The [paired experiment](docs/experiments.md) trained memory and no-memory variants. The [learning curves](artifacts/experiments/learning-curves.pdf) and [frozen checkpoint manifest](artifacts/frozen/manifest.json) record the runs and development selection for held-out evaluation. [Stage 05 results](artifacts/stages/05.md)

The [held-out evaluation](artifacts/stages/06.md) ran 48 official matches on 24 paired maps. The [evaluation artifacts](artifacts/evaluation) include all match results, paired analysis and a confirmed action-proof replay.

The frozen memory kit passed the [official Docker validator](artifacts/stages/07.md). The [mini report](artifacts/presentation/mini_report.pdf), [six-slide deck](artifacts/presentation/presentation.pptx) and [replay clip](artifacts/presentation/replay_clip.mp4) use the measured held-out results.

The [release audit](artifacts/stages/09.md) records the verified Moodle archive, exact nested ZIP, and independent checks. The local output is under `replays/project-stage-09/`.
