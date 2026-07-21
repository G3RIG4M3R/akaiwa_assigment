# Project Akaiwa (赤岩)

A multi-agent reinforcement learning competition for the Collective Intelligence
course: 2–4 teams race to colonize Mars on a partially observable 2D grid.
Students submit trained Python agents; the semester ends with a watch-party
tournament. Inspired by [Lux AI](https://github.com/Lux-AI-Challenge) S1–S3.

- **Rules:** [docs/SPEC.md](docs/SPEC.md)
- **Engineering plan / roadmap:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Install

```bash
pip install -e ".[dev]"
pytest
```

## Quickstart

```python
from akaiwa import AkaiwaEnv, RecordEpisode

env = RecordEpisode(AkaiwaEnv(num_teams=2))
obs, infos = env.reset(seed=42)
# ... step with {"player_0": {"units": (16,3) int array, "spawn": (24,) int array}, ...}
env.save("replay.json")
```

Or run a full random match:

```bash
python examples/random_match.py 4 42
```

## Game in one paragraph

Rovers mine ice and ore and haul them to habitats, which refine them into water
and metal. Metal builds rovers, solar arrays, and (as your team advances through
three terraforming stages) greenhouses and atmosphere processors, which generate
the terraform points that advance the stages. Fog of war hides the map; several
physics parameters are randomized per game and hidden, so agents must infer them
in play. Win by completing terraforming (colonization), destroying all rival
habitats (domination), or leading on terraform points at step 400.

## Status

Engine core (v0.1) — rules, map generation, fog of war, replays. Runner,
starter kit, RL baseline, and the web viewer are on the roadmap in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
