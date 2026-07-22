# Akaiwa (赤岩)

[![CI](https://github.com/tamastheactual/akaiwa/actions/workflows/ci.yml/badge.svg)](https://github.com/tamastheactual/akaiwa/actions/workflows/ci.yml)

A multi-agent reinforcement learning competition environment: 2-4 teams of
rovers race to terraform Mars on a partially observable, procedurally
generated grid. Built for the Collective Intelligence course; teams submit
trained Python agents that face each other in a bracket tournament at the
end of the semester.

**Participating in the course? Start with the
[student guide](docs/STUDENT_GUIDE.md)** - it covers everything from setup
to a validated submission.

**Play in the browser:** [replay viewer](https://tamastheactual.github.io/akaiwa/)
(load the built-in demo match or demo tournament from the landing page).

## The game in one paragraph

Rovers mine ice and ore and haul them to habitats, which refine them into
water and metal. Metal builds rovers, solar arrays, and, as a team advances
through three terraforming stages, greenhouses and atmosphere processors,
which generate the terraform points that unlock the next stage. The 32x32
map is a torus with fog of war, day/night cycles, and periodic dust storms.
Several physics parameters are randomized per game and hidden, so strong
agents estimate them in play. Matches run 1024 steps: the better colony at
the end (stage, then terraform points, then resources) takes the
colonization victory, and destroying all rival habitats ends it early by
domination. The rules summary and full interface reference live in the
[student guide](docs/STUDENT_GUIDE.md); the engine source
([src/akaiwa/env.py](src/akaiwa/env.py)) is the ground truth.

## Why it is interesting to play (and to teach)

- **Partial observability**: agents must build and maintain their own map.
- **Hidden dynamics**: per-game randomized parameters reward online
  system identification, and best-of-3 series on the same parameters reward
  carrying knowledge between matches.
- **Real multi-agent trade-offs**: economy vs. aggression, 2-4 team games,
  intra-team coordination of up to 16 units under one policy.
- **Trainable on free compute**: the engine is pure numpy at ~6,000
  steps/s; the included PPO baseline trains on a Colab T4 or a laptop CPU.

## Repository map

| path | contents |
| --- | --- |
| [docs/STUDENT_GUIDE.md](docs/STUDENT_GUIDE.md) | participant walkthrough: setup to submission |
| [src/akaiwa/](src/akaiwa/) | engine, match runner, tournament runner, CLI |
| [kits/](kits/) | starter template, RL baseline, scripted opponent |
| [viewer/](viewer/) | browser replay viewer (React + TypeScript) |
| [tests/](tests/) | engine and tooling test suite |
| [CHANGELOG.md](CHANGELOG.md) | rule changes that affect agents |

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/tamastheactual/akaiwa.git
cd akaiwa
pip install -e ".[dev]"
pytest -q
```

## Quick start

Run a best-of-3 series between the starter template and the scripted
opponent, then watch it:

```bash
akaiwa kits/starter/main.py kits/rules/main.py --seed 42 -o replays/game
cd viewer && npm install && npm run dev
# open http://localhost:5173 and drop replays/game_m0.json on the page
```

Train the RL baseline (details in [kits/ppo/](kits/ppo/), or run the
[Colab notebook](kits/ppo/akaiwa_ppo_colab.ipynb)):

```bash
pip install torch
cd kits/ppo
python train.py --total-steps 300000 --num-envs 8
python evaluate.py --episodes 20
```

Use the engine directly for training loops (no subprocess, no JSON):

```python
from akaiwa import AkaiwaEnv

env = AkaiwaEnv(num_teams=2)
obs, infos = env.reset(seed=42)
# obs["player_0"]: dict of numpy arrays; see docs/STUDENT_GUIDE.md
```

## Submissions

Participants submit a zipped kit folder; the format, constraints, and
checklist are in the
[student guide](docs/STUDENT_GUIDE.md#5-what-a-submission-bundle-is).
Every submission should be validated first, ideally inside the evaluation
Docker image, which is the exact tournament environment:

```bash
akaiwa validate teamname.zip
# or, bit-for-bit identical to evaluation day:
docker build -t akaiwa-eval .
docker run --rm --network none -m 2g --cpus 2 -v "$PWD/teamname.zip:/sub.zip:ro" \
    akaiwa-eval validate /sub.zip
```

## Tournaments

Drop the collected submissions (folders or zips) into one directory and run
a single-elimination bracket. Every pairing is a best-of-3 on three
different map seeds with seats swapping:

```bash
akaiwa bracket submissions/ -o viewer/dist/tournament --seed 42
cd viewer && npm run preview
# open http://localhost:4173/?tournament=tournament/tournament.json
```

`tournament.json` is rewritten after every game, so the viewer follows a
running bracket live: the grid view plays every game of the current stage
simultaneously on a shared clock, boards zoom on click, and the bracket
strip tracks results. A bundled sample is available at
`?tournament=demo-tournament/tournament.json`.

## Development

```bash
pytest -q                 # engine + tooling tests
cd viewer && npm run build   # strict TypeScript + production bundle
```

CI runs both on every push. Rule changes that affect agents are recorded in
[CHANGELOG.md](CHANGELOG.md); the ruleset is versioned and will be frozen
and tagged before the competition opens.

## License

[MIT](LICENSE)
