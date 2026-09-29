# Akaiwa (赤岩)

[![CI](https://github.com/tamastheactual/akaiwa/actions/workflows/ci.yml/badge.svg)](https://github.com/tamastheactual/akaiwa/actions/workflows/ci.yml)

A multi-agent reinforcement learning competition environment. Two to four teams of rovers compete to terraform Mars on a partially observable, procedurally generated grid. Agents are submitted as self-contained Python kits and face each other in bracket tournaments.

**Live viewer:** [tamastheactual.github.io/akaiwa](https://tamastheactual.github.io/akaiwa/) - load the bundled demo match or the 16-player demo tournament from the landing page.

**Building an agent?** Start with the [participant guide](docs/STUDENT_GUIDE.md): setup, interface reference, solution paths, packaging, and validation.

## The game

Rovers mine ice and ore and haul them to habitats, which refine them into water and metal. Metal builds rovers, solar arrays, and, as a team advances through three terraforming stages, greenhouses and atmosphere processors, which generate the terraform points that unlock the next stage. The 32x32 map is a torus with fog of war, day/night cycles, and periodic dust storms. Several physics parameters are randomized per game and hidden, so strong agents estimate them in play.

Matches run 1024 steps. The better colony at the end - highest terraforming stage, then terraform points, then stored resources - takes the **colonization victory**; destroying every rival habitat ends the match early by **domination**. Games are played as best-of-3 series on the same map and hidden parameters with seats rotating, so knowledge carried between games pays off.

The engine source ([src/akaiwa/env.py](src/akaiwa/env.py)) is the authoritative ruleset.

## Components

- **Engine**: pure numpy, ~6,000 steps/s single core, PettingZoo-style API, usable in-process for training without any serialization.
- **Match runner**: language-agnostic newline-JSON stdio protocol, per-step time limits with an overage bank, per-agent logs, versioned protocol handshake.
- **Tournament runner**: single-elimination brackets over a directory of kit folders or zips, best-of-N per pairing on distinct map seeds with seat swapping, and a live-updating `tournament.json`.
- **Submission validator**: structure, protocol, both seats, timing, size and import checks. Ships with a Docker evaluation image.
- **Replay viewer**: browser-based playback, fog-of-war overlays that redraw exactly what each agent could see, an optional 3D board you can orbit, tournament grid with a shared clock, spoiler-guarded bracket with progressive reveal, terraform-point chart, debug-annotation rendering, video export, light and dark themes.
- **RL baseline**: self-contained PPO (torch + numpy) with a Colab notebook, plus a scripted opponent for sparring.

## Repository map

| path | contents |
| --- | --- |
| [docs/STUDENT_GUIDE.md](docs/STUDENT_GUIDE.md) | participant guide: setup to validated submission |
| [src/akaiwa/](src/akaiwa/) | engine, match runner, tournament runner, CLI |
| [kits/](kits/) | submission template, RL baseline, scripted opponent |
| [viewer/](viewer/) | browser replay viewer (React + TypeScript) |
| [tests/](tests/) | engine and tooling test suite, golden replay regression |

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/tamastheactual/akaiwa.git
cd akaiwa
pip install -e ".[dev]"
pytest -q
```

On Windows, if `akaiwa` is not found after installing, run it as `python -m akaiwa`. The [participant guide](docs/STUDENT_GUIDE.md#1-setup) lists the other PowerShell differences.

## Quick start

Run a best-of-3 series between the submission template and the scripted opponent, then watch it:

```bash
akaiwa kits/starter/main.py kits/rules/main.py --seed 42 -o replays/game
cd viewer && npm install && npm run dev
# open http://localhost:5173 and drop replays/game_m0.json on the page
```

Train the RL baseline (details in [kits/ppo/](kits/ppo/), or run the [Colab notebook](kits/ppo/akaiwa_ppo_colab.ipynb)):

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
# obs["player_0"]: dict of numpy arrays, see the participant guide
```

## Submission validation

Submissions are zipped kit folders. Format and constraints are specified in the [participant guide](docs/STUDENT_GUIDE.md#5-what-a-submission-bundle-is). The validator runs the exact evaluation environment:

```bash
akaiwa validate teamname.zip
# or, identical to evaluation day:
docker build -t akaiwa-eval .
docker run --rm --network none -m 2g --cpus 2 -v "$PWD/teamname.zip:/sub.zip:ro" \
    akaiwa-eval validate /sub.zip
```

## Tournaments

Drop collected submissions (folders or zips) into one directory and run a bracket. Every pairing is a best-of-3 on three different map seeds with seats swapping:

```bash
akaiwa bracket submissions/ -o viewer/dist/tournament --seed 42
cd viewer && npm run preview
# open http://localhost:4173/?tournament=tournament/tournament.json
```

`tournament.json` is rewritten after every game, so the viewer follows a running bracket live: the grid view plays every game of the current stage simultaneously on a shared clock, and boards zoom on click. Results are spoiler-guarded - scores, winners, and the names feeding later rounds stay hidden until each match card is clicked revealed, so a finished bracket can be unveiled match by match. A bundled 16-player sample ships at `?tournament=demo-tournament/tournament.json`.

Matches run their full 1024 steps unless a team is eliminated, so budget tournament runtime accordingly (the 16-player demo takes roughly twenty minutes of compute with scripted bots).

## Development

```bash
pytest -q                    # engine + tooling tests, golden replay check
cd viewer && npm run build   # strict TypeScript + production bundle
```

CI runs both on every push. Any change to game logic must reproduce the golden replay in tests/data or regenerate it deliberately. The ruleset is versioned and will be frozen and tagged before a competition opens.

## License

[MIT](LICENSE)
