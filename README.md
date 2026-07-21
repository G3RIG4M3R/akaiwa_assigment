# Project Akaiwa (赤岩)

A multi-agent reinforcement learning competition for the Collective Intelligence
course: 2-4 teams race to colonize Mars on a partially observable 2D grid.
Students submit trained Python agents; the semester ends with a watch-party
tournament.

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

## Tournament (watch party)

Students zip their kit folder (`main.py` at the top level or one folder deep,
zip named `teamname.zip`) and upload it to Canvas. Download all submissions
into one folder, then:

```bash
akaiwa bracket submissions/ -o viewer/dist/party --seed 42
cd viewer && npm run preview
# open http://localhost:4173/?tournament=party/tournament.json
```

Single-elimination bracket; every pairing is a **best-of-3 on three different
map seeds** with seats swapping. The runner rewrites `tournament.json` after
each game, so the viewer's bracket and watch-party grid update live - you can
start the preview before the bracket finishes. Party mode shows every game of
the current stage at once on a shared clock: click a board to zoom in, hide
tiles for absent students, and hit *next stage ▶* as the bracket narrows.

A sample tournament ships with the viewer: open it with
`?tournament=party-demo/tournament.json` (works on the deployed page too).

## Submission validation (Docker)

The eval image is the source of truth for "does my bot run":

```bash
docker build -t akaiwa-eval .
docker run --rm -m 2g --cpus 2 -v "$PWD/teamname.zip:/sub.zip:ro" \
    akaiwa-eval validate /sub.zip
```

`akaiwa validate` checks the zip structure, boots the bot in both seats,
enforces the step time limits, and confirms it issues real actions; exit code
0 means ready to submit. Without Docker, `akaiwa validate teamname.zip` works
anywhere the package is installed, but the image is what tournament day uses
(memory/CPU limits come from the `docker run` flags). The bracket itself can
run in the same image; see the comments in the [Dockerfile](Dockerfile).

## Debug annotations

Agents can return an `annotations` list with their actions (see
`kits/python/starter/kit.py`: `line`, `circle`, `mark`, `text`); the viewer
draws them in the team's color on the step they were issued. Great for seeing
what a policy is "thinking".

## Status

Engine core (v0.1) - rules, map generation, fog of war, replays. Runner,
starter kit, RL baseline, and the web viewer are on the roadmap in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
