# Akaiwa student guide

This guide covers everything needed to go from a fresh checkout to a submitted agent. Grading is covered in a separate document.

Contents:

1. [Setup](#1-setup)
2. [Game rules](#2-game-rules)
3. [The agent interface](#3-the-agent-interface)
4. [Building an agent](#4-building-an-agent)
5. [The submission bundle](#5-the-submission-bundle)
6. [Validating your submission](#6-validating-your-submission)
7. [Submission checklist](#7-submission-checklist)
8. [Practical advice](#8-practical-advice)

## 1. Setup

Requirements: Python 3.10+ and git. Use a virtual environment or a conda environment.

```bash
git clone https://github.com/tamastheactual/akaiwa.git
cd akaiwa
pip install -e ".[dev]"
pytest -q                 # everything should pass
```

Training neural policies additionally requires `pip install torch`. Google Colab has torch preinstalled. The RL baseline includes a notebook ([kits/ppo/akaiwa_ppo_colab.ipynb](../kits/ppo/akaiwa_ppo_colab.ipynb)) that runs the full workflow there.

Run a first match:

```bash
akaiwa kits/starter/main.py kits/rules/main.py --seed 42 -o replays/first
```

Open the viewer (`cd viewer && npm install && npm run dev`, or the hosted copy) and drop `replays/first_m0.json` on it.

## 2. Game rules

The engine source ([src/akaiwa/env.py](../src/akaiwa/env.py)) is the authoritative ruleset. Summary:

- 2-4 teams play on a 32x32 grid. The map is a torus: movement, vision, and beam attacks wrap around the edges. Buildings cannot straddle the map edge.
- Fog of war applies. A team sees only what its rovers and buildings can see.
- Rovers mine ice and ore and transfer them to a habitat, which refines them into water and metal. Metal builds rovers and buildings.
- Terraform points accrue from habitats, greenhouses, and atmosphere processors. Point thresholds unlock stages. Stages unlock buildings.
- Matches run 1024 steps. At the end, teams are ranked by terraforming stage, then terraform points, then stored resources. The top-ranked team wins the colonization victory. Destroying every rival habitat ends the match early with a domination victory.
- Games are best-of-3 series on the same map with the same hidden parameters. Seats rotate between games.
- Several physics constants are randomized per game and hidden: move cost, sensor range, storm timing, beam parameters, and mining yields. The values in `revealed_params` are the only ones an agent is told.
- Beams never damage the firing team.
- Rovers cannot swap positions with enemy rovers. Both movers bounce. Swaps between rovers of the same team are allowed.
- Invalid actions are ignored by the engine without an error message.

## 3. The agent interface

A submission implements one class in `agent.py`:

```python
class Agent:
    def __init__(self, agent: str, revealed_params: dict): ...
    def act(self, obs: dict, remaining_overage: float) -> dict: ...
```

`main.py` and `kit.py` handle the wire protocol and must not be edited. The protocol is one JSON message per step on stdin and one action line on stdout. Each step allows 3 seconds. Overruns drain a 60-second per-match bank. When the bank is empty the agent is frozen and plays noops for the rest of the match.

Protocol requirements enforced by the runner:

- The first message carries a `protocol` version. `main.py` exits with an error on a mismatch.
- Every response must echo the step number. `main.py` does this. A bot whose output falls out of sync with the step counter is frozen.
- Print exactly one line per step on stdout. All debugging output belongs on stderr, which is captured to a per-agent log.

Observations (`n` = num_teams, `U` = 16 unit slots, `B` = 24 building slots):

| key | shape | meaning |
| --- | --- | --- |
| `terrain` | (32, 32) int8 | -1 unseen, 0 plain, 1 ice, 2 ore, 3 crater, 4 dust |
| `sensor_mask` | (32, 32) bool | tiles visible this step |
| `units_pos` | (n, U, 2) | x, y per slot, -1 if dead or not visible |
| `units_stat` | (n, U, 3) | hp, ice cargo, ore cargo |
| `units_mask` | (n, U) bool | slot occupied and visible |
| `buildings_pos` | (n, B, 2) | anchor x, y (habitats span 2x2 from the anchor) |
| `buildings_stat` | (n, B, 2) | type (0 hab, 1 solar, 2 greenhouse, 3 atmo), hp |
| `buildings_mask` | (n, B) bool | slot occupied and visible |
| `teams_tp`, `teams_stage`, `teams_alive` | (n,) | public team scores |
| `my_energy`, `my_water`, `my_metal`, `my_raw_ice`, `my_raw_ore` | int | private stocks |
| `step`, `is_day`, `storm` | scalars | clock and weather |

Actions:

```python
{"units": units,            # (U, 3) int: [action_type, dx, dy] per slot
 "spawn": spawn,            # (B,) 0/1: habitats that should build a rover
 "annotations": [...]}      # optional debug drawings
```

Action types: 0 noop, 1 north, 2 east, 3 south, 4 west, 5 mine, 6 transfer, 7 beam(dx, dy), 8/9/10/11 build solar/greenhouse/habitat/atmo at (dx, dy).

Debug annotations (`kit.line`, `kit.circle`, `kit.mark`, `kit.text`) are drawn on the replay in your team color. They have no effect on the game.

## 4. Building an agent

Two starting points are provided in [kits/](../kits/):

**Scripted template** (`kits/starter/`): copy the folder and edit `agent.py`. The template mines, hauls, and spawns with simple heuristics. A pure heuristic bot does not satisfy the learned-policy requirement, but heuristic components are allowed inside a learned agent.

**RL baseline** (`kits/ppo/`): a self-contained PPO implementation (torch and numpy) that trains against the scripted opponent.

```bash
cd kits/ppo
python train.py --total-steps 300000 --num-envs 8
python evaluate.py --episodes 20
```

The Colab notebook runs training, evaluation, a replay export, and submission packaging. The baseline controls all 16 rover slots from a CNN over fog-masked map planes plus scalar features. Spawning is scripted and build directions are resolved automatically. The reward is shaped from cargo pickup, refined stock, terraform points, stage advances, and terminal placement.

The baseline is a starting point. Improving on it is the assignment.

For training, use the engine in-process: `from akaiwa import AkaiwaEnv` steps at several thousand steps per second with no subprocess or JSON overhead. `kits/ppo/wrappers.py` shows the pattern. Submissions always run over stdio.

## 5. The submission bundle

A submission is a zipped folder named with your NEPTUN code, for example `ABC123.zip`. Inside, at the top level or one folder deep:

```text
ABC123/
├── main.py        # protocol loop, unmodified from the starter kit
├── kit.py         # obs conversion helpers, unmodified
├── agent.py       # your code: Agent.__init__ and Agent.act
└── <everything your agent needs: model.pt, extra modules, ...>
```

Constraints:

- Everything your agent imports must be inside the folder, except `akaiwa`, `numpy`, and `torch`, which the evaluation image provides. No other third-party packages. No network access. No reading files outside your folder.
- Weights files are included in the zip. The zip must stay under 100 MB.
- Evaluation is CPU-only. Load your model once in `Agent.__init__`, not in `act`.
- The evaluation machine runs your bot as a subprocess with the standard time limits. A crashed or stalled bot plays noops for the rest of the match. There are no retries.

The PPO notebook's packaging cell produces a correctly structured bundle. Rename the zip to your NEPTUN code.

## 6. Validating your submission

The validator runs your bundle the same way tournament evaluation does:

```bash
akaiwa validate ABC123.zip
```

It checks the zip structure and size, starts your bot in both seats, enforces the step time limits, confirms the bot issues real actions, and surfaces anything printed to stderr. `result: PASS, ready to submit` with exit code 0 is the goal.

To match the evaluation environment exactly, run it inside the evaluation Docker image:

```bash
docker build -t akaiwa-eval .        # once, from the repo root
docker run --rm --network none -m 2g --cpus 2 -v "$PWD/ABC123.zip:/sub.zip:ro" \
    akaiwa-eval validate /sub.zip
```

A submission that fails validation plays noops in the tournament. Validate the exact zip you upload.

## 7. Submission checklist

- [ ] zip named with your NEPTUN code, no spaces
- [ ] `main.py` at the top level of the zip or one folder deep
- [ ] `main.py` and `kit.py` unmodified
- [ ] all dependencies inside the folder (besides akaiwa, numpy, torch)
- [ ] `akaiwa validate <NEPTUN>.zip` prints PASS
- [ ] validated inside the Docker image
- [ ] uploaded before the deadline

## 8. Practical advice

- The replay viewer plus annotations shows what your agent is doing. Stderr is captured to a per-agent log by the runner.
- Fix the seed while debugging so runs are comparable. Evaluate across many seeds before trusting an improvement.
- The validator reports your slowest step. Keep it well under one second.
- When the rules are unclear, read [src/akaiwa/env.py](../src/akaiwa/env.py). The engine is the ruleset.
