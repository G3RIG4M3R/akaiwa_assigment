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

**Windows.** Native PowerShell and WSL both work. In PowerShell, three things differ from the commands in this guide:

- If `akaiwa` is not recognized after installation, pip's Scripts folder is not on your PATH. Run `python -m akaiwa` with the same arguments instead, for example `python -m akaiwa validate ABC123.zip`.
- Windows PowerShell 5.1 does not accept `&&`. Run chained commands one at a time: `cd viewer`, then `npm install`, then `npm run dev`.
- Commands split across lines with a trailing `\` must be written on a single line.

## 2. Game rules

The engine source ([src/akaiwa/env.py](../src/akaiwa/env.py)) is the authoritative ruleset. All constants below are the current defaults from [src/akaiwa/params.py](../src/akaiwa/params.py).

### Map

2-4 teams play on a 32x32 grid. The map is a torus: movement, vision, and beam attacks wrap around the edges. Buildings cannot straddle the map edge. Maps are procedurally generated with 4-fold rotational symmetry and each team starts in an equivalent quadrant.

Fixed engine constants:

| constant | value |
| --- | --- |
| map size | 32 x 32 |
| match length | 1024 steps |
| rovers per team | 16 max |
| buildings per team | 24 max |
| day / night | 30 / 20 steps (50-step cycle) |
| storm duration | 15 steps |
| energy pool cap | 500 |
| rover hp | 4 |
| rover cargo | 50 (ice + ore combined) |
| step time limit | 3 s soft + 60 s overage bank per match |

Starting position per team:

| asset | amount |
| --- | --- |
| habitat | 1 (2x2) |
| rovers | 2 |
| energy | 150 |
| water | 10 |
| metal | 30 |
| guaranteed deposits | ice and ore within a few tiles of the habitat |

Tile types:

| tile | effect |
| --- | --- |
| plain | passable, buildable |
| ice deposit | passable, mining yields ice |
| ore deposit | passable, mining yields ore |
| crater | impassable |
| dust field | passable, movement costs double, reduces vision |

Deposits do not deplete.

### Rovers

A rover has 4 hp and a cargo hold for 50 units of ice and ore combined. A team controls at most 16 rovers, addressed by fixed slot indices in the action array. New rovers cost 10 metal, are spawned by setting the habitat's flag in the `spawn` array, and appear on a free tile of that habitat.

Rover actions, one per rover per step:

| action | effect |
| --- | --- |
| move (N/E/S/W) | costs `move_cost` energy from the team pool, doubled when standing on dust. Blocked by craters and buildings, except own habitat tiles, where own rovers may stack |
| mine | on a deposit tile, adds `ice_per_mine` or `ore_per_mine` to cargo, up to the cargo limit |
| transfer | within distance 1 of an own habitat tile, moves all cargo into the team's raw stockpile |
| beam (dx, dy) | attack, see Combat |
| build (dx, dy) | constructs a building on an adjacent tile, see Buildings |

Two rovers moving onto the same tile bounce (same-team ties resolve by unit id). Rovers cannot swap positions with enemy rovers. Same-team swaps are allowed. If the team energy pool cannot fund every requested move, priority rotates between rovers each step.

### Resources

Mined **ice** and **ore** ride in rover cargo until transferred to a habitat, where they enter the team's raw stockpile and are refined each step:

| input | output | rate |
| --- | --- | --- |
| 4 ice | 1 water | all available raw ice converts every step, remainder carries |
| 5 ore | 1 metal | all available raw ore converts every step, remainder carries |

Water and metal pay for buildings and rovers. Neither is consumed by anything else.

**Energy** is a single team-wide pool, capped at 500:

| source / sink | amount | condition |
| --- | --- | --- |
| habitat | +8 per step | always, including night and storms |
| solar array | +`solar_efficiency` per step | daylight only, zero during storms |
| rover move | -`move_cost` | doubled when standing on dust |
| beam | -`beam_cost` | per shot |

The day/night cycle is 50 steps: 30 day, 20 night.

### Buildings

Rovers build with a build action aimed at one of the 8 adjacent tiles. The target must be a visible plain tile with no unit and no building. Extra habitats occupy a 2x2 block anchored at the target tile, and the whole block must satisfy the same conditions. A team owns at most 24 buildings.

| building | size | cost | hp | requires | effect |
| --- | --- | --- | --- | --- | --- |
| habitat (start) | 2x2 | - | 100 | - | spawns rovers, refines, +1 TP/step, +8 energy/step |
| solar array | 1x1 | 15 metal | 20 | stage 1 | +`solar_efficiency` energy/step in daylight |
| greenhouse | 1x1 | 20 metal + 10 water | 30 | stage 2 | +2 TP/step |
| habitat (extra) | 2x2 | 50 metal + 20 water | 100 | stage 2 | same as starting habitat |
| atmosphere processor | 1x1 | 80 metal + 40 water | 50 | stage 3 | +8 TP/step |

### Terraforming stages

Terraform points (TP) accumulate from buildings as listed above. Stages unlock at TP thresholds and never regress:

| stage | unlocks at | grants |
| --- | --- | --- |
| 1 | start | rovers, solar arrays, mining, refining |
| 2 | 200 TP | greenhouses, extra habitats |
| 3 | 600 TP | atmosphere processors |

### Combat

A beam targets a tile within Chebyshev distance `beam_range` of the rover and costs `beam_cost` energy from the team pool. Damage:

| location | vs rovers | vs buildings |
| --- | --- | --- |
| target tile | 2 hp | 20 hp |
| 8 surrounding tiles | 2 x `beam_dropoff` hp | 20 x `beam_dropoff` hp |

Reference: an undamaged rover (4 hp) dies to 2 direct hits, a solar array (20 hp) to 1, a habitat (100 hp) to 5. Multiple beams landing on the same tile in one step stack. Beams never damage the firing team. A team whose last habitat is destroyed is eliminated and its units and buildings are removed.

### Vision

Each rover and building tile projects vision power `1 + sensor_range - distance` (Chebyshev) onto tiles within `sensor_range`. Contributions stack. Dust tiles subtract `dust_vision_reduction`, and an active storm subtracts it everywhere. A tile is visible when its total power is positive. Own units and buildings are always visible. There is no engine-side memory: what leaves vision disappears from the observation.

### Storms

A global dust storm starts every `storm_period` steps and lasts `storm_duration` steps (revealed, 15). During a storm solar arrays produce nothing and vision is reduced globally.

### Victory

Matches run 1024 steps. At the end, teams are ranked by terraforming stage, then terraform points, then stored resources. The top-ranked team wins the colonization victory. Destroying every rival habitat ends the match early with a domination victory. Games are best-of-3 series on the same map with the same hidden parameters, seats rotating.

### Resolution order

Within one step: beams, then movement, then mine/transfer/build/spawn, then refining and energy and TP, then storm updates, then victory checks. Invalid actions are ignored by the engine without an error message.

### Hidden parameters

These are sampled once per game, held constant across the best-of-3 series, and never revealed at runtime. The sampling ranges are public (defined in [src/akaiwa/params.py](../src/akaiwa/params.py)):

| parameter | sampled from | governs |
| --- | --- | --- |
| `move_cost` | 1, 2, 3 | energy per rover move |
| `sensor_range` | 2, 3, 4 | vision radius of rovers and buildings |
| `dust_vision_reduction` | 1, 2, 3 | vision power lost on dust and in storms |
| `storm_period` | 40, 50, 60, 70, 80 | steps between storm onsets |
| `solar_efficiency` | 3, 4, 5 | energy per solar array per daylight step |
| `beam_cost` | 6, 8, 10 | energy per beam shot |
| `beam_range` | 3, 4, 5 | beam targeting distance |
| `beam_dropoff` | 0.25, 0.5, 1.0 | damage multiplier on surrounding tiles |
| `ice_per_mine` | 2, 3, 4 | ice per mine action |
| `ore_per_mine` | 1, 2, 3 | ore per mine action |

Everything an agent is told at runtime arrives in `revealed_params`: the fixed constants, the costs, the refining rates, the TP rates and thresholds, and the storm duration. The ten parameters above are absent from it and can only be estimated from observation.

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
