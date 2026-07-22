# Akaiwa student guide

This is the complete path from "never seen this repo" to a submitted agent.
Read it top to bottom once; afterwards you will mostly come back for the
[interface reference](#3-the-interface-your-agent-sees) and the
[submission checklist](#7-submission-checklist).

Contents:

1. [Setup](#1-setup)
2. [Understand the game](#2-understand-the-game)
3. [The interface your agent sees](#3-the-interface-your-agent-sees)
4. [Building a solution](#4-building-a-solution)
5. [What a submission bundle is](#5-what-a-submission-bundle-is)
6. [Validating your submission](#6-validating-your-submission)
7. [Submission checklist](#7-submission-checklist)
8. [Rules and grading](#8-rules-and-grading)
9. [Practical tips](#9-practical-tips)

## 1. Setup

You need Python 3.10+ and git. A virtual environment or conda environment is
strongly recommended.

```bash
git clone https://github.com/tamastheactual/akaiwa.git
cd akaiwa
pip install -e ".[dev]"
pytest -q                 # everything should pass
```

If you plan to train neural policies, also `pip install torch`. Google Colab
has torch preinstalled; the RL baseline ships a notebook
([kits/ppo/akaiwa_ppo_colab.ipynb](../kits/ppo/akaiwa_ppo_colab.ipynb)) that
runs the whole workflow there.

Run your first match right away:

```bash
akaiwa kits/starter/main.py kits/rules/main.py --seed 42 -o replays/first
```

Then open the viewer (`cd viewer && npm install && npm run dev`, or the
hosted copy) and drop `replays/first_m0.json` on it. Watch the scripted
opponent out-mine the starter template. Your job this semester is to reverse
that outcome.

## 2. Understand the game

The rules, in short (the engine source,
[src/akaiwa/env.py](../src/akaiwa/env.py), is the authoritative version -
it is a few hundred lines of readable numpy):

- 2-4 teams on a 32x32 grid that wraps around (a torus). Fog of war: you see
  only what your rovers and buildings can see.
- Rovers mine ice and ore, haul them to your habitat, which refines them
  into water and metal. Metal builds rovers and buildings.
- Terraform points (TP) accrue from habitats (slowly), greenhouses, and
  atmosphere processors. TP thresholds unlock stages; stages unlock
  buildings.
- Matches run the full 1024 steps. At the end, the team with the better
  colony wins the **colonization victory**: highest terraforming stage,
  then most TP, then most stored resources. The only early ending is
  **domination**: destroying every rival habitat.
- Matches come in best-of-3 series on the same map with the same hidden
  parameters, seats rotating.
- Several physics constants (move cost, sensor range, storm timing, beam
  parameters, mining yields) are randomized per game and hidden. Everything
  your agent is told is in `revealed_params`; everything else must be
  estimated from observation.

Spend an hour scrubbing through replays before writing any code. The
`akaiwa.bots.RulesBot` source
([src/akaiwa/bots/rules_bot.py](../src/akaiwa/bots/rules_bot.py)) is a
readable reference for how a competent scripted player approaches the
economy.

## 3. The interface your agent sees

Your submission implements one class in `agent.py`:

```python
class Agent:
    def __init__(self, agent: str, revealed_params: dict): ...
    def act(self, obs: dict, remaining_overage: float) -> dict: ...
```

`main.py` and `kit.py` (do not edit) handle the wire protocol: one JSON
message per step on stdin, one action line on stdout. You have 3 seconds per
step; overruns drain a 60-second per-match bank, after which your agent is
frozen and plays noops.

Observations (`n` = num_teams, `U` = 16 unit slots, `B` = 24 building slots):

| key | shape | meaning |
| --- | --- | --- |
| `terrain` | (32, 32) int8 | -1 unseen, 0 plain, 1 ice, 2 ore, 3 crater, 4 dust |
| `sensor_mask` | (32, 32) bool | tiles you can see this step |
| `units_pos` | (n, U, 2) | x, y per slot; -1 if dead or not visible |
| `units_stat` | (n, U, 3) | hp, ice cargo, ore cargo |
| `units_mask` | (n, U) bool | slot occupied and visible |
| `buildings_pos` | (n, B, 2) | anchor x, y (habitats span 2x2 from anchor) |
| `buildings_stat` | (n, B, 2) | type (0 hab, 1 solar, 2 greenhouse, 3 atmo), hp |
| `buildings_mask` | (n, B) bool | slot occupied and visible |
| `teams_tp`, `teams_stage`, `teams_alive` | (n,) | public team scores |
| `my_energy`, `my_water`, `my_metal`, `my_raw_ice`, `my_raw_ore` | int | your private stocks |
| `step`, `is_day`, `storm` | scalars | clock and weather |

Actions:

```python
{"units": units,            # (U, 3) int: [action_type, dx, dy] per slot
 "spawn": spawn,            # (B,) 0/1: habitats that should build a rover
 "annotations": [...]}      # optional debug drawings, see below
```

Action types: 0 noop, 1 north, 2 east, 3 south, 4 west, 5 mine, 6 transfer,
7 beam(dx, dy), 8/9/10/11 build solar/greenhouse/habitat/atmo at (dx, dy).
Invalid actions are silently ignored by the engine, so you cannot crash a
match with a bad action, but you also get no error message: check your
stderr log and the viewer when something seems to do nothing.

Details that trip people up:

- The map is a torus, but **buildings cannot straddle the seam**: a habitat
  whose 2x2 block would cross the map edge silently fails to build.
- **Beams never damage your own team** - blast overlap with your own units
  and buildings is safe; only rival teams take damage.
- The first message of a match carries a `protocol` version; the kit's
  `main.py` exits with an error if it does not match, so an outdated kit
  fails validation loudly instead of playing noops on tournament day.
  Responses must echo the step number (`main.py` does this; do not remove
  it) - a bot whose output drifts out of sync is frozen, not misplayed.
- Rovers cannot swap positions with enemy rovers (both bounce); swaps
  between your own rovers are allowed.
- Print exactly one line per step on stdout. Extra lines, giant lines, or
  early output desynchronize or freeze your bot; all debugging belongs on
  stderr.

Debug annotations (`kit.line`, `kit.circle`, `kit.mark`, `kit.text`) are
drawn on the replay in your team color. They cost nothing and are the
fastest way to see what your policy is thinking; use them from day one.

## 4. Building a solution

There are two supported entry points, both in [kits/](../kits/):

**Path A, start from the scripted template** (`kits/starter/`): copy the
folder, improve `agent.py`. This gets you a working submission in an
afternoon and teaches you the game. A pure heuristic bot does not satisfy
the learned-policy requirement (see Rules), but a strong scripted skeleton
is the right substrate to attach learning to: for example, learn the mining
assignment or the build order while keeping scripted movement.

**Path B, start from the RL baseline** (`kits/ppo/`): a self-contained PPO
implementation (torch + numpy, no framework) that trains against RulesBot.

```bash
cd kits/ppo
python train.py --total-steps 300000 --num-envs 8    # sanity run, ~15 min
python evaluate.py --episodes 20                     # greedy win rate
```

Or run the Colab notebook, which trains, evaluates, renders a replay, and
packages a submission zip for you. The baseline's design:

- the policy controls all 16 rover slots (one categorical head each) from a
  CNN over fog-masked map planes plus scalar features
- spawning is scripted; build directions are auto-resolved
- reward is shaped: cargo pickup, refined stock, TP above the habitat
  trickle, stage-ups, and a terminal win/loss bonus

It is a floor, not a ceiling. Documented ways to beat it:

- **Self-play**: train against snapshots of your own policy, not just
  RulesBot. RulesBot has fixed habits; your classmates will not.
- **Memory**: the game is a POMDP and the baseline is memoryless. Persist a
  terrain map across steps (your `Agent` object lives for the whole match),
  stack frames, or add a recurrent core.
- **Hidden-parameter estimation**: move cost, sensor range, storm period and
  the rest are constant across a best-of-3. Estimate them online (e.g.
  energy spent per move tells you `move_cost` in a few steps) and condition
  your policy on the estimates.
- **Better macro**: the baseline's build logic is crude. A learned or
  carefully scripted build order is worth a lot; heuristic components are
  explicitly allowed.
- **Multi-team play**: train with `--num-teams 3` and `4`; brackets may put
  you in either. Torus geometry matters: the shortest path may cross the
  map seam.

Train in-process for speed (`from akaiwa import AkaiwaEnv`, no JSON, ~6k
steps/s), submit over stdio. `kits/ppo/wrappers.py` shows the pattern.

## 5. What a submission bundle is

A folder, zipped, named `teamname.zip`. Inside, at the top level or one
folder deep:

```text
teamname/
├── main.py        # protocol loop, unmodified from the starter kit
├── kit.py         # obs conversion helpers, unmodified
├── agent.py       # your code: Agent.__init__ + Agent.act
└── <anything else your agent needs: model.pt, extra modules, ...>
```

Constraints:

- Everything your agent imports must be inside the folder, except `akaiwa`,
  `numpy`, and `torch`, which the evaluation image provides. No other
  third-party packages, no network access, no reading files outside your
  folder.
- Weights files included; total zip under 100 MB.
- CPU-only at evaluation. Load your model once in `Agent.__init__`, not in
  `act`.
- The evaluation machine runs your bot as a subprocess with the standard
  time limits. If it crashes or stalls, it plays noops for the rest of the
  match; there are no retries.

If you used the PPO baseline: the notebook's packaging cell produces exactly
this bundle (it copies `policy.py`, `wrappers.py`, and `model.pt` into the
kit folder before zipping).

## 6. Validating your submission

The validator boots your bundle exactly the way tournament evaluation does:

```bash
akaiwa validate teamname.zip
```

It checks the zip structure, starts your bot in both seats, enforces the
step time limits, confirms it issues real actions, and surfaces anything
your bot printed to stderr. `result: PASS, ready to submit` with exit code 0
is what you want.

To match the evaluation environment bit for bit, run it inside the eval
Docker image (this is what runs on tournament day):

```bash
docker build -t akaiwa-eval .        # once, from the repo root
docker run --rm --network none -m 2g --cpus 2 -v "$PWD/teamname.zip:/sub.zip:ro" \
    akaiwa-eval validate /sub.zip
```

A submission that fails validation plays noops in the tournament. Validate
early, validate the exact zip you upload.

## 7. Submission checklist

- [ ] `teamname.zip`, no spaces in the name
- [ ] `main.py` at the top level of the zip or one folder deep
- [ ] `main.py` and `kit.py` unmodified
- [ ] all dependencies inside the folder (besides akaiwa/numpy/torch)
- [ ] `akaiwa validate teamname.zip` prints PASS
- [ ] validated inside the Docker image
- [ ] uploaded to Canvas before the deadline

## 8. Rules and grading

- Your submission must contain a **learned policy**. Hand-written heuristics
  are allowed as components (action masking, macro triggers, movement
  scaffolding), not as the whole agent.
- You will present your approach and walk through your code and training
  evidence (curves, checkpoints, experiment log) to receive a grade. Keep
  your training artifacts.
- One submission per team. You may resubmit until the deadline; the last
  upload counts.
- Tournament results feed the grade but do not dominate it: a well-built,
  well-understood agent that loses in round one beats a lucky black box.

## 9. Practical tips

- **Look at your agent.** Replay + annotations beats print debugging.
  Stderr is captured to a per-agent log by the runner; use it freely.
- **Fix the seed while debugging** so you can compare runs on the same map,
  then evaluate across many seeds before believing any improvement.
- **Mind the clock.** 3 s per step is generous for inference and tight for
  planning. The validator reports your slowest step; keep it well under 1 s.
- **The engine is readable.** Every rule is a few hundred lines of numpy in
  [src/akaiwa/env.py](../src/akaiwa/env.py). When in doubt, read the source;
  it always wins over guesswork.
- **Match format matters.** Best-of-3 on the same hidden parameters means
  information from game one is worth points in games two and three.
