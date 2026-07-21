# Project Akaiwa - Engineering Plan (draft v0.1)

Core split: a fast in-process engine for training, a language-agnostic stdio
protocol for competition, and a static web viewer for replays - sized for a
two-person build (instructor + Claude) and Colab-class student compute.

## Repo layout (monorepo)

```text
akaiwa/
├── docs/                     # SPEC.md (rules), this file
├── src/akaiwa/               # pip-installable engine package
│   ├── env.py                # PettingZoo ParallelEnv, numpy state
│   ├── state.py              # dataclasses; to/from JSON for replays
│   ├── params.py             # constants + hidden-param sampling ranges
│   ├── mapgen.py             # 4-fold symmetric procedural maps
│   ├── actions.py            # action validation + resolution order
│   ├── wrappers.py           # gym single-team wrapper, obs/action flattening,
│   │                         #   revealed-param whitelist
│   └── replay.py             # JSON replays (delta compression planned)
├── src/akaiwa/runner/        # match runner + CLI (`akaiwa` cmd)
│   ├── bot_process.py        # async subprocess, stdio JSON, overage timer
│   ├── episode.py            # best-of-N with seat rotation
│   └── tournament.py         # bracket runner (`akaiwa bracket`), Canvas zips
├── kits/                     # everything students touch
│   ├── starter/              # submission template (main.py, kit.py, agent.py)
│   ├── rules/                # scripted opponent as a stdio kit
│   └── ppo/                  # RL baseline: train/eval, Colab notebook, kit/
├── src/akaiwa/bots/          # scripted sparring bots (not submittable)
├── viewer/                   # React+TS+Vite+zustand replay viewer, GH Pages
└── tests/                    # rule unit tests + golden replays
```

## Key decisions (and why)

1. **Engine: pure Python + numpy, PettingZoo `ParallelEnv`** (not JAX).
   Students train on Colab in-process - `import akaiwa`, no stdio during training.
   JAX would give 100× rollouts but neither of us wants to write crafting logic in
   `lax.scan`, and students must be able to read the rules in the source.
   Target: >2,000 env-steps/s single-core at 32×32 (profile early; vectorize board
   ops in numpy, keep per-unit Python loops O(16)).
2. **Boundary: newline-delimited JSON over stdio** (all seasons). Engine sends obs,
   agent prints `{"actions": {...}}`. 3 s/step soft + 60 s overage pool. Python-only
   kits, but the protocol keeps the door open.
3. **Obs to agents = masked numpy dict** (`-1` for unseen, `sensor_mask`,
   terrain grid, per-team unit arrays). Fixed shapes (unit cap 16) so it
   converts to tensors trivially.
4. **Replays: JSON, full state per step** (delta compression planned).
   Also `-o replay.html` self-contained mode for sharing.
5. **Viewer: React 18 + TS + Vite + zustand, Canvas 2D board.** Replays are
   full-state snapshots, so no re-simulation layer is needed and the
   `src/episode/` model stays small. Deep links: `?replay=<url>&step=<n>`.
   Auto-deployed to GitHub Pages by `.github/workflows/deploy-viewer.yml`.
6. **Ranking: TrueSkill** (`openskill`), because it rates N-player FFA natively;
   Elo does not. Tournament CLI scans a folder of submissions and emits
   leaderboard JSON the viewer can display.
7. **Hidden params sampled per game, whitelist revealed.** Same params across
   a game's 3 matches → in-game inference pays off.

## Build roadmap (semester-shaped)

| Phase | Deliverable | Definition of done | Status |
| --- | --- | --- | --- |
| 1 | Engine core: state, mapgen, move/mine/build, full-obs, single match | unit tests pass; random-vs-random replay JSON | ✅ |
| 2 | Fog of war, storms, hidden params, combat, victory conditions | rules_bot beats random 100% | ✅ |
| 3 | Runner + kit: stdio protocol, timeouts, best-of-3 rotation | `akaiwa a/main.py b/main.py -o r.json` works | ✅ |
| 4 | Replay viewer + GitHub Pages deploy | watchable game in browser | ✅ |
| 5 | PPO baseline + Colab notebook + student docs | PPO beats rules_bot after ≤2 h Colab training | code ✅, gate run pending |
| 6 | Tournament CLI + TrueSkill + leaderboard | dry-run ladder with 4 seeded bots | bracket + grid view ✅, TrueSkill ladder pending |
| 7 | Balance passes from self-play data; freeze SPEC | version-tagged release for students | |

Phase 5 is the go/no-go gate: **if PPO can't learn on Colab, cut mechanics**
(order of cuts: storms → combat dropoff → crafting ratios → map to 24×24) rather
than ship an untrainable game. Guiding principle: a POMDP earns its complexity
budget by simplifying everything around it.

## Balancing levers (expect to tune)

- TP thresholds (200/600) vs the 1024-step cap - colonization should land
  around step 300-400 for two competent bots, not before 200; the long cap
  exists so stalemates and comebacks can play out, not to pad games.
- Beam energy cost - domination rush should be viable, not dominant.
- Starter resources - first rover-build decision should matter by step ~20.
