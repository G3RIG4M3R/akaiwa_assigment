# Project Akaiwa — Engineering Plan (draft v0.1)

Blueprint = Lux AI's proven split, sized for a two-person build (instructor + Claude) and Colab-class student compute.

## Repo layout (monorepo)

```text
akaiwa/
├── docs/                     # SPEC.md (rules), this file
├── src/akaiwa/               # pip-installable engine package
│   ├── env.py                # PettingZoo ParallelEnv, numpy state (S2 pattern)
│   ├── state.py              # dataclasses; to/from JSON for replays
│   ├── params.py             # constants + hidden-param sampling ranges (S3 pattern)
│   ├── mapgen.py             # 4-fold symmetric procedural maps
│   ├── actions.py            # action validation + resolution order
│   ├── wrappers.py           # gym single-team wrapper, obs/action flattening,
│   │                         #   param whitelist (S3 wrappers.py:66 pattern)
│   └── replay.py             # delta-compressed JSON replays (S2 pattern)
├── src/runner/               # match runner + tournament CLI (`akaiwa` cmd)
│   ├── process.py            # async subprocess, stdio JSON, overage timer (S3 luxai_runner)
│   ├── episode.py            # best-of-3 with spawn rotation
│   └── tournament/           # matchmaking + TrueSkill (openskill), leaderboard export
├── kits/python/              # student starter kit
│   ├── main.py               # do-not-edit stdio loop
│   ├── agent.py              # Agent.act(step, obs, remaining_overage)
│   └── lux/ -> ak/           # obs parsing helpers, memory-map scaffold
├── baselines/
│   ├── rules_bot/            # scripted sparring partner (not submittable)
│   └── ppo/                  # CleanRL-style PPO self-play, Colab notebook
├── viewer/                   # forked lux-eye (S3 version): React+TS+Canvas
└── tests/                    # rule unit tests + golden replays
```

## Key decisions (and why)

1. **Engine: pure Python + numpy, PettingZoo `ParallelEnv`** (S2 pattern, not S3's JAX).
   Students train on Colab in-process — `import akaiwa`, no stdio during training.
   JAX would give 100× rollouts but neither of us wants to write crafting logic in
   `lax.scan`, and students must be able to read the rules in the source.
   Target: >2,000 env-steps/s single-core at 32×32 (profile early; vectorize board
   ops in numpy, keep per-unit Python loops O(16)).
2. **Boundary: newline-delimited JSON over stdio** (all seasons). Engine sends obs,
   agent prints `{"actions": {...}}`. 3 s/step soft + 60 s overage pool. Python-only
   kits, but the protocol keeps the door open.
3. **Obs to agents = masked numpy dict** (S3 format: `-1` for unseen, `sensor_mask`,
   `map_features`, per-team unit arrays). Fixed shapes (unit cap 16) so it converts
   to tensors trivially.
4. **Replays: JSON, full state at step 0 + per-step deltas** (S2 compression).
   Also `-o replay.html` self-contained mode for sharing.
5. **Viewer: fork lux-eye-s3** (`Lux-Design-S3/lux-eye/`, MIT). Only
   `src/episode/luxai.ts` + the Board renderer are game-specific — replace the
   parser with ours, reskin tiles (regolith palette), keep scrubber/charts/zustand
   as-is. Deploy as static site (Netlify/GH Pages) for the watch party.
6. **Ranking: TrueSkill** (`openskill`), because it rates N-player FFA natively;
   Elo does not. Tournament CLI scans a folder of submissions (S2 auto-discovery
   pattern) and emits leaderboard JSON the viewer can display.
7. **Hidden params sampled per game, whitelist revealed** (S3 `wrappers.py` lever).
   Same params across a game's 3 matches → in-game inference pays off.

## Build roadmap (semester-shaped)

| Phase | Deliverable | Definition of done |
| --- | --- | --- |
| 1 | Engine core: state, mapgen, move/mine/build, full-obs, single match | unit tests pass; random-vs-random replay JSON |
| 2 | Fog of war, storms, hidden params, combat, victory conditions | rules_bot beats random 100% |
| 3 | Runner + kit: stdio protocol, timeouts, best-of-3 rotation | `akaiwa a/main.py b/main.py -o r.json` works |
| 4 | Viewer fork parsing our replays | watchable game in browser |
| 5 | PPO baseline + Colab notebook + student docs | PPO beats rules_bot after ≤2 h Colab training |
| 6 | Tournament CLI + TrueSkill + leaderboard | dry-run ladder with 4 seeded bots |
| 7 | Balance passes from self-play data; freeze SPEC | version-tagged release for students |

Phase 5 is the go/no-go gate: **if PPO can't learn on Colab, cut mechanics**
(order of cuts: storms → combat dropoff → crafting ratios → map to 24×24) rather
than ship an untrainable game. Lux S3's lesson: POMDP earns its complexity budget
by simplifying everything around it.

## Balancing levers (expect to tune)

- TP thresholds (200/600) vs 400-step matches — colonization should land ~step
  300–380 for two competent bots, not before 200.
- Beam energy cost — domination rush should be viable, not dominant.
- Starter resources — first rover-build decision should matter by step ~20.
