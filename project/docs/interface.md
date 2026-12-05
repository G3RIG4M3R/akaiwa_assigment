# Engine and kit interface

Pinned engine revision `a8b892b6f599b173d02b430770d5b344c47a20a8`. See [Stage 00](../artifacts/stages/00.md) for executable verification and [the participant guide](../../docs/STUDENT_GUIDE.md) for the course interface.

## Observations

`AkaiwaEnv.reset` returns `(obs, infos)` keyed by `player_0` through `player_{N-1}`. All arrays retain absolute engine seat order. The `my_*` scalars and map are already from the observing seat. `step` returns observations, rewards, terminations, truncations and infos. Grids use `[x,y]` with the default size 32. There are 2–4 teams, 16 unit slots and 24 building slots per team. Units and buildings retain fixed slots while alive and may reuse freed slots in the same match.

| Fields | Shape | Meaning |
| --- | --- | --- |
| `terrain`, `sensor_mask` | `[X,Y]` | Terrain -1 unseen, 0 plain, 1 ice, 2 ore, 3 crater, 4 dust. Visibility is boolean. |
| `units_pos`, `units_stat`, `units_mask` | `[N,U,2]`, `[N,U,3]`, `[N,U]` | Coordinates, HP/ice/ore, occupied and reported. |
| `buildings_pos`, `buildings_stat`, `buildings_mask` | `[N,B,2]`, `[N,B,2]`, `[N,B]` | Anchor coordinates, type/HP, occupied and reported. Type IDs are habitat 0, solar 1, greenhouse 2, atmosphere processor 3. |
| `teams_tp`, `teams_stage`, `teams_alive` | `[N]` | Public points, stage 1–3, alive flag. |
| `my_energy`, `my_water`, `my_metal`, `my_raw_ice`, `my_raw_ore` | Scalars | Own team stocks, in engine resource units. |
| `step`, `is_day`, `storm` | Scalars | Zero-based engine clock and weather flags. |

`AkaiwaEnv._observations` reports all own entities and visible rival rovers. A rival habitat is reported as soon as any of its four cells is visible, including its anchor if in fog. Its complete footprint is implied by the reported anchor. The observation encoder shows only visible rival cells in current spatial planes. The planner can use the reported full footprint for occupancy. Missing entities have a false mask and sentinel -1 coordinates and stats. Terrain is static. Vision wraps and depends on own units and footprints, hidden range, dust and storms.

`params.REVEALED_PARAMS` is the whitelist. It provides dimensions, maximum steps (1024), day/night durations (30/20 ticks), storm duration (15), rover HP/cargo (4/50), energy cap (500), build and spawn costs, refining ratios (4 ice per water and 5 ore per metal), TP rates (habitat 1, greenhouse 2, processor 8 per tick), and stage thresholds (200/600 TP). Sampled movement/beam/mining/vision/storm/solar physics and other unlisted values are absent from runtime input. Full replay `params` includes hidden values and must stay outside the runtime pipeline.

## Actions and resolution

Return integer `units[U,3]` in own slot order and binary `spawn[B]`. A unit row is `[code,dx,dy]`. See `params.MOVE_DELTAS`, `params.BUILD_ACTION_TYPE` and `env.BUILDING_COST`/`BUILDING_MIN_STAGE`.

| Code | Effect |
| --- | --- |
| 0 | Idle |
| 1, 2, 3, 4 | North (0,-1), east (+1,0), south (0,+1), west (-1,0) |
| 5, 6 | Mine at current tile, or transfer all cargo |
| 7 | Beam with relative offset |
| 8 | Solar, stage 1, 15 metal |
| 9 | Greenhouse, stage 2, 20 metal and 10 water |
| 10 | Extra habitat, stage 2, 50 metal and 20 water |
| 11 | Atmosphere processor, stage 3, 80 metal and 40 water |

`step` resolves beams, moves, rover work in ascending unit ID, spawns in team/building-slot order, refining and production, weather and victory. Movement wraps, uses a shared energy pool, costs double when leaving dust, and blocks on craters and buildings except own habitats. Own rovers can stack in own habitats. Outside them, stationary blockers cancel moves, a stable unit ID wins same-team destination ties, and rival conflicts and swaps can cancel moves. The planner avoids observed blockers and reserves own destinations. It cannot certify success against hidden obstacles, hidden energy costs or simultaneous rivals.

`_resolve_work` permits transfers at toroidal **Chebyshev** distance at most 1 from any own habitat cell, including diagonals and standing on the habitat. Transfers put cargo into raw stock. The economy refines after construction and spawning, so incoming cargo cannot fund either action on the same step. Mining needs a deposit and free combined cargo.

`_try_build` accepts all eight adjacent offsets, wrapping the anchor. Habitats cover `[ax:ax+2, ay:ay+2]` without wrapping. Other footprints are one tile. All footprint tiles must be plain, unoccupied after movement and in bounds. The guide calls for observable sites, which the planner enforces. The engine's build implementation does not check the sensor mask. Spawn uses a previously existing own habitat, 10 metal, a free rover slot, and the first empty tile in `Building.tiles()` order after movement. A same-turn build cannot spawn.

## Outcome

`_check_eliminations` removes a team's remaining entities after its last habitat is destroyed. With at most one surviving team, domination ends the match and sets termination. An all-eliminated match has no winner. Otherwise the 1024-step limit sets truncation, and ranking is by alive, stage, TP, total stored resources (energy + water + metal + raw ice + raw ore), then seeded random tiebreak. Domination takes precedence when it coincides with the step limit. Either ending returns terminal rewards `1 - rank/(N-1)` and `infos[agent]["winner"]` as a seat or None. There is no non-terminal reward.

## Protocol, opponent and replays

- The starter stdio driver instantiates `Agent(agent, revealed_params)` at the first protocol-2 message and passes NumPy observations and remaining overage time to `act`. It echoes the request step and ends when the runner sends `done`. The process is fresh for each match. The in-process adapter must reset between episodes.
- `runner.cli` and `runner.episode.run_game` default to three matches on the **same seed**, rotating seats. Use `--best-of 1` for exactly one full match and reverse bot arguments to set the other seat. `runner.tournament.run_bracket` rotates seats on a seeded list of intended distinct map seeds, drawn with replacement in this revision. Project evaluation reserves 24 guaranteed unique seeds.
- The official `kits/rules/main.py` instantiates `akaiwa.bots.RulesBot` in default non-aggressive mode with RNG seed equal to its seat. The validator's embedded opponent uses seed 0. For controlled in-process experiments, `project.scripts.seeds.opponent_seed` derives an independent RNG stream from case seed and opponent seat. Both variants must use the same path and seeds.
- `replay.RecordEpisode` writes format `delta`, version `0.2.0`, full snapshot at state 0, then state deltas, and one sparse per-seat action entry per transition. `load_replay` reconstructs snapshots. `actions[t]` are **issued** action rows by unit slot and spawn requests by building slot. Confirm successes by comparing `states[t]` and `states[t+1]`. `result` contains winner seat, ranks, team summaries, ending step, timing and frozen agents. Terminal snapshot supplies `done` and alive flags. The serializer omits `end_reason`. CLI `<prefix>_series.json` adds bot names and seat mapping.
- `BotProcess` allows 3 seconds per step plus a 60-second overage bank by default in full matches. `akaiwa validate` defaults to 40 steps in both seats and a shorter 15-second bank. Its import checks are advisory. The course Docker recipe installs CPU torch, disables network, caps the entire validator container at 2 GB and two CPUs, and accepts ZIPs up to 100 MB (target below that limit).
