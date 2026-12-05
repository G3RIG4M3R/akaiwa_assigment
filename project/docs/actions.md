# Macro action schema v1

`MacroPlanner(revealed_params).plan(encoded_observation)` builds candidates for one observed turn. `resolve_actions(plan, choices)` consumes one integer macro ID per rover slot and returns `ResolvedActions`. Pass `as_dict()` to the kit protocol or wrap that action dictionary under the original seat key for the engine. Training and inference should use these same entry points.

| ID | Macro | Primitive at goal |
| --- | --- | --- |
| 0 | Idle | Noop |
| 1 | Collect ore | Mine on visible ore with free cargo |
| 2 | Collect ice | Mine on visible ice with free cargo |
| 3 | Deliver cargo | Transfer from any legal square within Chebyshev distance one of an own habitat cell |
| 4 | Build solar | Construct at a visible plain site |
| 5 | Build greenhouse | Construct at a visible plain site |
| 6 | Build extra habitat | Construct on four visible plain cells, without straddling a seam |
| 7 | Build atmosphere processor | Construct at a visible plain site |
| 8 | Explore | Take the final cardinal step into an adjacent unseen cell |

The plan exposes a boolean `mask[U,9]` and float32 `features[U,9,2]`. The last axis is availability (0/1) and movement distance divided by the number of grid cells. Unavailable features are both zero. Idle is always available, and it is the sole candidate for inactive slots. Distance is zero when mining, transferring or construction can be issued immediately. Exploration distance includes the final step into fog. Candidate tuples carry the first primitive, primary target and distance. Construction candidates also carry footprint and costs. The Stage 03 model can flatten the macro features per rover and combine them with the [observation schema](observations.md). Record the schema versions in checkpoints.

## Routing

The planner groups goals into shared reverse breadth-first searches over the four toroidal cardinal neighbors. All three singleton construction types reuse geometry and route distances when they are eligible. First steps prefer shorter routes, then target coordinates and staging offset order, then north, east, south, west. Equally short alternatives remain available to execute the selected macro when two rovers want the same first cell. An alternate route may lead toward another equally close target for the same macro.

Paths may use known walkable terrain from the current view or terrain memory. Current sensor data takes precedence. Navigation avoids known craters, observed rival rovers and reported blocking footprints. Own habitats remain passable for their rovers. Occupied own non-habitat tiles are conservatively excluded from paths except as the occupying rover's start. The engine allows some safe swaps or moves into vacated positions that this plan omits. A reported rival habitat implies the whole 2×2 footprint, even if only one cell currently has sensor coverage. Exploration approaches reachable known frontiers or enters adjacent unknown terrain as its final step. Memory-disabled planning uses current terrain only.

Construction checks the revealed costs, required stage, free buildings, current sensor-visible plain tiles and observed occupancy. It searches staging tiles at any adjacent offset outside the new footprint. The anchor can wrap, and a multi-cell footprint must fit in bounds. Mining requires a correct currently visible deposit at the rover's position. Transfer can use any point in range of an existing own habitat. The planner relies on no sampled physics values. Hidden obstacles, movement energy and simultaneous moves can cause the engine to reject a request.

## Reservations and spawn

The resolver rotates the active slot order by the public step. It handles movement first and reserves destinations, with stacking permitted on own habitats. It then reserves immediate construction footprints, one building slot per build and metal/water, avoiding tiles reserved for movement. This ordering follows the engine's movement-before-construction structure. Each accepted construction already fits all joint reservations, irrespective of the engine's unit-ID order. A contested action with no equivalent movement alternative emits a noop and a rejection record. The selected macro remains the actor's decision.

Spawn is a shared heuristic for both memory variants. It requests at most one rover after accounting for construction metal. The default rover target is six, bounded by the revealed slot limit, and the post-purchase buffer is ten metal. It chooses the earliest existing own habitat slot with a free footprint cell after considering current occupants and reserved move destinations. A cell currently occupied counts as occupied even if its rover requested a move. Build and spawn cannot spend same-tick refining output.

`observe_actions(before, resolved, after)` counts requests and separately counts successes supported by consecutive observations. It reports unconfirmed moves by slot so the next planning cycle can use newly visible terrain. Public slot data lacks entity IDs. Same-turn death and spawn that could reuse a slot may make some changes ambiguous, so the observer conservatively omits those successes. A final replay audit can use engine entity IDs offline. Beams are outside these macros.
