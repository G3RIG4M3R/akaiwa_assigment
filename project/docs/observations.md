# Observation schema v1

`ObservationEncoder(agent, revealed_params, use_memory=True).encode(raw)` accepts NumPy observations or JSON lists. It validates field shapes, masks and supported values, then puts the observing team first on team-axis fields. Grid coordinates and the original `Observation.seat` remain in engine coordinates. The rank and reward adapter should use original seats. All features are float32 and bounded in [0,1]. Positions are int64 `[U,2]`, with `[0,0]` for dead or invalid slots. The boolean `alive[U]` must mask these slots when gathering features. The encoder reads the observation and selected revealed parameters. It creates no engine or cross-match state.

## Spatial tensor `[28,X,Y]`

| Index | Planes in order | Values |
| --- | --- | --- |
| 0–5 | unseen, plain, ice, ore, crater, dust | Current terrain one-hot. A fogged cell is unseen even if the input carries another terrain code there. |
| 6 | sensor | Current boolean visibility. |
| 7–8 | own rovers, rival rovers | Counts divided by own slot capacity `U` and aggregate rival capacity `U*(N-1)`, respectively. |
| 9–10 | own ice, own ore | Cargo sums divided by `U*rover_cargo`, one plane per resource. |
| 11–12 | own HP, rival HP | HP sums divided by the corresponding slot capacity times `rover_hp`. |
| 13–16 | own habitat, solar, greenhouse, atmo | Binary footprint masks, including all four cells of each own habitat. |
| 17–20 | rival habitat, solar, greenhouse, atmo | Binary footprints clipped to the current sensor mask. The reported anchor and type remain in the decoded observation, so routing can avoid the complete implied habitat footprint. |
| 21–25 | last plain, ice, ore, crater, dust | Last observed terrain one-hot. Never-seen cells are zero in all five. |
| 26 | ever seen | Binary known-terrain mask. |
| 27 | last-seen age | `(step - last_seen_step) / (max_steps + 1)` for known cells, 1 for unknown cells. |

Count, HP and cargo planes aggregate rovers sharing a cell. Invalid entity coordinates and masked slots are excluded before spatial indexing. Rival rover rows must be visible. A visible rival habitat can have a fogged anchor. Only observed static terrain persists. `known_terrain` overlays current observations on last-known terrain, with -1 for still unknown cells.

## Global vector `[19]`

The order is energy, water, metal, raw ice, raw ore, own TP, own stage, maximum rival TP, maximum rival stage, fraction of rivals alive, day, storm, elapsed, remaining, own rover count and four own building counts (habitat, solar, greenhouse, atmo). Rival maxima use public score arrays, including any eliminated rival. Energy uses the revealed cap. Stage uses 3. Time uses `max_steps`. Entity counts use their slot limits. Water and metal use `log1p(value)/log1p(300)` clipped to [0,1]. Raw stocks use the same transform with the revealed refining divisor minus one as scale. TP uses the same transform with `max_steps * tp_per_atmo` as scale.

## Per-rover tensor `[U,10]`

The order is HP, ice cargo, ore cargo, free cargo, five current terrain indicators (plain, ice, ore, crater, dust), and alive. HP uses the revealed HP cap. Cargo and free capacity use the total cargo cap. Dead slots have an all-zero row. Candidate availability and route costs form a separate feature tensor in Stage 02. The network checkpoint should store this observation version and the action schema version.

## Memory lifecycle

Memory initializes unknown. Each new step records valid visible cells, and repeated calls at the same clock leave memory unchanged. A drop to step zero resets memory. Other backward steps raise an error. Call `reset()` explicitly when reusing an encoder across in-process episode resets, including consecutive step-zero episodes. Separate envs and agents each own their encoder. With `use_memory=False`, all seven memory planes are zero, `known_terrain` is the current terrain, and no memory object is allocated. Shapes and current features are shared with the memory-enabled variant.
