# Assignment acceptance evidence

Statuses below apply to the final assignment criteria. Stage-level checks are recorded in [Stage 00](stages/00.md), [Stage 01](stages/01.md), [Stage 02](stages/02.md), [Stage 03](stages/03.md), [Stage 04](stages/04.md), [Stage 05](stages/05.md), [Stage 06](stages/06.md) and [Stage 07](stages/07.md). The numeric IDs follow the local plan.

| Gate | Final criterion | Status and evidence |
| --- | --- | --- |
| A01 | Trained neural inference | PASS. Neural selection, trained kit parity and frozen PPO tensor lineage verified. [Stage 05](stages/05.md) |
| A02 | Neural spatial extractor | NOT RUN. Spatial input, circular CNN and gradient checks passed. [Stage 03](stages/03.md) |
| A03 | Movement in final replay | PASS. Confirmed in a full official held-out replay from the frozen model. [Replay audit](evaluation/action-proof.json) |
| A04 | Mining in final replay | PASS. Confirmed in a full official held-out replay from the frozen model. [Replay audit](evaluation/action-proof.json) |
| A05 | Transfers in final replay | PASS. Confirmed in a full official held-out replay from the frozen model. [Replay audit](evaluation/action-proof.json) |
| A06 | Construction in final replay | PASS. Confirmed in a full official held-out replay from the frozen model. [Replay audit](evaluation/action-proof.json) |
| A07 | Spawning in final replay | PASS. Confirmed in a full official held-out replay from the frozen model. [Replay audit](evaluation/action-proof.json) |
| A08 | Persistent state | NOT RUN. Terrain memory and ablation encoding tests passed. [Stage 01](stages/01.md) |
| A09 | Substantive change and measured effect | NOT RUN. Source comparison complete in [baseline notes](../docs/baseline.md). |
| A10 | Immutable wrappers in extracted kit | PASS. Extracted runtime copies match the pinned starter bytes. [Kit smoke](stages/07-logs/kit-smoke.json) |
| A11 | Docker validator | BLOCKED. The exact kit passed local validation. Docker build returned 127. [Validation status](stages/07-logs/validation.json) |
| A12 | Implementation quality | NOT RUN. Observation and action suites passed and planner profiled. [Stage 02](stages/02.md) |
| A13 | Learning curves | PASS. Plots regenerated from both 24-episode matched training runs. [Plots](experiments/learning-curves.pdf) |
| A14 | Full greedy held-out games | PASS. 24 distinct full matches, 12 per seat. [Stage 06](stages/06.md) |
| A15 | Verified win rate | PASS. 2/24 wins, verified from official replays. [Stage 06](stages/06.md) |
| A16 | Matched no-memory training | PASS. Independent warm start and PPO, matched seeds and budgets. [Freeze](frozen/manifest.json) |
| A17 | Matched no-memory evaluation | PASS. 24 matched full matches and paired estimates. [Stage 06](stages/06.md) |
| A18 | Training reproducibility | PASS. Exact reproduction source export ran 128 transitions after clean extraction. [Reproduction smoke](stages/07-logs/reproduction-smoke.json) |
| A19 | Evaluated weights match shipped weights | PASS. Packaged weights match the frozen selected checkpoint and held-out weight hash. [Kit smoke](stages/07-logs/kit-smoke.json) |
| A20 | Mini report | NOT RUN |
| A21 | Presentation PDF and PPTX | NOT RUN |
| A22 | Final-policy replay demonstration | NOT RUN |
| A23 | Tournament declaration | NOT RUN |
| A24 | Attendance | NOT RUN |
| A25 | NEPTUN-named standalone agent ZIP | BLOCKED. Correctly named standalone ZIP built and locally validated. Official Docker approval remains open. [Stage 07](stages/07.md) |
| A26 | Moodle ZIP | NOT RUN |
| A27 | Provenance and authentic training history | NOT RUN. [Upstream attribution recorded](../docs/baseline.md). |
| A28 | Release reproducibility | NOT RUN. Source, weights, settings and untouched held-out seed list frozen. [Freeze](frozen/manifest.json) |
| A29 | Student upload | NOT RUN |
