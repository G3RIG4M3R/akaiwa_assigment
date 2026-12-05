# Assignment acceptance evidence

Statuses below apply to the final assignment criteria. Stage-level checks are recorded in [Stage 00](stages/00.md), [Stage 01](stages/01.md), [Stage 02](stages/02.md), [Stage 03](stages/03.md) and [Stage 04](stages/04.md). The numeric IDs follow the local plan.

| Gate | Final criterion | Status and evidence |
| --- | --- | --- |
| A01 | Trained neural inference | NOT RUN. Neural selection intervention and kit parity passed with debug weights. [Stage 03](stages/03.md) |
| A02 | Neural spatial extractor | NOT RUN. Spatial input, circular CNN and gradient checks passed. [Stage 03](stages/03.md) |
| A03 | Movement in final replay | NOT RUN. Controlled engine transition passed. [Stage 02](stages/02.md) |
| A04 | Mining in final replay | NOT RUN. Controlled engine transition passed. [Stage 02](stages/02.md) |
| A05 | Transfers in final replay | NOT RUN. Controlled engine transition passed. [Stage 02](stages/02.md) |
| A06 | Construction in final replay | NOT RUN. Controlled engine transition passed. [Stage 02](stages/02.md) |
| A07 | Spawning in final replay | NOT RUN. Controlled engine transition passed. [Stage 02](stages/02.md) |
| A08 | Persistent state | NOT RUN. Terrain memory and ablation encoding tests passed. [Stage 01](stages/01.md) |
| A09 | Substantive change and measured effect | NOT RUN. Source comparison complete in [baseline notes](../docs/baseline.md). |
| A10 | Immutable wrappers in extracted kit | NOT RUN. Both runtime copies match the pinned starter bytes. [Source hashes](stages/00-logs/wrapper-sha256.log) |
| A11 | Docker validator | BLOCKED. Docker executable unavailable. [Build attempt](stages/00-logs/docker-build.log) |
| A12 | Implementation quality | NOT RUN. Observation and action suites passed and planner profiled. [Stage 02](stages/02.md) |
| A13 | Learning curves | NOT RUN. Instrumented PPO smoke completed on real games. [Stage 04](stages/04.md) |
| A14 | Full greedy held-out games | NOT RUN. [24 balanced cases reserved](../configs/held_out.json). |
| A15 | Verified win rate | NOT RUN |
| A16 | Matched no-memory training | NOT RUN |
| A17 | Matched no-memory evaluation | NOT RUN |
| A18 | Training reproducibility | NOT RUN. CPU smoke, restore and clean source verified. [Stage 04](stages/04.md) |
| A19 | Evaluated weights match shipped weights | NOT RUN |
| A20 | Mini report | NOT RUN |
| A21 | Presentation PDF and PPTX | NOT RUN |
| A22 | Final-policy replay demonstration | NOT RUN |
| A23 | Tournament declaration | NOT RUN |
| A24 | Attendance | NOT RUN |
| A25 | NEPTUN-named standalone agent ZIP | NOT RUN |
| A26 | Moodle ZIP | NOT RUN |
| A27 | Provenance and authentic training history | NOT RUN. [Upstream attribution recorded](../docs/baseline.md). |
| A28 | Release reproducibility | NOT RUN |
| A29 | Student upload | NOT RUN |
