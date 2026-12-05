# Assignment acceptance evidence

Statuses below apply to the final assignment criteria. Stage-level checks are recorded in [Stage 00](stages/00.md), [Stage 01](stages/01.md), [Stage 02](stages/02.md), [Stage 03](stages/03.md), [Stage 04](stages/04.md), [Stage 05](stages/05.md), [Stage 06](stages/06.md), [Stage 07](stages/07.md), [Stage 08](stages/08.md) and [Stage 09](stages/09.md). The numeric IDs follow the local plan.

| Gate | Final criterion | Status and evidence |
| --- | --- | --- |
| A01 | Trained neural inference | PASS. Neural selection, trained kit parity and frozen PPO tensor lineage verified. [Stage 05](stages/05.md) |
| A02 | Neural spatial extractor | PASS. Circular CNN, gradient tests and actual architecture diagram. [Report](presentation/mini_report.pdf) |
| A03 | Movement in final replay | PASS. Confirmed in a full official held-out replay from the frozen model. [Replay audit](evaluation/action-proof.json) |
| A04 | Mining in final replay | PASS. Confirmed in a full official held-out replay from the frozen model. [Replay audit](evaluation/action-proof.json) |
| A05 | Transfers in final replay | PASS. Confirmed in a full official held-out replay from the frozen model. [Replay audit](evaluation/action-proof.json) |
| A06 | Construction in final replay | PASS. Confirmed in a full official held-out replay from the frozen model. [Replay audit](evaluation/action-proof.json) |
| A07 | Spawning in final replay | PASS. Confirmed in a full official held-out replay from the frozen model. [Replay audit](evaluation/action-proof.json) |
| A08 | Persistent state | PASS. Terrain memory tests, full enabled checkpoint and report explanation. [Report](presentation/mini_report.pdf) |
| A09 | Substantive change and measured effect | PASS. Architecture and macro changes with a matched, negative held-out ablation. [Report](presentation/mini_report.pdf) |
| A10 | Immutable wrappers in extracted kit | PASS. Extracted runtime copies match the pinned starter bytes. [Kit smoke](stages/07-logs/kit-smoke.json) |
| A11 | Docker validator | PASS. The exact kit passed in both seats in the pinned Docker image with network disabled and resource caps. [Docker log](stages/07-logs/docker-validation.log) |
| A12 | Implementation quality | PASS. Clean source suite, runtime source review and dependency closure. [Final audit](stages/09.md) |
| A13 | Learning curves | PASS. Plots regenerated from both 24-episode matched training runs. [Plots](experiments/learning-curves.pdf) |
| A14 | Full greedy held-out games | PASS. 24 distinct full matches, 12 per seat. [Stage 06](stages/06.md) |
| A15 | Verified win rate | PASS. 2/24 wins, verified from official replays. [Stage 06](stages/06.md) |
| A16 | Matched no-memory training | PASS. Independent warm start and PPO, matched seeds and budgets. [Freeze](frozen/manifest.json) |
| A17 | Matched no-memory evaluation | PASS. 24 matched full matches and paired estimates. [Stage 06](stages/06.md) |
| A18 | Training reproducibility | PASS. Exact reproduction source export ran 128 transitions after clean extraction. [Reproduction smoke](stages/07-logs/reproduction-smoke.json) |
| A19 | Evaluated weights match shipped weights | PASS. Packaged weights match the frozen selected checkpoint and held-out weight hash. [Kit smoke](stages/07-logs/kit-smoke.json) |
| A20 | Mini report | PASS. Verified two-page report with actual model and evaluation. [Report](presentation/mini_report.pdf) |
| A21 | Presentation PDF and PPTX | PASS. Six matching slides and timed notes. [PPTX](presentation/presentation.pptx) |
| A22 | Final-policy replay demonstration | PASS. Official viewer excerpt from audited frozen-policy game. [Clip](presentation/replay_clip.mp4) |
| A23 | Tournament declaration | PASS. Student confirmed opting out. [Presentation PDF](presentation/presentation.pdf) |
| A24 | Attendance | PREPARED. The student presents using the checked deck and rehearsal notes. [Notes](presentation/presenter-notes.md) |
| A25 | NEPTUN-named standalone agent ZIP | PASS. NEPTUN-named standalone ZIP, 123,542 bytes, passed official Docker validation. [Stage 07](stages/07.md) |
| A26 | Moodle ZIP | PASS. Extracted 122 members and verified the exact nested Docker-validated kit. [Outer audit](stages/09-logs/outer-audit.json) |
| A27 | Provenance and authentic training history | PASS. Upstream attribution, assistance disclosure, actual run history and lineage inspected. [Final audit](stages/09.md) |
| A28 | Release reproducibility | PASS. Frozen source, two checkpoints, isolated held-out cases and extraction smoke independently checked. [Final audit](stages/09.md) |
| A29 | Student upload | PENDING. The student uploads the verified outer ZIP to Moodle. [Final audit](stages/09.md) |
