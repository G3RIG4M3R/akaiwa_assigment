# Official PPO baseline and planned changes

The engine, scripted opponent, baseline and starter protocol are from [Akaiwa](https://github.com/tamastheactual/akaiwa) at the pinned revision in [Stage 00](../artifacts/stages/00.md), under the upstream [MIT license](../../LICENSE). The project copies the two required starter protocol files byte-for-byte. The observation and action components under `project/kit/core` are project additions. The baseline was inspected from source.

| Area | Pinned PPO baseline | Project design |
| --- | --- | --- |
| Spatial input | `AkaiwaSoloEnv._encode` has 12 current planes, implicit plain, binary own/rival rover presence, summed types of own cargo at the last written slot, and coarse building groups. Ten scalar features. | 28 current and remembered planes with separate terrain, fog, stacked counts, HP, ice and ore, and all four footprint types. Seat-normalized global and per-rover inputs. |
| Memory | Per-step feed-forward policy and current fog-masked map. | Static terrain memory with last-seen age. Controlled ablation disables persistent channels and remembered routing. |
| Network | `Policy` uses convolution widths 16/32/32 with two stride-2 layers, a flattened 256-unit trunk, slot-specific categorical logits and a scalar value head. | Full-resolution circular convolutions, location-indexed rover features and a shared per-rover actor, with masked pooled features for a team critic. |
| Actions | Ten options per slot, including raw cardinal movement and three build choices with automatic offsets. Spawn is scripted with target 8 and 15 extra metal. No habitat construction option. | Nine masked intents including exploration and habitat construction. Deterministic routing and reservations execute the selected intent one tick at a time. Spawn starts with target 6 and 10 extra metal. |
| Reward | `AkaiwaSoloEnv.step` shapes from positive aggregate cargo delta, net water/metal delta including spending, TP above existing habitat trickle, stage delta and terminal placement. | Track mined and delivered cargo from own transitions, reward TP above a single starting habitat's trickle and keep the stage/placement terms. |
| Training | `train.py` runs in-process synchronous environments, controls seat 0, draws map seeds from an environment RNG, computes rollout GAE and clipped PPO, and saves policy weights and CSV means. | Keep in-process PPO and the official opponent, with explicit disjoint seed streams, matched ablation runs and checkpoint/result lineage. |
| Evaluation | `evaluate.py` uses greedy seat-0 evaluation and a fresh wrapper RNG. The kit similarly uses greedy CPU logits and reorders team axes. | Greedy masked choices using the same encoder and resolver as training, paired full matches across 24 reserved seeds and balanced seats. |

The intended architectural and reward changes still require learned weights and same-protocol evaluation to measure their effects.
