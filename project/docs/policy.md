# Shared rover policy and kit runtime

`MatchRuntime.prepare` encodes one observation and builds its immutable candidate tuples. `Policy.select` consumes the resulting tensor batch. `MatchRuntime.resolve` translates the selected macro IDs back to native engine arrays.

| Component | Input and output |
| --- | --- |
| Circular spatial encoder | Three 3×3 stride-one convolutions, 28 → 12 → 16 → 16 channels, each followed by ReLU. Maintains the full toroidal grid resolution. |
| Team context | Mean/max of each spatial channel concatenated with 19 global scalars. Linear 51 → 64 and ReLU. |
| Shared rover embedding | Gather 16 spatial values at each rover, concatenate 64 team values, 10 rover features and 18 candidate features. Shared linear layers 108 → 64 → 32 with ReLU. |
| Actor | Linear 32 → 9 logits per slot. The action mask applies before sampling or greedy selection. |
| Critic | Masked mean and max of the live 32-value embeddings, plus team context. Linear 128 → 64 → 1. |

The network has 28,102 trainable parameters. The modest convolution widths follow the planned full-resolution design and limit CPU compute. Rover permutations permute logits and preserve the critic output before resolution. Greedy choice uses the lowest index on equal eligible logits. Log probability and entropy sum over live slots, with exactly zero contribution from inactive slots. Training can divide entropy by live slot count for its loss while retaining the actual joint log probability for ratios.

The portable checkpoint holds two files alongside `agent.py`. `weights.pt` is a tensor state dictionary. `model.json` identifies model architecture, memory variant, normalizations by observation schema version, candidate and spawn semantics by action version, configured spawn limits, reward version, training run ID and learner steps. The loader requires the exact schema and finite float32 values, loads onto CPU with a strict state dictionary, and constructs the network once per agent. A separate training lineage manifest records file hashes. An artifact marked `debug-untrained` exercises the kit mechanics and is ineligible for packaging.

The official runner launches a new process and agent per match. A match runtime owns its terrain memory. The shared encoder resets on a drop to step zero. A reused in-process encoder must reset explicitly between same-clock resets. The protocol files at the kit root are copied from the upstream starter.
