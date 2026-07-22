# PPO baseline

Self-contained PPO (torch + numpy, no RL framework) that learns Akaiwa against the scripted `RulesBot`. It doubles as the project's trainability benchmark: the game is kept simple enough that this baseline can learn on Colab-class compute.

| file | role |
| --- | --- |
| `wrappers.py` | `AkaiwaSoloEnv` - single-team gym-style view: PPO controls all rover slots (10 actions each), spawning scripted, build directions auto-resolved, shaped reward, RulesBot opponents |
| `policy.py` | small CNN + 16 categorical heads + value head |
| `train.py` | PPO loop, checkpoints `model.pt`, logs `log.csv` |
| `evaluate.py` | greedy win-rate vs RulesBot on fresh seeds |
| `kit/` | submission wrapper: drop in `model.pt`, submit the folder |
| `akaiwa_ppo_colab.ipynb` | the whole workflow on Colab |

## Quick start

```bash
pip install -e ../..           # akaiwa engine
pip install torch              # CPU is fine locally
python train.py --total-steps 300000 --num-envs 8    # sanity run
python evaluate.py --episodes 20
```

macOS + conda note: if torch aborts with a libomp error, prefix commands with `KMP_DUPLICATE_LIB_OK=TRUE`.
