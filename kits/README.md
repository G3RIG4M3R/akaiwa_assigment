# Kits

Everything a participant touches lives here. The complete walkthrough, from setup to submission, is [docs/STUDENT_GUIDE.md](../docs/STUDENT_GUIDE.md).

| kit | what it is |
| --- | --- |
| [starter/](starter/) | the submission template: `main.py` + `kit.py` (protocol glue, do not edit) and `agent.py` (your code) |
| [ppo/](ppo/) | reinforcement-learning baseline: training loop, evaluation, Colab notebook, and a packaged submission wrapper |
| [rules/](rules/) | the built-in scripted opponent as a runnable kit, for sparring: `akaiwa my_bot/main.py kits/rules/main.py` |

Quick start:

```bash
pip install -e ".[dev]"                                  # repo root
akaiwa kits/starter/main.py kits/rules/main.py -o replays/game
akaiwa validate kits/starter                             # submission check
```
