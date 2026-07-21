# Python kit

Copy `starter/` and edit `agent.py` — that file is your whole submission
surface. `main.py` and `kit.py` are the protocol glue; don't touch them.

## Run a match locally

```bash
pip install -e ".[dev]"          # from the repo root, once
akaiwa my_bot/main.py kits/python/rules/main.py --seed 42 -o replays/game
```

`kits/python/rules/` is the built-in scripted opponent (not submittable).
2–4 bots per match; best-of-3 with seat rotation by default.

## Protocol (what main.py handles for you)

One JSON message per line on stdin:

```json
{"agent": "player_0", "step": 0, "obs": {...},
 "remainingOverageTime": 60.0, "revealed_params": {...}}
```

(`revealed_params` only on the first message; a final `{"done": true}` ends
the match.) Your reply, one line on stdout:

```json
{"actions": {"units": [[type, dx, dy], ...], "spawn": [0, 1, ...]}}
```

You have 3 seconds per step; overruns drain a 60-second per-match bank, after
which your bot is frozen (plays noops). Print debug info to **stderr**, never
stdout.

Train however you like — `from akaiwa import AkaiwaEnv` gives you the exact
engine in-process (fast, no JSON) — then load your policy inside `agent.py`.
Remember: several physics parameters are hidden and randomized per game.
