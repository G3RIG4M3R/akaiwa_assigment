"""RulesBot as a stdio kit - the built-in scripted opponent, runnable via
`akaiwa your_bot/main.py kits/rules/main.py`. Requires the akaiwa package
(not a submission template; start from kits/starter)."""

import json
import sys

from akaiwa.bots import RulesBot
from akaiwa.kit import actions_to_json, obs_from_json


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg.get("done"):
            break
        if bot is None:
            assert msg.get("protocol") == 2, "protocol mismatch: update this kit"
            bot = RulesBot(msg["agent"], msg["revealed_params"],
                           seed=int(msg["agent"].split("_")[1]))
        actions = bot.act(obs_from_json(msg["obs"]))
        print(json.dumps({"actions": actions_to_json(actions),
                          "step": msg["step"]}), flush=True)


if __name__ == "__main__":
    main()
