"""Stdio driver - DO NOT EDIT. Put your strategy in agent.py.

Reads one JSON message per step from stdin, calls Agent.act, prints one JSON
action line to stdout. Anything you print to stderr shows up in the runner's
log for your agent (use it for debugging).
"""

import json
import sys

from agent import Agent
from kit import actions_to_json, obs_from_json


def main():
    agent = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg.get("done"):
            break
        if agent is None:
            agent = Agent(msg["agent"], msg["revealed_params"])
        actions = agent.act(obs_from_json(msg["obs"]),
                            msg.get("remainingOverageTime", 0.0))
        print(json.dumps({"actions": actions_to_json(actions)}), flush=True)


if __name__ == "__main__":
    main()
