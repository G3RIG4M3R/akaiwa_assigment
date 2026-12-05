"""Stdio driver - DO NOT EDIT. Put your strategy in agent.py.

Reads one JSON message per step from stdin, calls Agent.act, prints one JSON
action line to stdout. Anything you print to stderr shows up in the runner's
log for your agent (use it for debugging).
"""

import json
import sys

from agent import Agent
from kit import actions_to_json, obs_from_json

EXPECTED_PROTOCOL = 2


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
            if msg.get("protocol") != EXPECTED_PROTOCOL:
                print(f"protocol mismatch: engine speaks {msg.get('protocol')}, "
                      f"this kit expects {EXPECTED_PROTOCOL}; update your kit "
                      f"from the current starter", file=sys.stderr)
                sys.exit(1)
            agent = Agent(msg["agent"], msg["revealed_params"])
        actions = agent.act(obs_from_json(msg["obs"]),
                            msg.get("remainingOverageTime", 0.0))
        # the step echo lets the runner detect desync; do not remove it
        print(json.dumps({"actions": actions_to_json(actions),
                          "step": msg["step"]}), flush=True)


if __name__ == "__main__":
    main()
