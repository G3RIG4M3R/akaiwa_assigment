import asyncio
import json
from pathlib import Path

from akaiwa.params import EnvParams
from akaiwa.runner import run_game, run_match

KITS = Path(__file__).parent.parent / "kits" / "python"
STARTER = str(KITS / "starter" / "main.py")
RULES = str(KITS / "rules" / "main.py")


def short_params():
    return EnvParams(max_steps=60)


def test_stdio_match_starter_vs_rules(tmp_path):
    res = asyncio.run(run_match(
        [STARTER, RULES], ["starter", "rules"], seed=1,
        out=tmp_path / "r.json", params=short_params()))
    assert res["steps"] == 60
    assert not res["frozen"], f"unexpected freeze: {res['frozen']}"
    assert (tmp_path / "r.json").exists()
    replay = json.loads((tmp_path / "r.json").read_text())
    assert replay["teams_meta"][1]["name"] == "rules"
    assert len(replay["states"]) == 61


def test_series_seat_rotation(tmp_path):
    res = asyncio.run(run_game(
        [STARTER, RULES], seed=1, best_of=2,
        out_prefix=str(tmp_path / "g"), params=short_params()))
    seats0 = res["matches"][0]["seats"]
    seats1 = res["matches"][1]["seats"]
    assert seats0["player_0"] == "starter" and seats1["player_0"] == "rules"
    assert sum(res["wins"]) <= 2


def test_crashing_bot_is_frozen_not_fatal(tmp_path):
    bad = tmp_path / "bad" / "main.py"
    bad.parent.mkdir()
    bad.write_text("import sys; sys.exit(1)\n")
    res = asyncio.run(run_match(
        [str(bad), RULES], ["bad", "rules"], seed=1, params=short_params()))
    assert res["steps"] == 60
    assert "player_0" in res["frozen"]
