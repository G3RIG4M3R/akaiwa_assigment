"""Regression tests for the issues found in the deep review pass: engine
robustness, rule corrections, runner containment, and tournament fairness."""

import asyncio
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from akaiwa import AkaiwaEnv, RecordEpisode
from akaiwa.bots import RulesBot
from akaiwa.params import (
    A_BEAM, A_EAST, A_WEST, BUILD_ACTION_TYPE, EnvParams, HABITAT, PLAIN,
)
from akaiwa.replay import sanitize_annotations
from akaiwa.runner import tournament as tmod
from akaiwa.runner.episode import run_match
from akaiwa.runner.tournament import _first_round_pairs, run_bracket

KITS = Path(__file__).parent.parent / "kits"


def noop_actions(env):
    p = env.state.params
    return {a: {"units": np.zeros((p.max_units, 3), dtype=int),
                "spawn": np.zeros(p.max_buildings, dtype=int)}
            for a in env.agents}


# --------------------------------------------------------------- engine

def test_malformed_actions_never_crash_the_match():
    env = AkaiwaEnv(num_teams=2)
    env.reset(seed=0)
    garbage = [
        {"spawn": [1, 0]},                       # missing units
        {"units": [1, 2]},                       # not a multiple of 3
        {"units": "abc", "spawn": "xyz"},        # strings
        {"units": [[1, 2], [3]], "spawn": None}, # ragged
        {"units": [[2 ** 70, 0, 0]]},            # overflow
        "not even a dict",
        None,
    ]
    for g in garbage:
        env.step({"player_0": g, "player_1": noop_actions(env)["player_1"]})
    assert env.state.step == len(garbage)


def test_storm_observed_duration_matches_revealed_param():
    env = AkaiwaEnv(num_teams=2,
                    params=EnvParams(storm_period=10, storm_duration=5))
    obs, _ = env.reset(seed=0)
    active = []
    for _ in range(30):
        obs, *_ = env.step(noop_actions(env))
        if obs["player_0"]["storm"]:
            active.append(env.state.step)
    first_storm = [s for s in active if s <= 20]
    assert len(first_storm) == 5, f"observed {first_storm}"


def test_cross_team_swap_bounces_same_team_swap_allowed():
    env = AkaiwaEnv(num_teams=2)
    env.reset(seed=0)
    st = env.state
    a = st.team_units(0)[0]
    b = st.team_units(1)[0]
    st.terrain[14:18, 14:18] = PLAIN
    a.x, a.y = 15, 15
    b.x, b.y = 16, 15
    acts = noop_actions(env)
    acts["player_0"]["units"][a.slot] = (A_EAST, 0, 0)
    acts["player_1"]["units"][b.slot] = (A_WEST, 0, 0)
    env.step(acts)
    assert (a.x, a.y) == (15, 15), "enemy swap must bounce"
    assert (b.x, b.y) == (16, 15)

    c, d = st.team_units(0)[0], st.team_units(0)[1]
    st.terrain[10:14, 10:14] = PLAIN
    c.x, c.y = 11, 11
    d.x, d.y = 12, 11
    acts = noop_actions(env)
    acts["player_0"]["units"][c.slot] = (A_EAST, 0, 0)
    acts["player_0"]["units"][d.slot] = (A_WEST, 0, 0)
    env.step(acts)
    assert (c.x, c.y) == (12, 11), "own-team swap stays legal"
    assert (d.x, d.y) == (11, 11)


def test_stale_spawn_not_honored_by_same_step_replacement():
    env = AkaiwaEnv(num_teams=2,
                    params=EnvParams(hp_habitat=1, beam_cost=1, beam_range=5))
    env.reset(seed=0)
    st = env.state
    p = st.params
    # second habitat keeps team 0 alive when the first is destroyed
    spare = env._add_building(st, 0, HABITAT, 14, 14)
    assert spare is not None
    hab0 = st.team_buildings(0, HABITAT)[0]
    doomed_slot = hab0.slot
    # a team-0 builder ready to rebuild a habitat the same step
    builder = st.team_units(0)[0]
    st.terrain[20:24, 20:24] = PLAIN
    builder.x, builder.y = 20, 20
    st.teams[0].metal, st.teams[0].water, st.teams[0].stage = 200, 200, 2
    # enemy destroys the doomed habitat in the beam phase
    shooter = st.team_units(1)[0]
    shooter.x, shooter.y = hab0.x - 2, hab0.y
    st.teams[1].energy = 100
    n_before = len(st.team_units(0))
    acts = noop_actions(env)
    acts["player_1"]["units"][shooter.slot] = (A_BEAM, 2, 0)
    acts["player_0"]["units"][builder.slot] = (10, 1, 0)  # build habitat east
    acts["player_0"]["spawn"][doomed_slot] = 1  # aimed at the doomed one
    env.step(acts)
    new_habs = st.team_buildings(0, HABITAT)
    assert any(b.slot == doomed_slot for b in new_habs), "slot was reused"
    assert len(st.team_units(0)) == n_before, \
        "spawn aimed at a dead building must not fire from its replacement"


def test_reset_does_not_mutate_caller_params():
    params = EnvParams()
    env = AkaiwaEnv(num_teams=3, params=params)
    env.reset(seed=0)
    assert params.num_teams == 2  # dataclass default untouched


def test_domination_is_terminated_timeout_is_truncated():
    env = AkaiwaEnv(num_teams=2,
                    params=EnvParams(beam_cost=1, beam_range=5, hp_habitat=1))
    env.reset(seed=0)
    st = env.state
    u = st.team_units(0)[0]
    hab1 = st.team_buildings(1, HABITAT)[0]
    u.x, u.y = hab1.x - 2, hab1.y
    st.teams[0].energy = 100
    acts = noop_actions(env)
    acts["player_0"]["units"][u.slot] = (A_BEAM, 2, 0)
    _obs, _r, term, trunc, _i = env.step(acts)
    assert term["player_0"] and not trunc["player_0"]

    env2 = AkaiwaEnv(num_teams=2, params=EnvParams(max_steps=3))
    env2.reset(seed=0)
    while env2.agents:
        _obs, _r, term, trunc, _i = env2.step(noop_actions(env2))
    assert trunc["player_0"] and not term["player_0"]


# --------------------------------------------------------------- replay

def test_non_finite_annotations_rejected():
    assert sanitize_annotations([
        {"t": "mark", "x": float("nan"), "y": 1},
        {"t": "mark", "x": float("inf"), "y": 1},
        {"t": "circle", "x": 1, "y": 1, "r": float("-inf")},
        {"t": "mark", "x": 2, "y": 3},
    ]) == [{"t": "mark", "x": 2.0, "y": 3.0}]


def test_replay_files_never_contain_nan(tmp_path):
    env = RecordEpisode(AkaiwaEnv(num_teams=2))
    env.reset(seed=0)
    acts = noop_actions(env.env)
    acts["player_0"]["annotations"] = [{"t": "mark", "x": float("nan"), "y": 5}]
    env.step(acts)
    path = env.save(tmp_path / "r.json")
    text = path.read_text()
    assert "NaN" not in text and "Infinity" not in text
    json.loads(text)


def test_recorded_actions_clipped_to_engine_caps():
    env = RecordEpisode(AkaiwaEnv(num_teams=2))
    env.reset(seed=0)
    p = env.env.state.params
    acts = noop_actions(env.env)
    acts["player_0"]["units"] = np.ones((p.max_units + 8, 3), dtype=int)
    acts["player_0"]["spawn"] = np.ones(p.max_buildings + 8, dtype=int)
    env.step(acts)
    entry = env.replay["actions"][0]["player_0"]
    assert max(int(k) for k in entry["units"]) < p.max_units
    assert max(entry["spawn"]) < p.max_buildings


# --------------------------------------------------------------- rules bot

def test_rules_bot_builds_avoid_building_tiles():
    env = AkaiwaEnv(num_teams=2)
    obs, infos = env.reset(seed=0)
    bots = {a: RulesBot(a, infos[a]["revealed_params"], seed=i)
            for i, a in enumerate(env.agents)}
    bad = 0
    for _ in range(250):
        acts = {a: bots[a].act(obs[a]) for a in env.agents}
        st = env.state
        btiles = st.building_tile_map()
        for a in env.agents:
            t = int(a.split("_")[1])
            for u in st.team_units(t):
                atype, dx, dy = acts[a]["units"][u.slot]
                if int(atype) in BUILD_ACTION_TYPE:
                    tgt = ((u.x + int(dx)) % 32, (u.y + int(dy)) % 32)
                    if tgt in btiles:
                        bad += 1
        obs, *_ = env.step(acts)
    assert bad == 0


# --------------------------------------------------------------- runner

def _bot_dir(tmp_path, name, body):
    d = tmp_path / name
    d.mkdir()
    (d / "main.py").write_text(body)
    return str(d / "main.py")


RESPONSIVE = '''\
import json, sys
{extra_top}
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("done"):
        break
    {extra_step}
    print(json.dumps({{"actions": {{}}, "step": msg["step"]}}), flush=True)
'''


def test_oversized_stdout_line_freezes_not_crashes(tmp_path):
    body = RESPONSIVE.format(
        extra_top="", extra_step='print("x" * 6_000_000, flush=True)')
    bad = _bot_dir(tmp_path, "big", body)
    res = asyncio.run(run_match(
        [bad, str(KITS / "rules" / "main.py")], ["big", "rules"],
        seed=1, params=EnvParams(max_steps=20), verbose=0))
    assert res["steps"] == 20
    assert "oversized" in res["frozen"].get("player_0", "")


def test_oversized_stderr_survives(tmp_path):
    body = RESPONSIVE.format(
        extra_top="", extra_step='print("e" * 200_000, file=sys.stderr)')
    noisy = _bot_dir(tmp_path, "noisy", body)
    res = asyncio.run(run_match(
        [noisy, str(KITS / "rules" / "main.py")], ["noisy", "rules"],
        seed=1, params=EnvParams(max_steps=15), verbose=0))
    assert res["steps"] == 15
    assert "player_0" not in res["frozen"]


def test_desynchronized_bot_frozen(tmp_path):
    body = '''\
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("done"):
        break
    print(json.dumps({"actions": {}, "step": msg["step"]}), flush=True)
    print(json.dumps({"actions": {}, "step": msg["step"]}), flush=True)
'''
    dup = _bot_dir(tmp_path, "dup", body)
    res = asyncio.run(run_match(
        [dup, str(KITS / "rules" / "main.py")], ["dup", "rules"],
        seed=1, params=EnvParams(max_steps=15), verbose=0))
    assert res["steps"] == 15
    assert "desynchronized" in res["frozen"].get("player_0", "")


def test_missing_bot_is_start_failure_not_crash(tmp_path):
    res = asyncio.run(run_match(
        [str(tmp_path / "ghost" / "main.py"), str(KITS / "rules" / "main.py")],
        ["ghost", "rules"], seed=1, params=EnvParams(max_steps=10), verbose=0))
    assert res["steps"] == 10
    assert "failed to start" in res["frozen"].get("player_0", "")


# --------------------------------------------------------------- tournament

def test_first_round_pairs_pads_byes_to_round_one_only():
    pairs = _first_round_pairs(["a", "b", "c", "d", "e"])
    byes = [p for p in pairs if p[1] is None]
    assert len(byes) == 3 and len(pairs) == 4
    # winners count is a power of two, so later rounds have no byes
    assert len(pairs) * 2 - len(byes) == 5


def test_bracket_five_players_no_double_byes(tmp_path, monkeypatch):
    import shutil
    subs = tmp_path / "subs"
    subs.mkdir()
    for n in ["a", "b", "c", "d", "e"]:
        shutil.copytree(KITS / "starter", subs / n)
    t = asyncio.run(run_bracket(
        subs, tmp_path / "out", num_seeds=3, seed=3,
        params=EnvParams(max_steps=20), verbose=0))
    assert t["champion"] in {"a", "b", "c", "d", "e"}
    for r, matches in enumerate(t["rounds"]):
        if r > 0:
            assert all(m["p2"] is not None for m in matches), \
                f"bye found in round {r}"


def test_bracket_survives_erroring_games(tmp_path, monkeypatch):
    import shutil
    subs = tmp_path / "subs"
    subs.mkdir()
    for n in ["a", "b"]:
        shutil.copytree(KITS / "starter", subs / n)

    async def explode(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(tmod, "run_match", explode)
    t = asyncio.run(run_bracket(subs, tmp_path / "out", num_seeds=3, seed=1))
    assert t["champion"] in {"a", "b"}
    games = t["rounds"][0][0]["games"]
    assert games and all(g["error"] for g in games)
    assert (tmp_path / "out" / "tournament.json").exists()


def test_zip_bomb_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(tmod, "MAX_EXTRACTED_MB", 1)
    z = tmp_path / "bomb.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bomb/main.py", "x = 1\n")
        zf.writestr("bomb/payload.bin", b"\0" * 3_000_000)
    with pytest.raises(SystemExit, match="decompresses"):
        tmod._safe_extract(z, tmp_path / "target")
