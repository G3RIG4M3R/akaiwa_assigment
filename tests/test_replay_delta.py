import json

import numpy as np

from akaiwa import AkaiwaEnv, RecordEpisode
from akaiwa.bots import RulesBot
from akaiwa.replay import decompress_replay, load_replay, sanitize_annotations


def _play(compress, steps=60, seed=5):
    env = RecordEpisode(AkaiwaEnv(num_teams=2), compress=compress)
    obs, infos = env.reset(seed=seed)
    bots = {a: RulesBot(a, infos[a]["revealed_params"], seed=i)
            for i, a in enumerate(env.env.agents)}
    for _ in range(steps):
        if not env.env.agents:
            break
        env.step({a: bots[a].act(obs[a]) for a in env.env.agents})
        obs = env.env._observations()
    return env


def test_delta_roundtrip_equals_full():
    full = _play(compress=False).replay
    delta = _play(compress=True).replay
    assert delta["format"] == "delta"
    restored = decompress_replay(delta)
    assert restored["states"] == full["states"]


def test_delta_is_smaller(tmp_path):
    full = _play(compress=False)
    delta = _play(compress=True)
    fp = full.save(tmp_path / "full.json")
    dp = delta.save(tmp_path / "delta.json")
    assert dp.stat().st_size < fp.stat().st_size / 2


def test_load_replay_decompresses(tmp_path):
    env = _play(compress=True)
    path = env.save(tmp_path / "r.json")
    replay = load_replay(path)
    assert replay["format"] == "full"
    assert all("units" in s and "teams" in s for s in replay["states"])
    json.dumps(replay)  # still serializable


def test_annotations_sanitized_and_recorded():
    assert sanitize_annotations([
        {"t": "circle", "x": 1, "y": 2, "r": 3},
        {"t": "text", "x": 0, "y": 0, "s": "x" * 200},
        {"t": "evil", "x": 0, "y": 0},
        {"t": "line", "x1": 0},                  # missing fields -> dropped
        "garbage",
    ]) == [
        {"t": "circle", "x": 1.0, "y": 2.0, "r": 3.0},
        {"t": "text", "x": 0.0, "y": 0.0, "s": "x" * 48},
    ]

    env = RecordEpisode(AkaiwaEnv(num_teams=2))
    env.reset(seed=0)
    p = env.env.state.params
    acts = {"player_0": {
        "units": np.zeros((p.max_units, 3), dtype=int),
        "spawn": np.zeros(p.max_buildings, dtype=int),
        "annotations": [{"t": "mark", "x": 5, "y": 6}],
    }}
    env.step(acts)
    assert env.replay["actions"][0]["player_0"]["annotations"] == \
        [{"t": "mark", "x": 5.0, "y": 6.0}]
