import asyncio
import json
import shutil
import zipfile
from pathlib import Path

from akaiwa.params import EnvParams
from akaiwa.runner.tournament import discover_players, run_bracket

KITS = Path(__file__).parent.parent / "kits"


def _make_submissions(tmp_path, names):
    subs = tmp_path / "subs"
    subs.mkdir()
    for i, name in enumerate(names):
        if i == 0:  # first one arrives as a Canvas-style zip with a nested dir
            z = subs / f"{name}.zip"
            with zipfile.ZipFile(z, "w") as zf:
                for f in (KITS / "starter").iterdir():
                    zf.write(f, f"{name}-kit/{f.name}")
        else:
            shutil.copytree(KITS / "starter", subs / name)
    return subs


def test_discover_handles_zips_and_folders(tmp_path):
    subs = _make_submissions(tmp_path, ["alice", "bob", "carol"])
    players = discover_players(subs, tmp_path / "work")
    assert set(players) == {"alice", "bob", "carol"}
    assert all(p.name == "main.py" for p in players.values())
    # zips are extracted into the work dir, never into the submissions dir
    assert not (subs / "alice" / "main.py").exists()
    assert (tmp_path / "work" / "alice").exists()


def test_discover_reextracts_stale_kits(tmp_path):
    subs = _make_submissions(tmp_path, ["alice", "bob"])
    work = tmp_path / "work"
    discover_players(subs, work)
    marker = work / "alice" / "alice-kit" / "STALE"
    marker.write_text("old")
    discover_players(subs, work)  # re-extraction wipes previous contents
    assert not marker.exists()


def test_bracket_three_players_with_bye(tmp_path):
    subs = _make_submissions(tmp_path, ["alice", "bob", "carol"])
    out = tmp_path / "party"
    t = asyncio.run(run_bracket(
        subs, out, num_seeds=3, seed=7,
        params=EnvParams(max_steps=30), verbose=0))

    assert t["champion"] in {"alice", "bob", "carol"}
    assert len(t["rounds"]) == 2                     # semis (1 bye) + final
    disk = json.loads((out / "tournament.json").read_text())
    assert disk["champion"] == t["champion"]
    bye = [m for m in t["rounds"][0] if m["p2"] is None]
    assert len(bye) == 1 and bye[0]["winner"] == bye[0]["p1"]
    played = [m for r in t["rounds"] for m in r if m["p2"] is not None]
    for m in played:
        assert 1 <= len(m["games"]) <= 3
        seeds = [g["seed"] for g in m["games"]]
        assert len(set(seeds)) == len(seeds)         # different map seeds
        for g in m["games"]:
            assert (out / g["replay"]).exists()
