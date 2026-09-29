"""Submission validator: `akaiwa validate my_submission.zip`.

Participants run this before submitting (ideally inside the eval Docker
image, so "works on my machine" means "works on tournament day"). Checks:

1. structure: exactly one kit with main.py at the top level or one deep
2. protocol: the bot boots, answers every step in time, is never frozen
3. both seats: one short match as player_0 and one as player_1
4. activity: the agent issues at least one non-noop action (warn if not)
5. timing: max step wall-time vs the 3 s limit

Exit code 0 = pass (warnings allowed), 1 = fail.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from ..params import EnvParams
from ..replay import load_replay
from .episode import run_match

# self-contained opponent written to a temp dir (the akaiwa package does not
# ship the kits/ folder, so the scripted opponent is embedded here)
RULES_OPPONENT = '''\
import json, sys
from akaiwa.bots import RulesBot
from akaiwa.kit import actions_to_json, obs_from_json

bot = None
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    if msg.get("done"):
        break
    if bot is None:
        bot = RulesBot(msg["agent"], msg["revealed_params"], seed=0)
    print(json.dumps({"actions": actions_to_json(bot.act(obs_from_json(msg["obs"]))),
           "step": msg["step"]}), flush=True)
'''


MAX_ZIP_MB = 100
# best-effort scan for imports that rely on things evaluation does not
# provide (network is disabled; extra processes are unsupported); warnings
# only - the Docker sandbox is the real enforcement
SUSPICIOUS_IMPORTS = ("requests", "urllib", "socket", "http", "ftplib",
                      "smtplib", "subprocess")


class Report:
    def __init__(self):
        self.failed = False

    def ok(self, msg):
        print(f"  [ok]   {msg}")

    def warn(self, msg):
        print(f"  [warn] {msg}")

    def fail(self, msg):
        print(f"  [FAIL] {msg}")
        self.failed = True


def _find_main(root: Path, rep: Report) -> Path | None:
    direct = root / "main.py"
    if direct.exists():
        return direct
    nested = sorted(root.glob("*/main.py"))
    if len(nested) == 1:
        rep.ok(f"main.py found one level deep ({nested[0].parent.name}/)")
        return nested[0]
    if len(nested) > 1:
        rep.fail(f"multiple main.py candidates: {[str(p) for p in nested]}")
        return None
    rep.fail("no main.py at the top level or one folder deep")
    return None


def _scan_imports(kit_root: Path, rep: Report) -> None:
    import re
    pattern = re.compile(
        r"^\s*(?:import|from)\s+(" + "|".join(SUSPICIOUS_IMPORTS) + r")\b",
        re.MULTILINE)
    hits = []
    for py in kit_root.rglob("*.py"):
        for m in pattern.finditer(py.read_text(errors="replace")):
            hits.append(f"{py.name}: {m.group(1)}")
    if hits:
        rep.warn("imports that depend on facilities evaluation does not "
                 "provide (network is disabled): "
                 + ", ".join(sorted(set(hits))))


def _agent_acted(replay_path: Path, agent: str) -> bool:
    replay = load_replay(replay_path)
    return any(step.get(agent, {}).get("units") or step.get(agent, {}).get("spawn")
               for step in replay["actions"])


async def _run_checks(main_py: Path, workdir: Path, rep: Report,
                      steps: int, soft_limit: float, overage: float) -> None:
    opp_dir = workdir / "_opponent"
    opp_dir.mkdir()
    (opp_dir / "main.py").write_text(RULES_OPPONENT)
    params = EnvParams(max_steps=steps)

    acted = False
    for seat in (0, 1):
        bots = [str(main_py), str(opp_dir / "main.py")]
        names = ["submission", "opponent"]
        if seat == 1:
            bots.reverse()
            names.reverse()
        agent = f"player_{seat}"
        out = workdir / f"validate_seat{seat}.json"
        res = await run_match(bots, names, seed=seat + 1, out=out,
                              params=params, soft_limit=soft_limit,
                              overage=overage,
                              log_dir=workdir / "logs", verbose=0)
        frozen = res["frozen"].get(agent)
        if frozen:
            rep.fail(f"seat {seat}: bot frozen ({frozen})")
        else:
            timing = res["timing"][agent]
            rep.ok(f"seat {seat}: completed {res['steps']} steps, "
                   f"max step {timing['max_step_s']}s")
            if timing["max_step_s"] > soft_limit * 0.5:
                rep.warn(f"seat {seat}: slowest step is over half the "
                         f"{soft_limit}s limit")
        acted = acted or _agent_acted(out, agent)
        log = workdir / "logs" / f"{agent}.log"
        if log.exists() and log.stat().st_size > 0:
            text = log.read_text(encoding="utf-8", errors="replace")
            tail = text.strip().splitlines()[-5:]
            rep.warn("stderr output (last lines): " + " | ".join(tail))

    if acted:
        rep.ok("agent issues real actions (not only noops)")
    else:
        rep.warn("agent only ever noops; protocol works but it will not "
                 "score points")


def validate(submission: str | Path, steps: int = 40,
             soft_limit: float = 3.0, overage: float = 15.0) -> int:
    submission = Path(submission)
    rep = Report()
    print(f"validating {submission}")
    # Windows can refuse to delete files a just-killed bot still holds;
    # a leftover temp dir must not turn a finished check into a crash
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        workdir = Path(td)
        if submission.suffix == ".zip":
            if " " in submission.stem:
                rep.warn("zip name contains spaces; use teamname.zip")
            size_mb = submission.stat().st_size / 1e6
            if size_mb > MAX_ZIP_MB:
                rep.fail(f"zip is {size_mb:.0f} MB; the limit is {MAX_ZIP_MB} MB")
                return 1
            kit_root = workdir / "kit"
            try:
                from .tournament import _safe_extract
                _safe_extract(submission, kit_root)
                rep.ok("zip extracts cleanly (decompressed size within budget)")
            except SystemExit as e:
                rep.fail(str(e))
                return 1
            except (zipfile.BadZipFile, OSError) as e:
                rep.fail(f"cannot extract zip: {e}")
                return 1
        elif submission.is_dir():
            kit_root = workdir / "kit"
            shutil.copytree(submission, kit_root)
        else:
            rep.fail("submission must be a .zip or a folder")
            return 1

        main_py = _find_main(kit_root, rep)
        if main_py is None:
            return 1
        _scan_imports(kit_root, rep)
        try:
            asyncio.run(_run_checks(main_py, workdir, rep, steps,
                                    soft_limit, overage))
        except Exception as e:  # noqa: BLE001 - report anything to the participant
            rep.fail(f"validator crashed while running the bot: {e!r}")

    print("result: FAIL, fix the [FAIL] lines above" if rep.failed
          else "result: PASS, ready to submit")
    return 1 if rep.failed else 0
