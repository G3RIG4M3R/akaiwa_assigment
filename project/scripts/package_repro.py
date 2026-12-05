"""Export the exact trainer, frozen runtime source, protocol and minimal reproduction evidence."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from project.scripts.evaluate_held_out import ENGINE_REVISION, PROJECT, ROOT, frozen_members, read_json
from project.scripts.package_agent import deterministic_zip, safe_zip_entries
from project.training.train import sha256, write_json

SCRIPTS = (
    "analyze_held_out", "audit_actions", "evaluate_development", "evaluate_held_out",
    "freeze_experiment", "plot_learning", "seeds", "warm_start",
)
ROOT_FILES = ("LICENSE", "README.md", "pyproject.toml", "Dockerfile",
              "kits/rules/main.py", "kits/starter/main.py", "kits/starter/kit.py")
NOTES = b"""# Reproduce the Akaiwa agent

This is a standalone source export of the pinned MIT-licensed Akaiwa engine
and the project training code. Read project/docs/experiments.md for the actual
pilot, training, selection, and evaluation commands.

From this directory, install the declared Python dependencies.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -c project/requirements-dev.lock -e '.[dev]'
.venv/bin/python -m pip install -r project/requirements-cpu.txt
.venv/bin/python -m pip install -r project/requirements-plots.txt
.venv/bin/python -m project.training.train --config project/configs/repro_debug.json --out smoke
```

For the recorded matched runs, use experiment_memory.json and
experiment_no_memory.json and their own training-only imitation warm starts.
The resolved configurations and initializers are under
project/artifacts/experiments. The frozen weight and optimizer checkpoints,
the development/held-out manifests, and held-out protocol are included.

To rerun the held-out comparison on the frozen bytes, use
`.venv/bin/python -m project.scripts.evaluate_held_out --out held-out --workers 4`,
then run `project.scripts.analyze_held_out` on that output with the same Python.
The case list is spent for model development and must stay fixed for reproduction.
"""


def reproduction_bytes() -> dict[str, bytes]:
    freeze = read_json(PROJECT / "artifacts/frozen/manifest.json")
    files = [ROOT / path for path in ROOT_FILES]
    files += sorted((ROOT / "src/akaiwa").rglob("*.py"))
    for folder in ("kit", "training"):
        files += sorted((PROJECT / folder).rglob("*.py"))
    files += [PROJECT / "scripts" / f"{name}.py" for name in SCRIPTS]
    files += sorted((PROJECT / "configs").glob("*.json"))
    files += sorted(PROJECT.glob("requirements-*"))
    files += [PROJECT / "README.md", *sorted((PROJECT / "docs").glob("*.md"))]
    files += [PROJECT / "artifacts/evaluation/protocol.json",
              PROJECT / "artifacts/frozen/manifest.json"]
    for variant in ("memory", "no_memory"):
        frozen_members(variant)
        files += [
            PROJECT / "artifacts/experiments" / variant / name for name in
            ("config_resolved.json", "initialization.json", "warm_start.pt")
        ]
        files += [
            PROJECT / "artifacts/frozen" / variant / name for name in
            ("config_resolved.json", "weights.pt", "model.json", "lineage.json", "train.pt")
        ]
    result = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in files}
    result["REPRODUCE.md"] = NOTES
    result["SOURCE.json"] = (json.dumps({"engine_revision": ENGINE_REVISION,
                                         "training_source_sha256": freeze["training_source_sha256"]},
                                        indent=2) + "\n").encode()
    return result


def extraction_smoke(archive: Path) -> dict:
    entries = safe_zip_entries(archive)
    with tempfile.TemporaryDirectory(prefix="akaiwa-repro-") as work:
        source = Path(work)
        for name, data in entries.items():
            dest = source / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        env = {**os.environ, "PYTHONPATH": str(source / "src"), "OPENBLAS_NUM_THREADS": "1"}
        check = (
            "from pathlib import Path; import akaiwa; "
            "from project.scripts.evaluate_held_out import checked_manifest; "
            "assert Path(akaiwa.__file__).is_relative_to(Path.cwd()); "
            "assert len(checked_manifest()['cases']) == 24"
        )
        subprocess.run([sys.executable, "-c", check], cwd=source, env=env, check=True, timeout=60)
        proc = subprocess.run(
            [sys.executable, "-m", "project.training.train", "--config",
             "project/configs/repro_debug.json", "--out", "smoke"],
            cwd=source, env=env, capture_output=True, text=True, timeout=120, check=True,
        )
        print(proc.stdout, end="")
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, end="")
        summary = read_json(source / "smoke/summary.json")
        environment = read_json(source / "smoke/environment.json")
        if (summary["env_steps"] != 128 or summary["optimizer_steps"] != 8
                or environment["source_sha256"] != read_json(source / "SOURCE.json")["training_source_sha256"]):
            raise ValueError("Clean export smoke did not match the recorded training source")
    return {"archive_sha256": sha256(archive), "archive_bytes": archive.stat().st_size,
            "source_sha256": environment["source_sha256"], "smoke": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    deterministic_zip(args.out, reproduction_bytes())
    summary = extraction_smoke(args.out)
    write_json(args.evidence, summary)
    print(json.dumps(summary, indent=2))
