import shutil
import zipfile
from pathlib import Path

from akaiwa.runner.validate import validate

KITS = Path(__file__).parent.parent / "kits" / "python"


def test_validate_passes_starter_folder():
    assert validate(KITS / "starter", steps=25) == 0


def test_validate_passes_zip_with_nested_folder(tmp_path):
    z = tmp_path / "team_rocket.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in (KITS / "starter").iterdir():
            zf.write(f, f"team_rocket/{f.name}")
    assert validate(z, steps=25) == 0


def test_validate_fails_crashing_bot(tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "main.py").write_text("import sys; sys.exit(1)\n")
    assert validate(bad, steps=25) == 1


def test_validate_fails_missing_main(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "agent.py").write_text("x = 1\n")
    assert validate(empty, steps=25) == 1


def test_validate_fails_hanging_bot(tmp_path):
    slow = tmp_path / "slow"
    slow.mkdir()
    (slow / "main.py").write_text("import time\ntime.sleep(600)\n")
    assert validate(slow, steps=25, soft_limit=0.5, overage=1.0) == 1
