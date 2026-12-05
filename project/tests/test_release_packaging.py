from zipfile import ZipFile

import pytest

from project.scripts.package_agent import (
    check_imports, deterministic_zip, neptun_name, safe_zip_entries,
)


def test_deterministic_zip_and_path_checks(tmp_path):
    entries = {"core/__init__.py": b"", "main.py": b"import core\n"}
    left, right = tmp_path / "left.zip", tmp_path / "right.zip"
    deterministic_zip(left, entries)
    deterministic_zip(right, dict(reversed(list(entries.items()))))
    assert left.read_bytes() == right.read_bytes()
    assert safe_zip_entries(left) == entries
    with ZipFile(tmp_path / "bad.zip", "w") as archive:
        archive.writestr("../outside", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        safe_zip_entries(tmp_path / "bad.zip")


def test_neptun_and_dependency_closure():
    assert neptun_name("ABC123") == "ABC123"
    with pytest.raises(ValueError, match="NEPTUN"):
        neptun_name("../bad")
    check_imports({"agent.py": b"from .core import x", "core/__init__.py": b"x = 1"})
    with pytest.raises(ValueError, match="Missing relative"):
        check_imports({"agent.py": b"from .core.x import x"})
    with pytest.raises(ValueError, match="unavailable"):
        check_imports({"agent.py": b"import pandas"})
