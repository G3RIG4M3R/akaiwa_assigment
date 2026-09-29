"""`python -m akaiwa ...`: the `akaiwa` command without relying on PATH
(on Windows, pip's Scripts folder is often not on it)."""

from .runner.cli import main

main()
