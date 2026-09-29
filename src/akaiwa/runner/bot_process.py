"""One agent subprocess speaking newline-delimited JSON over stdio.

Timing: `soft_limit` seconds per step are free;
anything beyond drains a per-match overage bank. An empty bank, a dead
process, or repeated garbage output freezes the bot (it plays noops from
then on) - the match itself always continues.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

WINDOWS = sys.platform == "win32"
MAX_CONSECUTIVE_ERRORS = 5
MAX_STDERR_BYTES = 2_000_000  # per-agent log cap; the pipe is drained regardless
STREAM_LIMIT = 4 * 1024 * 1024  # max bytes per stdout line before freezing


class BotProcess:
    def __init__(self, main_py: str | Path, agent: str,
                 soft_limit: float = 3.0, overage: float = 60.0,
                 log_dir: str | Path | None = None):
        self.main_py = Path(main_py).resolve()
        self.agent = agent
        self.soft_limit = soft_limit
        self.overage_left = overage
        self.frozen = False
        self.freeze_reason: str | None = None
        self.max_step_time = 0.0
        self.steps_answered = 0
        self._errors = 0
        self.log_path = Path(log_dir) / f"{agent}.log" if log_dir else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.proc: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task | None = None

    async def start(self):
        if not self.main_py.exists():
            raise FileNotFoundError(f"bot entrypoint not found: {self.main_py}")
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-u", str(self.main_py),
            cwd=self.main_py.parent,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=STREAM_LIMIT,
            # POSIX: own process group, so freeze/close can kill grandchildren
            # (Windows has no process groups; _kill_tree uses taskkill /T)
            start_new_session=not WINDOWS,
        )
        self._stderr_task = asyncio.create_task(self._pump_stderr())

    async def _pump_stderr(self):
        # chunked read: immune to arbitrarily long lines (readline would
        # raise on lines over the stream limit and kill the pump)
        # explicit utf-8: the Windows default codepage cannot encode every
        # character, and an encode error here would stop the drain
        f = (open(self.log_path, "w", encoding="utf-8", errors="replace")
             if self.log_path else None)
        written, truncated = 0, False
        try:
            while True:
                chunk = await self.proc.stderr.read(65536)
                if not chunk:
                    break
                if written >= MAX_STDERR_BYTES:
                    if not truncated:
                        truncated = True
                        notice = "[log truncated: output limit reached]\n"
                        if f:
                            f.write(notice)
                            f.flush()
                        else:
                            sys.stderr.write(f"[{self.agent}] {notice}")
                    continue  # keep draining so the child never blocks
                text = chunk.decode(errors="replace")
                written += len(text)
                if f:
                    f.write(text)
                    f.flush()
                else:
                    sys.stderr.write(f"[{self.agent}] {text}")
        except Exception:  # noqa: BLE001 - the pump must never poison close()
            pass
        finally:
            if f:
                f.close()

    def _freeze(self, reason: str):
        self.frozen = True
        self.freeze_reason = reason
        # a frozen bot plays noops; leaving its process running would let it
        # keep burning CPU against the live opponent's wall clock
        self._kill_tree()

    def _kill_tree(self):
        if self.proc is None or self.proc.returncode is not None:
            return
        try:
            if WINDOWS:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=10, check=True)
            else:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError,
                subprocess.SubprocessError):
            try:
                self.proc.kill()
            except ProcessLookupError:
                pass

    async def step(self, msg: dict) -> dict | None:
        """Send one message, await one action line. None => play noop."""
        if self.frozen:
            return None
        try:
            self.proc.stdin.write((json.dumps(msg) + "\n").encode())
            await self.proc.stdin.drain()
            t0 = time.monotonic()
            line = await asyncio.wait_for(
                self.proc.stdout.readline(),
                timeout=self.soft_limit + self.overage_left)
            elapsed = time.monotonic() - t0
            self.max_step_time = max(self.max_step_time, elapsed)
            self.steps_answered += 1
            if elapsed > self.soft_limit:
                self.overage_left -= elapsed - self.soft_limit
                if self.overage_left <= 0:
                    self._freeze("overage time exhausted")
                    return None
            if not line:
                self._freeze("process closed stdout")
                return None
            data = json.loads(line)
            self._errors = 0
            if data.get("step") != msg.get("step"):
                # extra/early lines shift every later response: freeze rather
                # than silently play one step behind
                self._freeze(f"desynchronized (echoed step "
                             f"{data.get('step')!r}, expected {msg.get('step')})")
                return None
            actions = data.get("actions")
            return actions if isinstance(actions, dict) else None
        except asyncio.TimeoutError:
            self._freeze("step timeout")
            return None
        except json.JSONDecodeError:
            # NOTE: must precede ValueError (JSONDecodeError subclasses it)
            self._errors += 1
            if self._errors >= MAX_CONSECUTIVE_ERRORS:
                self._freeze(f"{MAX_CONSECUTIVE_ERRORS} consecutive invalid lines")
            return None
        except ValueError:
            # oversized stdout line blew the stream limit
            self._freeze("oversized output line")
            return None
        except (BrokenPipeError, ConnectionResetError):
            self._freeze("process died")
            return None

    async def close(self, final_msg: dict | None = None):
        if self.proc is None:
            return
        try:
            if final_msg is not None and self.proc.stdin and not self.frozen:
                self.proc.stdin.write((json.dumps(final_msg) + "\n").encode())
                await self.proc.stdin.drain()
            if self.proc.stdin:
                self.proc.stdin.close()
        except (BrokenPipeError, ConnectionResetError):
            pass
        try:
            await asyncio.wait_for(self.proc.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            self._kill_tree()
            await self.proc.wait()
        if self._stderr_task:
            try:
                await self._stderr_task
            except Exception:  # noqa: BLE001 - never poison match teardown
                pass
