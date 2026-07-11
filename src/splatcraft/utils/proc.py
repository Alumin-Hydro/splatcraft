"""Subprocess helpers."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)


def run_streaming(
    cmd: list[str],
    not_found_hint: str = "",
    env: dict[str, str] | None = None,
) -> None:
    """Run a command, streaming output to the log as it arrives.

    Streaming rather than capturing matters for the long stages: training can run for
    hours, and buffering all of it gives no progress and loses everything on timeout.
    """
    log.info("Running: %s", " ".join(cmd))

    # A child Python process whose stdout is a pipe encodes using the system locale, not
    # UTF-8. On a cp936/GBK box that makes nerfstudio's rich output raise
    # UnicodeEncodeError inside the child and take the whole training run down with it.
    # Pin the child to UTF-8 and decode it as UTF-8 on this side.
    child_env = dict(os.environ if env is None else env)
    child_env["PYTHONIOENCODING"] = "utf-8"

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=child_env,
        )
    except FileNotFoundError as e:
        raise RuntimeError(f"Could not execute {cmd[0]!r}. {not_found_hint}".strip()) from e

    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        log.debug("  %s", line)
        tail.append(line)
        del tail[:-40]

    if proc.wait() != 0:
        log.error("Command failed (%d). Last output:\n%s", proc.returncode, "\n".join(tail))
        raise RuntimeError(f"Command failed ({proc.returncode}): {cmd[0]}")


def find_executable(name: str) -> str:
    """Locate an executable on PATH, falling back to the active venv's script dir."""
    found = shutil.which(name)
    if found:
        return found

    prefix = Path(sys.prefix)
    for candidate in (
        prefix / "Scripts" / f"{name}.exe",  # Windows
        prefix / "bin" / name,               # POSIX
    ):
        if candidate.exists():
            return str(candidate)

    raise FileNotFoundError(f"{name} not found on PATH or in {prefix}")
