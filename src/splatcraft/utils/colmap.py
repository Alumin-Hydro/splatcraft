"""Locating and launching COLMAP."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

COLMAP_HINT = (
    "Install COLMAP from https://colmap.github.io and put it on PATH, "
    "or set colmap_binary in the config to a full path."
)


def find_colmap(binary: str = "colmap") -> str:
    """Resolve the COLMAP executable, or raise FileNotFoundError."""
    exe = shutil.which(binary)
    if exe:
        return exe
    if Path(binary).is_file():
        return str(Path(binary).resolve())
    raise FileNotFoundError(f"COLMAP executable {binary!r} not found. {COLMAP_HINT}")


def colmap_env(exe: str) -> dict[str, str]:
    """Build the environment COLMAP needs to actually load.

    The official Windows build ships as <root>/bin/colmap.exe with every DLL it depends
    on in a sibling <root>/lib. With only bin/ on PATH the exe dies at load time with
    0xC0000135 (STATUS_DLL_NOT_FOUND) before printing anything -- so do what the
    bundled COLMAP.bat launcher does and put lib/ on PATH as well.
    """
    env = os.environ.copy()

    lib = Path(exe).resolve().parent.parent / "lib"
    if not lib.is_dir():
        return env

    env["PATH"] = os.pathsep.join(filter(None, [str(lib), env.get("PATH", "")]))
    plugins = lib / "plugins"
    if plugins.is_dir():
        env["QT_PLUGIN_PATH"] = os.pathsep.join(
            filter(None, [str(plugins), env.get("QT_PLUGIN_PATH", "")])
        )
    return env


def verify_colmap(binary: str = "colmap") -> tuple[bool, str]:
    """Check COLMAP is present *and* can actually start. Returns (ok, detail).

    Being on PATH is not enough: a Windows install whose DLLs aren't reachable resolves
    fine and then fails to launch. Run it and see.
    """
    try:
        exe = find_colmap(binary)
    except FileNotFoundError:
        return False, COLMAP_HINT

    try:
        result = subprocess.run(
            [exe, "-h"],
            capture_output=True, text=True, timeout=30, env=colmap_env(exe),
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"{exe} could not be executed: {e}"

    if result.returncode != 0:
        return False, (
            f"{exe} exits with {result.returncode} (0x{result.returncode & 0xFFFFFFFF:08X}) "
            f"-- the install looks broken or is missing its DLLs."
        )

    banner = (result.stdout or result.stderr).strip().splitlines()
    return True, banner[0] if banner else exe
