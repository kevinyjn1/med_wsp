"""What long jobs need from this machine: mains power and free disk space.

The Mac drains its battery under a GPU job and macOS sleeps when it is empty, and a full disk leaves no room for
swap. A job calls `wait_for_ac_power` between units of work, so it pauses on battery and continues by itself when
the charger is back, and `require_free_disk` before it starts something large.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path


def on_ac_power() -> bool:
    """True on mains power, and on any machine where that cannot be told (a server has no battery)."""
    tool = shutil.which("pmset") if sys.platform == "darwin" else None
    if tool is None:
        return True
    report = subprocess.run([tool, "-g", "batt"], capture_output=True, text=True, check=False).stdout
    return "Battery Power" not in report


def wait_for_ac_power(label: str = "", poll_seconds: float = 30.0) -> float:
    """Block while the machine runs on battery. Returns the seconds waited."""
    if on_ac_power():
        return 0.0
    start = time.time()
    print(
        f"[{time.strftime('%H:%M:%S')}] on battery: {label or 'job'} paused until mains power is back",
        flush=True,
    )
    while not on_ac_power():
        time.sleep(poll_seconds)
    waited = time.time() - start
    print(
        f"[{time.strftime('%H:%M:%S')}] mains power is back after {waited / 60:.1f} min: continuing",
        flush=True,
    )
    return waited


def free_disk_gb(path: Path | str | None = None) -> float:
    """Free space on the disk that holds `path` (the home folder by default), in GB."""
    return shutil.disk_usage(path or Path.home()).free / 1e9


def require_free_disk(min_gb: float, path: Path | str | None = None) -> None:
    free = free_disk_gb(path)
    if free < min_gb:
        raise SystemExit(
            f"only {free:.1f} GB free on disk, {min_gb:.0f} GB needed: free space and start again"
        )
