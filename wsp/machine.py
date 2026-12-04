"""What long jobs need from this machine: mains power and free disk space.

The Mac drains its battery under a GPU job and macOS sleeps when it is empty, and a full disk leaves no room for
swap. A job calls `wait_for_ac_power` between units of work, so it pauses on battery or on a nearly empty
battery (a weak charger does not keep up with a GPU job) and continues by itself when there is power again, `require_free_disk` before it starts something large, and `stop_when_disk_is_low` once, so
that it ends itself before the disk is full.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

DISK_LOW_EXIT_CODE = 75  # EX_TEMPFAIL: free disk space and start the job again


def on_ac_power() -> bool:
    """True on mains power, and on any machine where that cannot be told (a server has no battery)."""
    tool = shutil.which("pmset") if sys.platform == "darwin" else None
    if tool is None:
        return True
    report = subprocess.run([tool, "-g", "batt"], capture_output=True, text=True, check=False).stdout
    return "Battery Power" not in report


def battery_percent() -> int | None:
    """The battery's charge in percent, or None on a machine without one."""
    tool = shutil.which("pmset") if sys.platform == "darwin" else None
    if tool is None:
        return None
    report = subprocess.run([tool, "-g", "batt"], capture_output=True, text=True, check=False).stdout
    found = re.search(r"(\d+)%", report)
    return int(found.group(1)) if found else None


def power_is_enough(charge_needed: int) -> bool:
    """On mains power with at least `charge_needed` percent in the battery (or no battery at all)."""
    charge = battery_percent()
    return on_ac_power() and (charge is None or charge >= charge_needed)


def wait_for_ac_power(label: str = "", poll_seconds: float = 30.0, low: int = 15, resume: int = 30) -> float:
    """Block while the machine runs on battery or its charge is under `low` percent. Returns the seconds waited.

    The second case is a charger that delivers less than a GPU job draws: the charge falls although the machine
    is plugged in, and at about 2 % macOS hibernates. The job then waits, idle, until the charge is back at
    `resume` percent, so on such a charger it runs in stretches.
    """
    if power_is_enough(low):
        return 0.0
    start = time.time()
    why = "on battery" if not on_ac_power() else f"battery at {battery_percent()} % on a weak charger"
    print(
        f"[{time.strftime('%H:%M:%S')}] {why}: {label or 'job'} paused until there is mains power and "
        f"{resume} % charge",
        flush=True,
    )
    while not power_is_enough(resume):
        time.sleep(poll_seconds)
    waited = time.time() - start
    print(
        f"[{time.strftime('%H:%M:%S')}] power is back after {waited / 60:.1f} min: continuing",
        flush=True,
    )
    return waited


def free_disk_gb(path: Path | str | None = None) -> float:
    """Free space on the disk that holds `path` (the home folder by default), in GB."""
    return shutil.disk_usage(path or Path.home()).free / 1e9


def require_free_disk(min_gb: float, path: Path | str | None = None) -> None:
    free = free_disk_gb(path)
    if free < min_gb:
        raise SystemExit(f"only {free:.1f} GB free on disk, {min_gb:g} GB needed: free space and start again")


def stop_when_disk_is_low(floor_gb: float, path: Path | str | None = None, poll_seconds: float = 0.5) -> None:
    """Watch the disk from a background thread and end this process at once when less than `floor_gb` is free.

    A model that does not fit in memory pushes other programs into swap, and swap grows on the same disk until
    it is full. Ending the process is the only thing that stops that growth, so this does not wait for the job
    to reach a safe point: the job must be one that resumes from its output files. Swap has grown by 0.5 GB per
    second on this machine, so the disk ends up to 1 GB under the floor: choose the floor with that in mind.
    """

    def watch() -> None:
        while free_disk_gb(path) >= floor_gb:
            time.sleep(poll_seconds)
        print(
            f"[{time.strftime('%H:%M:%S')}] only {free_disk_gb(path):.1f} GB free on disk (floor {floor_gb:g} GB): "
            "stopping. Free space and start again; the run resumes.",
            flush=True,
        )
        os._exit(DISK_LOW_EXIT_CODE)

    threading.Thread(target=watch, name="disk-guard", daemon=True).start()
