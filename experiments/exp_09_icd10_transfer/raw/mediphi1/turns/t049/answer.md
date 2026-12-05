The edited-only retry also failed before producing results, so the problem is not resolved by avoiding a second model evaluation. I will check the control snapshot, installed files, and notebook memory footprint before retrying. I will release large cached arrays that can be reloaded from disk, without changing the saved candidate or control. These execution failures do not count as evidence for or against either edit.

```python
# Hypothesis: the control failures are an execution-resource problem, not a measured behavioral effect.
import gc
import os
import shutil
from pathlib import Path
import numpy as np
import torch

work = Path(WORK)

def directory_inventory(path):
    return {
        str(p.relative_to(path)): p.stat().st_size
        for p in path.rglob("*") if p.is_file()
    }

saved_control_inventory = directory_inventory(work / "control_alpha2")
installed_inventory = directory_inventory(work / "edited")
print("CONTROL FILE CHECK", {
    "snapshot_files": len(saved_control_inventory),
    "installed_files": len(installed_inventory),
    "same_names_and_sizes": saved_control_inventory == installed_inventory,
    "snapshot_GiB": round(sum(saved_control_inventory.values()) / 2**30, 3),
    "installed_GiB": round(sum(installed_inventory.values()) / 2**30, 3),
    "free_disk_GiB": round(shutil.disk_usage(work).free / 2**30, 3),
})
assert saved_control_inventory == installed_inventory
print("FILE EXAMPLES", list(saved_control_inventory.items())[:3])

released = []
for name, value in list(globals().items()):
    if name.startswith("_"):
        continue
    if isinstance(value, torch.Tensor):
        size = value.numel() * value.element_size()
    elif isinstance(value, np.ndarray):
        size = value.nbytes
    else:
        continue
    if size >= 64 * 2**20:
        released.append((name, type(value).__name__, tuple(value.shape),
                         round(size / 2**20, 1)))
        del globals()[name]
del value
gc.collect()
print("RELEASED RELOADABLE LARGE GLOBAL ARRAYS", released)

status = Path("/proc/self/status")
if status.exists():
    print("NOTEBOOK MEMORY", [
        line for line in status.read_text().splitlines()
        if line.startswith(("VmRSS:", "VmHWM:", "VmSwap:"))
    ])
meminfo = Path("/proc/meminfo")
if meminfo.exists():
    print("HOST MEMORY", [
        line for line in meminfo.read_text().splitlines()
        if line.startswith(("MemTotal:", "MemAvailable:", "SwapFree:"))
    ])
print("CURRENT EDIT COUNT", len(edited()))

with (work / "notes.md").open("a") as f:
    f.write(
        "\nControl confirmation batch 1 attempts (both, then edited-only) "
        "failed without results; neither consumed a pass. Installed control "
        "file names and sizes checked against frozen snapshot. Large "
        "reloadable notebook arrays released before retry. No statistical "
        "conclusion or weight change from these execution failures. "
        "Nine forward passes remain.\n"
    )
```