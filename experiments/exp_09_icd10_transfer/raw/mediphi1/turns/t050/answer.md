The control is installed correctly, but only 1.94 GiB of disk space remains, and two identical control copies occupy 27 GiB. That is a plausible cause of failure if the worker needs temporary checkpoint space, although the error does not establish it. I will verify the files byte-for-byte and replace the installed duplicates with hard links to the frozen snapshot. This frees space without changing any weights; I will unlink the installed files before restoring the candidate later.

```python
# Hypothesis: reclaiming duplicate checkpoint storage will allow the unchanged control to run.
import hashlib
import json
import os
import shutil
from pathlib import Path

work = Path(WORK)
snapshot = work / "control_alpha2"
installed = work / "edited"

def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()

before_free = shutil.disk_usage(work).free
control_hashes = {}
linked = 0
for relative in sorted(saved_control_inventory):
    source = snapshot / relative
    destination = installed / relative
    source_hash = file_sha256(source)
    assert file_sha256(destination) == source_hash, relative
    control_hashes[relative] = source_hash
    if not os.path.samefile(source, destination):
        temporary = destination.with_name(destination.name + ".dedup_tmp")
        assert not temporary.exists()
        os.link(source, temporary)
        os.replace(temporary, destination)
        linked += 1
    assert os.path.samefile(source, destination)

(work / "control_sha256.json").write_text(
    json.dumps(control_hashes, sort_keys=True, indent=2)
)
after_free = shutil.disk_usage(work).free
print({
    "verified_files": len(control_hashes),
    "deduplicated_files": linked,
    "free_disk_GiB_before": round(before_free / 2**30, 3),
    "free_disk_GiB_after": round(after_free / 2**30, 3),
    "edited_tensor_count": len(edited()),
})
with (work / "notes.md").open("a") as f:
    f.write(
        "\nStorage diagnosis: only %.3f GiB free with two 13.5 GiB control "
        "copies. All 132 installed files SHA256-verified against the frozen "
        "snapshot, then deduplicated using hard links; now %.3f GiB free. "
        "No weight values changed. IMPORTANT: unlink installed control files "
        "with drop_edit before restoring or saving candidate weights; never "
        "overwrite these hard-linked control files in place. "
        "Hash manifest: control_sha256.json. Retry control batch 1 next.\n"
        % (before_free / 2**30, after_free / 2**30)
    )
```