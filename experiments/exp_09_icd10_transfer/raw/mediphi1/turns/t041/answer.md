The first confirmation batch shows a 3.51 percentage-point gain, but acceptance depends on the pooled confirmation result and the matched control, not this batch alone. I will keep the candidate frozen and continue the predeclared tests without tuning. First, I will recover the earlier localization evidence and saved bookkeeping so the restart does not change the experiment. I will not inspect any additional confirmation outcomes in this step.

```python
# Hypothesis: the frozen four-MLP edit generalizes beyond development; the restart must not alter its selection or acceptance rules.
import json
from pathlib import Path

work = Path(WORK)
notes_text = (work / "notes.md").read_text()
print("EARLIER FINDINGS")
print(notes_text[:5800])

for filename in [
    "fixed_candidate.json",
    "best_manifest.json",
    "confirmation_rule.json",
]:
    print("\n" + filename)
    obj = json.loads((work / filename).read_text())
    print(json.dumps(obj, ensure_ascii=True)[:1800])

print("\nBATCH STRUCTURE ONLY")
for filename in ["confirmation_batches.json", "replication_batches.json"]:
    obj = json.loads((work / filename).read_text())
    if isinstance(obj, dict):
        print(filename, {k: len(v) if isinstance(v, (list, dict)) else v
                         for k, v in obj.items()})
    else:
        print(filename, [len(v) for v in obj])

print("\nAVAILABLE ANALYSIS HELPERS")
print(sorted(k for k, v in list(globals().items())
             if callable(v) and getattr(v, "__module__", None) == "__main__"
             and not k.startswith("_")))
print("\nDATAFRAME SCHEMAS ONLY")
for k, v in list(globals().items()):
    if type(v).__name__ == "DataFrame":
        print(k, v.shape, list(v.columns))
print("\nCURRENT EDITS")
print(edited())
```