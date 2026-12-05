Batch 2 produced a smaller gain: 1.47 percentage points, with 15 rescues and 10 regressions. Its margin improvement remains positive, but accuracy alone is inconclusive on this batch. I will record that result and retrieve the final confirmation batch exactly from the saved split. The pooled result, followed by the control comparison, remains the acceptance test.

```python
# Hypothesis: the candidate has a positive pooled confirmation effect despite sampling variation between batches.
import inspect
import json
from pathlib import Path

work = Path(WORK)
confirmation_batches = json.loads((work / "confirmation_batches.json").read_text())
records20 = [json.loads(line) for line in
             (work / "score_20.jsonl").read_text().splitlines() if line.strip()]
assert len(records20) == len(confirmation_batches[1]) == 341
assert {r["id"] for r in records20} == set(confirmation_batches[1])

with (work / "notes.md").open("a") as f:
    f.write(
        "\nPass 20 confirmation batch 2: tool-reported micro accuracy gain "
        "+0.0147, SE 0.0147; 15 rescues/10 regressions; margin +1.1738, "
        "SE 0.1535. Request initially rejected for a transcribed ID, corrected "
        "without consuming a pass. Completed IDs verified against frozen batch. "
        "Candidate unchanged; pooled macro confirmation pending. "
        "10 forward passes remain.\n"
    )

print("HELPER SIGNATURES")
for name in ["score_frame", "paired_stats", "model_contrast", "single_score_frame"]:
    print(name, inspect.signature(globals()[name]))
print("SCORE RECORD SCHEMA")
print({k: list(v) if isinstance(v, dict) else type(v).__name__
       for k, v in records20[0].items()})
print("CONFIRMATION BATCH 3")
print(json.dumps(confirmation_batches[2], separators=(",", ":"), ensure_ascii=True))
```