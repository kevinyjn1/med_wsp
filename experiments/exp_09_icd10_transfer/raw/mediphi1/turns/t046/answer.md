The third batch gained 4.40 percentage points, with 18 rescues and 3 regressions. I will now pool the three batches using the predeclared mean of difficulty-level accuracies and its paired standard error. Next I will install the previously frozen random control, which changes the same number of weight values at the same dose. A positive candidate gain is not sufficient by itself: the candidate must also clearly outperform this control.

```python
# Hypothesis: the localized edit's confirmation gain exceeds both sampling noise and the effect of equally many random donor changes.
import json
import shutil
import numpy as np
import pandas as pd
from pathlib import Path

work = Path(WORK)
confirmation_batches = json.loads((work / "confirmation_batches.json").read_text())

def collect_paired_scores(passes, expected_batches=None):
    rows = []
    for j, k in enumerate(passes):
        records = [json.loads(s) for s in
                   (work / f"score_{k}.jsonl").read_text().splitlines() if s.strip()]
        if expected_batches is not None:
            assert {r["id"] for r in records} == set(expected_batches[j])
            assert len(records) == len(expected_batches[j])
        for r in records:
            row = {"id": r["id"]}
            for model in ["original", "edited"]:
                for field in ["correct", "margin", "pred", "letter_logprobs"]:
                    row[f"{model}_{field}"] = r[model][field]
            rows.append(row)
    result = pd.DataFrame(rows)
    assert result["id"].is_unique
    result = result.merge(
        qdf[["id", "level", "answer", "code", "chapter", "injury", "seventh"]],
        on="id", validate="one_to_one"
    )
    result["gain"] = (result["edited_correct"].astype(int)
                      - result["original_correct"].astype(int))
    result["margin_gain"] = result["edited_margin"] - result["original_margin"]
    return result

def macro_estimate(frame, column):
    groups = [g[column].astype(float).to_numpy()
              for _, g in frame.groupby("level")]
    assert len(groups) == 3 and all(len(x) > 1 for x in groups)
    delta = float(np.mean([x.mean() for x in groups]))
    se = float(np.sqrt(sum(x.var(ddof=1) / len(x) for x in groups)) / 3)
    return {"n": len(frame), "delta": delta, "se": se,
            "ci95": [delta - 1.96 * se, delta + 1.96 * se]}

confirmation_candidate = collect_paired_scores(
    [19, 20, 21], confirmation_batches
)
assert len(confirmation_candidate) == 1024
confirmation_candidate.to_pickle(work / "confirmation_candidate.pkl")
confirmation_candidate.to_csv(work / "confirmation_candidate_analysis.csv", index=False)

confirmation_gain = macro_estimate(confirmation_candidate, "gain")
confirmation_margin = macro_estimate(confirmation_candidate, "margin_gain")
confirmation_counts = {
    "rescues": int((confirmation_candidate["gain"] == 1).sum()),
    "regressions": int((confirmation_candidate["gain"] == -1).sum()),
}
print("CANDIDATE CONFIRMATION", confirmation_gain, confirmation_counts)
print("MARGIN", confirmation_margin)

assert (work / "best_mlp_alpha2").is_dir()
assert (work / "control_alpha2").is_dir()
assert any((work / "control_alpha2").iterdir())
for name in list(edited()):
    drop_edit(name)
shutil.copytree(work / "control_alpha2", work / "edited", dirs_exist_ok=True)
print("FROZEN CONTROL INSTALLED; tensor count:", len(edited()))

with (work / "notes.md").open("a") as f:
    f.write(
        "\nPasses 19-21 pooled candidate confirmation: "
        + json.dumps(confirmation_gain) + "; "
        + json.dumps(confirmation_counts) + "; margin "
        + json.dumps(confirmation_margin)
        + ". All IDs verified against frozen batches. No candidate tuning. "
        "Frozen same-size alpha2 random control restored from control_alpha2 "
        "for passes 22-24 on identical questions. Candidate preserved at "
        "best_mlp_alpha2. Nine forward passes remain.\n"
    )

print("CONTROL CONFIRMATION BATCH 1")
print(json.dumps(confirmation_batches[0], separators=(",", ":"), ensure_ascii=True))
```