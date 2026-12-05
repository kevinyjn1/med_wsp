I will first distinguish better code interpretation from answer-letter preference and changes on narrowly missed questions. Before inspecting outcomes, I will split the practice questions by code, keeping all versions of a code together and reserving an untouched confirmation set. Failed cases will guide localization, but outcome-independent panels will judge weight edits, interpolation strengths, and random controls. My final acceptance rule is a positive paired accuracy gain greater than two standard errors, recovery of at least half the donor's advantage on the confirmation set, and a gain clearly above the matched random control. I will also track regressions, although the supplied ICD questions alone cannot establish that general medical-exam performance is preserved.

```python
# Hypothesis: the donor's advantage involves identifiable code features rather than only answer-letter preference.
import os, json, pathlib, collections, math, random
import numpy as np
import pandas as pd
import torch

W = pathlib.Path(WORK)
P = pathlib.Path(PRACTICE_DIR)
rng = np.random.default_rng(20261204)

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

questions = read_jsonl(P / "questions.jsonl")
qdf = pd.DataFrame(questions)
assert qdf["id"].is_unique
qdf["chapter"] = qdf["code"].astype(str).str[0]
qdf["compact_code"] = qdf["code"].astype(str).str.replace(".", "", regex=False)
qdf["code_length"] = qdf["compact_code"].str.len()
qdf["injury"] = qdf["chapter"].isin(["S", "T"])
qdf["seventh"] = np.where(qdf["code_length"].eq(7), qdf["compact_code"].str[-1], "-")

# Split by code without consulting either model's outcomes.
groups = qdf.groupby("code", sort=True)["id"].apply(list).to_dict()
code_order = list(groups)
rng.shuffle(code_order)
remaining = set(code_order)
splits = {}
for split_name in ["confirmation", "replication", "development"]:
    ids, selected_codes = [], []
    for code in code_order:
        if code in remaining and len(ids) + len(groups[code]) <= 1024:
            ids.extend(groups[code])
            selected_codes.append(code)
    remaining.difference_update(selected_codes)
    splits[split_name] = ids
splits["discovery"] = [
    i for c in code_order if c in remaining for i in groups[c]
]
id_to_split = {i: s for s, ids in splits.items() for i in ids}
qdf["split"] = qdf["id"].map(id_to_split)
assert qdf["split"].notna().all()
assert qdf.groupby("code")["split"].nunique().max() == 1
with open(W / "splits.json", "w") as f:
    json.dump(splits, f, indent=2)

# Filter before analysis; do not expose replication or confirmation outcomes.
visible_ids = set(splits["discovery"]) | set(splits["development"])
def visible_results(path, prefix):
    rows = read_jsonl(path)
    if rows and "id" not in rows[0]:
        assert len(rows) == len(questions)
        rows = [dict(r, id=q["id"]) for q, r in zip(questions, rows)]
    rows = [r for r in rows if r["id"] in visible_ids]
    return pd.DataFrame(rows).rename(
        columns=lambda c: c if c == "id" else prefix + c
    )

diag = qdf[qdf["id"].isin(visible_ids)].merge(
    visible_results(P / "original_results.jsonl", "b_"), on="id"
).merge(
    visible_results(P / "donor_results.jsonl", "d_"), on="id"
)
diag["gain"] = diag["d_correct"].astype(int) - diag["b_correct"].astype(int)
diag["margin_change"] = diag["d_margin"] - diag["b_margin"]
diag["failed"] = diag["gain"].eq(1)
diag["reverse"] = diag["gain"].eq(-1)
diag["abs_base_margin"] = diag["b_margin"].abs()
diag["confidence_bin"] = pd.cut(
    diag["abs_base_margin"], [-np.inf, .25, .5, 1, 2, np.inf]
)

def summary_by(col):
    return diag.groupby(col, observed=True).agg(
        n=("id", "size"),
        base=("b_correct", "mean"),
        donor=("d_correct", "mean"),
        failed=("failed", "sum"),
        reverse=("reverse", "sum"),
        delta=("gain", "mean"),
        margin_delta=("margin_change", "mean")
    ).round(4)

print("Split sizes:", {s: len(v) for s, v in splits.items()})
print("Prompt protocol:\n", (P / "eval_prompt_format.txt").read_text()[:5000])
for col in ["level", "chapter", "answer", "injury", "seventh", "confidence_bin"]:
    print("\nGROUP:", col)
    print(summary_by(col).to_string())
print("\nPrediction proportions:")
print(pd.DataFrame({
    "base": diag["b_pred"].value_counts(normalize=True),
    "donor": diag["d_pred"].value_counts(normalize=True),
    "truth": diag["answer"].value_counts(normalize=True)
}).round(4).to_string())
print("\nAvailable tensor count:", len(NAMES))
print("Current edits:", edited())

notes = """# ICD weight-transfer experiment
## Design
Split seed: 20261204. Splits are code-disjoint, assigned before viewing outcomes.
splits.json records all IDs. Confirmation and replication outcomes are uninspected.
Discovery plus development used for initial behavioral diagnosis.
No training, simulated network computation, or out-of-scope edits.
## Acceptance rule, declared before confirmation
Require final paired accuracy gain > 2 paired standard errors, recovery of at least
half the donor-minus-base confirmation accuracy gap, and a clearly positive
paired contrast against a same-size random donor-weight control.
Report mean of difficulty-level accuracies and uncertainty, margin effects,
regressions, changed parameter fraction, and selection limitations.
General-medical-exam preservation cannot be verified with the supplied ICD data.
## Forward budget
30 available. Initial allocation: 4 localization/representation passes,
16 development weight/dose/control passes, 4 replication passes,
6 confirmation/comparison or additional diagnostic passes.
Adapt allocation before opening confirmation.
## Current edit
None.
"""
(W / "notes.md").write_text(notes)
print("\nNotes saved:", str(W / "notes.md"))
```