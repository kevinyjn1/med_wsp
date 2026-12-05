The edited model has completed the same diagnostic panel using only the eight frozen MLP tensors. I will now verify input identity, compare accuracy and margins at the underlying-item level, and check for medical-probe regressions. I will also audit the installed checkpoint against the exact donor-delta formula and recount changed weights. The final forward pass will run the donor on the same panel, providing a reference for interpreting any diagnostic changes.

```python
# Hypothesis: the installed edit is exactly the frozen donor-delta transfer and improves code-sensitive responses without obvious medical-probe regressions.
import gc
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

work = Path(WORK)
probe_edited = parse_probe_pass(29, "edited")
assert np.array_equal(
    np.load(work / "fwd_28" / "input_ids.npy"),
    np.load(work / "fwd_29" / "input_ids.npy")
)

def compare_probe_frames(new, baseline):
    keys = ["index", "item_id", "group", "rotation", "answer"]
    merged = baseline.merge(new, on=keys, suffixes=("_base", "_new"),
                            validate="one_to_one")
    merged["accuracy_gain_lower"] = (
        merged["correct_lower_new"] - merged["correct_upper_base"]
    )
    merged["accuracy_gain_upper"] = (
        merged["correct_upper_new"] - merged["correct_lower_base"]
    )
    merged["margin_gain_lower"] = merged["margin_lower_new"] - merged["margin_upper_base"]
    merged["margin_gain_upper"] = merged["margin_upper_new"] - merged["margin_lower_base"]
    rows = []
    for group_name, group in merged.groupby("group"):
        per_item = group.groupby("item_id")[
            ["accuracy_gain_lower", "accuracy_gain_upper",
             "margin_gain_lower", "margin_gain_upper"]
        ].mean()
        accuracy_midpoints = (
            per_item["accuracy_gain_lower"] + per_item["accuracy_gain_upper"]
        ) / 2
        rows.append({
            "group": group_name, "items": len(per_item),
            "base_accuracy": float(group["correct_lower_base"].mean()),
            "new_accuracy": float(group["correct_lower_new"].mean()),
            "gain_lower": float(per_item["accuracy_gain_lower"].mean()),
            "gain_upper": float(per_item["accuracy_gain_upper"].mean()),
            "item_level_gain_se": float(
                accuracy_midpoints.std(ddof=1) / np.sqrt(len(per_item))),
            "margin_gain_lower": float(per_item["margin_gain_lower"].mean()),
            "margin_gain_upper": float(per_item["margin_gain_upper"].mean()),
            "base_all_rotations_correct": int(
                (group.groupby("item_id")["correct_lower_base"].min() == 1).sum()),
            "new_all_rotations_correct": int(
                (group.groupby("item_id")["correct_lower_new"].min() == 1).sum()),
        })
    return merged, pd.DataFrame(rows)

probe_edit_comparison, probe_edit_summary = compare_probe_frames(
    probe_edited, probe_original
)
print("EDITED VERSUS BASE PROBES")
print(probe_edit_summary.round(5).to_string(index=False))
probe_edit_comparison.to_csv(work / "probe_edit_comparison.csv", index=False)
probe_edit_summary.to_csv(work / "probe_edit_summary.csv", index=False)

medical_probe_regressions = probe_edit_comparison[
    (probe_edit_comparison["group"] == "medical")
    & (probe_edit_comparison["correct_lower_base"] == 1)
    & (probe_edit_comparison["correct_upper_new"] == 0)
]
print("MEDICAL PROBE REGRESSIONS", {
    "rotations": len(medical_probe_regressions),
    "underlying_items": medical_probe_regressions["item_id"].nunique(),
})

audit_rows = []
assert set(edited()) == set(fixed_candidate["names"])
for name in fixed_candidate["names"]:
    original_weight = load_original(name)
    donor_weight = load_donor(name)
    current_weight = load(name)
    assert current_weight.shape == original_weight.shape == donor_weight.shape
    assert torch.isfinite(current_weight).all()
    expected_weight = original_weight + 2.0 * (donor_weight - original_weight)
    current_bf16 = current_weight.to(torch.bfloat16)
    original_bf16 = original_weight.to(torch.bfloat16)
    assert torch.equal(current_bf16, expected_weight.to(torch.bfloat16)), name
    audit_rows.append({
        "name": name, "parameters_in_tensor": current_weight.numel(),
        "changed_float32": int((current_weight != original_weight).sum()),
        "changed_bfloat16": int((current_bf16 != original_bf16).sum()),
    })
    del original_weight, donor_weight, current_weight, expected_weight
    del current_bf16, original_bf16
    gc.collect()

weight_audit = pd.DataFrame(audit_rows)
effective_changed = int(weight_audit["changed_bfloat16"].sum())
selected_parameters = int(weight_audit["parameters_in_tensor"].sum())
total_parameters = fixed_candidate["total_parameters"]
assert effective_changed == fixed_candidate["changed_parameters"]
audit_summary = {
    "formula": "base + 2 * (donor - base)",
    "layers_zero_indexed": [7, 8, 9, 10],
    "tensors": len(weight_audit),
    "changed_bfloat16": effective_changed,
    "changed_float32": int(weight_audit["changed_float32"].sum()),
    "changed_percent": 100 * effective_changed / total_parameters,
    "selected_tensor_parameters": selected_parameters,
    "selected_tensor_percent": 100 * selected_parameters / total_parameters,
    "total_parameters": total_parameters,
    "forbidden_tensors_edited": False,
}
print("CHECKPOINT AUDIT", audit_summary)
weight_audit.to_csv(work / "final_weight_audit.csv", index=False)
(work / "final_weight_audit.json").write_text(json.dumps(audit_summary, indent=2))

with (work / "notes.md").open("a") as f:
    f.write(
        "\nPass 29 edited probes complete, inputs exactly identical to pass 28. "
        "Probe group comparison: "
        + probe_edit_summary.to_json(orient="records")
        + ". Medical probe regressed rotations/items: %d/%d. "
        % (len(medical_probe_regressions),
           medical_probe_regressions["item_id"].nunique())
        + "Checkpoint audited against base + 2*(donor-base), all eight tensors "
        "match at evaluation bfloat16 precision. Audit: "
        + json.dumps(audit_summary)
        + ". One pass remains: donor on frozen probe panel. No weight tuning.\n"
    )
```