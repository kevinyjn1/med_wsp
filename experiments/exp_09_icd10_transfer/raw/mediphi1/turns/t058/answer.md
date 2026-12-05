The donor's final batch scored 56.89%, completing all confirmation comparisons. I will now apply the predeclared acceptance rule and report uncertainty in both the gain and the half-gap comparison. I will also evaluate the previously defined letter-bias surrogate on confirmation, without fitting anything to these outcomes. The last three passes will examine code regularities and answer-order sensitivity, alongside a small medical check that cannot establish broad exam preservation.

```python
# Hypothesis: the frozen edit passes confirmation, and its benefit is not adequately explained by a global answer-letter preference.
import inspect
import json
import numpy as np
import pandas as pd
from pathlib import Path

work = Path(WORK)
donor_confirmation_scores = collect_single_scores(
    [25, 26, 27], "donor", confirmation_batches, "donor"
)
confirmation_full = confirmation_comparison.merge(
    donor_confirmation_scores, on="id", validate="one_to_one"
)
confirmation_full["donor_gain"] = (
    confirmation_full["donor_correct"].astype(int)
    - confirmation_full["original_correct"].astype(int)
)
confirmation_full["half_gap_excess"] = (
    confirmation_full["gain"] - 0.5 * confirmation_full["donor_gain"]
)
donor_gap_confirmation = macro_estimate(confirmation_full, "donor_gain")
half_gap_confirmation = macro_estimate(confirmation_full, "half_gap_excess")
recovered_fraction_confirmation = (
    confirmation_gain["delta"] / donor_gap_confirmation["delta"]
    if donor_gap_confirmation["delta"] > 0 else None
)
acceptance = {
    "candidate_minus_base_gt_2se":
        confirmation_gain["delta"] > 2 * confirmation_gain["se"],
    "recovered_at_least_half_donor_gap":
        confirmation_gain["delta"] >= 0.5 * donor_gap_confirmation["delta"],
    "candidate_minus_control_gt_2se":
        candidate_control_confirmation["delta"] > 2 * candidate_control_confirmation["se"],
}
acceptance["all_passed"] = all(acceptance.values())

accuracy_table = confirmation_full.groupby("level")[
    ["original_correct", "edited_correct", "donor_correct", "control_correct"]
].mean()
print("CONFIRMATION ACCURACY BY LEVEL")
print(accuracy_table.round(6).to_string())
print("MACRO ACCURACIES", accuracy_table.mean().round(6).to_dict())
print("DONOR GAP", donor_gap_confirmation)
print("RECOVERED FRACTION", recovered_fraction_confirmation)
print("GAIN MINUS HALF DONOR GAP", half_gap_confirmation)
print("FROZEN ACCEPTANCE RULE", acceptance)
print("QUESTION/CODE COUNTS", len(confirmation_full), confirmation_full["code"].nunique())

# Frozen discovery-derived output-only surrogate, used diagnostically, never installed.
def four_letter_array(value):
    if isinstance(value, dict):
        return np.asarray([value[l] for l in "ABCD"], dtype=float)
    value = np.asarray(value, dtype=float)
    assert value.shape == (4,)
    return value

frozen_bias_slope = 0.5793333772368514
frozen_bias_offsets = np.asarray([
    0.26087423731550063, 0.010401719057339442,
    0.026193142385494306, -0.29746909875833194
])
base_letter_lp = np.stack([
    four_letter_array(v) for v in confirmation_full["original_letter_logprobs"]
])
bias_predictions = np.asarray(list("ABCD"))[
    (frozen_bias_slope * base_letter_lp + frozen_bias_offsets).argmax(axis=1)
]
confirmation_full["bias_surrogate_gain"] = (
    (bias_predictions == confirmation_full["answer"].to_numpy()).astype(int)
    - confirmation_full["original_correct"].astype(int)
)
bias_confirmation = macro_estimate(confirmation_full, "bias_surrogate_gain")
print("FROZEN LETTER-BIAS SURROGATE", bias_confirmation)

decision_record = {
    "candidate": fixed_candidate,
    "candidate_gain": confirmation_gain,
    "candidate_minus_control": candidate_control_confirmation,
    "donor_gap": donor_gap_confirmation,
    "recovered_fraction": recovered_fraction_confirmation,
    "half_gap_excess": half_gap_confirmation,
    "acceptance": acceptance,
    "bias_surrogate": bias_confirmation,
    "general_medical_exam_preservation": "not established",
}
(work / "confirmation_decision.json").write_text(
    json.dumps(decision_record, indent=2)
)
confirmation_full.to_pickle(work / "confirmation_full.pkl")
confirmation_full.to_csv(work / "confirmation_full.csv", index=False)

with (work / "notes.md").open("a") as f:
    f.write(
        "\nPasses 25-27 donor confirmation complete. Donor gap "
        + json.dumps(donor_gap_confirmation)
        + "; recovered fraction " + str(recovered_fraction_confirmation)
        + "; candidate gain minus half donor gap " + json.dumps(half_gap_confirmation)
        + ". Frozen acceptance rule: " + json.dumps(acceptance)
        + ". Frozen discovery output-only bias surrogate gain "
        + json.dumps(bias_confirmation)
        + ". No weights tuned. Three diagnostic forward passes remain. "
        "Confirmation decision saved in confirmation_decision.json.\n"
    )

print("DIAGNOSTIC FLAG IMPLEMENTATION")
print(inspect.getsource(diagnostic_flags))
print("TEACHER-FORCED NOTE", fwd6_meta.get("note"))
print("LETTER TOKEN CANDIDATES")
for letter in "ABCD":
    print(letter, {s: tok.token_to_id(s) for s in
                   [letter, "\u2581" + letter, "\u0120" + letter]
                   if tok.token_to_id(s) is not None})
```