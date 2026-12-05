The frozen candidate passes all three acceptance conditions: confirmation accuracy rises from 49.86% to 52.95%, recovering 66.9% of the donor's measured advantage. However, the confidence interval for gain minus half the donor gap includes zero, so the recovery fraction is not precisely established. The frozen letter-bias surrogate actually loses 0.47 points on confirmation, which argues against that simple explanation. I will now freeze a diagnostic panel with four answer-order rotations per item, covering encounter suffixes, laterality, individual code meanings, and ten medical questions. These probes will test specific explanations, not tune the edit or substitute for a representative medical exam benchmark.

```python
# Hypothesis: the edit improves content-dependent code processing rather than merely favoring answer letters.
import hashlib
import inspect
import json
import numpy as np
import pandas as pd
from pathlib import Path

work = Path(WORK)
print("TEACHER-FORCED NOTE", fwd6_meta.get("note"))
probe_letter_ids = {
    letter: sorted({
        tok.token_to_id(s) for s in [letter, "\u2581" + letter, "\u0120" + letter]
        if tok.token_to_id(s) is not None
    })
    for letter in "ABCD"
}
print("LETTER TOKEN IDS", probe_letter_ids)
print("FLAG HELPER SIGNATURE", inspect.signature(diagnostic_flags))

# Descriptive subgroup accounting, not a causal partition of the gain.
try:
    all_diagnostic_flags = pd.DataFrame(
        [diagnostic_flags(row) for _, row in qdf.iterrows()],
        index=qdf["id"].tolist()
    )
    if list(all_diagnostic_flags.columns) == [0, 1]:
        all_diagnostic_flags.columns = ["encounter_contrast", "laterality_contrast"]
    required_flags = ["encounter_contrast", "laterality_contrast"]
    assert set(required_flags).issubset(all_diagnostic_flags.columns)
    all_diagnostic_flags.index.name = "id"
    confirmation_mechanism = confirmation_full.merge(
        all_diagnostic_flags[required_flags].reset_index(),
        on="id", validate="one_to_one"
    )
    level_counts = confirmation_mechanism["level"].value_counts()
    confirmation_mechanism["macro_weight"] = (
        confirmation_mechanism["level"].map(lambda x: 1 / (3 * level_counts[x]))
    )
    subgroup_rows = []
    for feature in ["injury", "seventh", "encounter_contrast", "laterality_contrast"]:
        for value, group in confirmation_mechanism.groupby(feature, dropna=False):
            subgroup_rows.append({
                "feature": feature, "value": str(value), "n": len(group),
                "candidate_net": int(group["gain"].sum()),
                "donor_net": int(group["donor_gain"].sum()),
                "candidate_macro_contribution": float(
                    (group["gain"] * group["macro_weight"]).sum()),
                "donor_macro_contribution": float(
                    (group["donor_gain"] * group["macro_weight"]).sum()),
            })
    subgroup_accounting = pd.DataFrame(subgroup_rows)
    subgroup_accounting.to_csv(work / "confirmation_subgroups.csv", index=False)
    print("DESCRIPTIVE SUBGROUP ACCOUNTING")
    print(subgroup_accounting.round(5).to_string(index=False))
except (TypeError, KeyError, ValueError, AssertionError, AttributeError) as exc:
    print("Subgroup accounting deferred:", type(exc).__name__, str(exc)[:160])

probe_items = []
for stem in ["S93.401", "T36.0X5"]:
    for suffix, correct_index in [("A", 0), ("D", 1), ("S", 2)]:
        probe_items.append({
            "item_id": f"encounter_{stem}_{suffix}",
            "group": "encounter",
            "question": f"ICD10CM {stem}{suffix}: which encounter?",
            "options": ["Initial encounter", "Subsequent encounter",
                        "Sequela", "Not specified"],
            "correct_index": correct_index,
        })
for code, correct_index in [
    ("M25.561", 0), ("M25.562", 1), ("H60.501", 0), ("H60.502", 1)
]:
    probe_items.append({
        "item_id": f"laterality_{code}", "group": "laterality",
        "question": f"ICD10CM {code}: which side?",
        "options": ["Right", "Left", "Bilateral", "Unspecified"],
        "correct_index": correct_index,
    })

# Select identity probes by metadata and text length only, never by model outcomes.
identity_pool = qdf[
    (qdf["split"] == "discovery")
    & qdf["chapter"].isin(list("ABCDEFGHIJKLMN"))
    & (qdf["level"] == "easy")
].copy()
identity_pool["short_options"] = identity_pool["options"].map(
    lambda value: all(len(str(s)) <= 45 for s in options_dict(value).values())
)
identity_pool = identity_pool[identity_pool["short_options"]].drop_duplicates("code")
assert len(identity_pool) >= 4
identity_probe_rows = identity_pool.sample(n=4, random_state=271828)
for _, row in identity_probe_rows.iterrows():
    od = options_dict(row["options"])
    probe_items.append({
        "item_id": "identity_" + row["id"], "group": "identity",
        "question": f"ICD10CM {row['code']}: choose its description.",
        "options": [od[letter] for letter in "ABCD"],
        "correct_index": "ABCD".index(row["answer"]),
        "practice_id": row["id"],
    })

medical_probe_specs = [
    ("Septic shock persists after adequate IV fluids. First-line vasopressor?",
     ["Norepinephrine", "Dopamine", "Phenylephrine", "Isoproterenol"]),
    ("DKA with potassium 2.8 mEq/L. What should precede insulin?",
     ["Potassium replacement", "Sodium bicarbonate", "Furosemide", "Calcium carbonate"]),
    ("Potassium 7.2 mEq/L with ECG changes. Immediate cardiac stabilization?",
     ["IV calcium gluconate", "Oral sodium polystyrene", "IV furosemide", "Oral potassium"]),
    ("Macrocytic anemia with elevated methylmalonic acid indicates deficiency of:",
     ["Vitamin B12", "Folate", "Iron", "Vitamin C"]),
    ("Recurrent torsades de pointes with prolonged QT. First-line IV medication?",
     ["Magnesium sulfate", "Amiodarone", "Digoxin", "Verapamil"]),
    ("Hemolytic anemia with a direct antiglobulin test positive for IgG is usually:",
     ["Warm autoimmune hemolysis", "Cold agglutinin disease",
      "G6PD deficiency", "Hereditary spherocytosis"]),
    ("Nephrotic syndrome in a child with normal light microscopy suggests:",
     ["Minimal change disease", "IgA nephropathy",
      "Poststreptococcal GN", "Acute tubular necrosis"]),
    ("Primary adrenal insufficiency most typically causes:",
     ["Hyperkalemia and hyponatremia", "Hypokalemia and hypernatremia",
      "Low ACTH and high cortisol", "Hypertension and hypokalemia"]),
    ("Acute ascending aortic dissection: definitive treatment?",
     ["Emergency surgical repair", "Thrombolysis",
      "Anticoagulation alone", "Outpatient observation"]),
    ("Which antibiotic inhibits bacterial DNA gyrase?",
     ["Ciprofloxacin", "Azithromycin", "Vancomycin", "Amoxicillin"]),
]
for i, (question, options) in enumerate(medical_probe_specs):
    probe_items.append({
        "item_id": f"medical_{i:02d}", "group": "medical",
        "question": question, "options": options, "correct_index": 0,
    })

probe_panel = []
for item in probe_items:
    for rotation in range(4):
        order = np.roll(np.arange(4), rotation).tolist()
        text = (
            "<|user|>\nAnswer A,B,C,D.\n" + item["question"] + "\n"
            + "\n".join(
                f"{letter}. {item['options'][option_index]}"
                for letter, option_index in zip("ABCD", order)
            )
            + "<|end|>\n<|assistant|>\n"
        )
        probe_panel.append({
            "item_id": item["item_id"], "group": item["group"],
            "rotation": rotation,
            "answer": "ABCD"[order.index(item["correct_index"])],
            "text": text,
        })
assert len(probe_panel) == 96
assert max(len(x["text"]) for x in probe_panel) <= 300
assert pd.Series([x["answer"] for x in probe_panel]).value_counts().nunique() == 1

probe_texts = [x["text"] for x in probe_panel]
probe_manifest = {
    "items": probe_items, "panel": probe_panel,
    "letter_token_ids": probe_letter_ids,
    "analysis": {
        "models": ["original", "edited", "donor"],
        "primary_diagnostics": ["accuracy", "correct-letter margin", "rotation consistency"],
        "uncertainty_unit": "underlying item, not rotation",
        "missing_topk_letters": "use probability bounds; do not assume missing mass is zero",
        "medical_scope": "ten informal items; cannot establish benchmark noninferiority",
        "weights_will_not_be_tuned": True,
    },
}
probe_json = json.dumps(probe_manifest, ensure_ascii=True, sort_keys=True)
(work / "probe_manifest.json").write_text(probe_json)
probe_hash = hashlib.sha256(probe_json.encode()).hexdigest()
print("FROZEN PROBES", {
    "items": len(probe_items), "texts": len(probe_texts),
    "max_characters": max(map(len, probe_texts)),
    "counts": pd.Series([x["group"] for x in probe_items]).value_counts().to_dict(),
    "sha256": probe_hash,
})
print("IDENTITY PROBE ITEMS")
for item in probe_items:
    if item["group"] == "identity":
        print(json.dumps(item, ensure_ascii=True))

with (work / "notes.md").open("a") as f:
    f.write(
        "\nDiagnostic panel frozen before passes 28-30: 24 underlying items, "
        "96 prompts (four cyclic answer-order rotations each): six encounter, "
        "four laterality, four discovery identity items sampled without "
        "outcomes, ten informal medical items. Raw isolated chat prompts, "
        "not the three-shot evaluation protocol. Manifest hash " + probe_hash
        + ". Analyze rotations as repeated measurements, not independent "
        "questions. No weight tuning. Medical probes cannot establish broad "
        "exam noninferiority. Confirmation recovered fraction 66.9% is a point "
        "estimate; half-gap-excess CI includes zero.\n"
    )
```