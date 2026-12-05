Confirmation gains are not confined to injury codes: non-injury questions contribute 1.46 of the total 3.09 percentage points. Questions ending in `S` contribute 1.04 points, encounter-contrast questions 0.89 points, and laterality-contrast questions 0.64 points, but these groups overlap and are not a causal decomposition. The probe builder stopped at an eligibility assertion before running any diagnostic forward pass. I will construct the identity probes from discovery IDs directly, using four short correct descriptions as mutually exclusive choices. This changes only the diagnostic sampling procedure, before seeing probe outcomes, and leaves the accepted weights untouched.

```python
# Hypothesis: encounter/laterality processing explains part, but not all, of the transferred benefit.
import hashlib
import json
import numpy as np
import pandas as pd
from pathlib import Path

work = Path(WORK)
print("SPLIT LABEL COUNTS", qdf["split"].value_counts().to_dict())
print("PREVIOUS IDENTITY POOL SIZE", len(identity_pool))

# Retain the ten already specified regularity probes.
probe_items = [x for x in probe_items if x["group"] in ["encounter", "laterality"]]
assert len(probe_items) == 10

discovery_id_set = set(discovery["id"])
identity_pool = qdf[
    qdf["id"].isin(discovery_id_set)
    & qdf["chapter"].isin(list("ABCDEFGHIJKLMN"))
].copy()
identity_pool["correct_description"] = identity_pool.apply(
    lambda row: options_dict(row["options"])[row["answer"]], axis=1
)
identity_pool = identity_pool[
    identity_pool["correct_description"].str.len() <= 45
].drop_duplicates("code").drop_duplicates("correct_description")
assert len(identity_pool) >= 4
identity_probe_rows = identity_pool.sample(n=4, random_state=271828)
identity_options = identity_probe_rows["correct_description"].tolist()
for index, (_, row) in enumerate(identity_probe_rows.iterrows()):
    probe_items.append({
        "item_id": "identity_" + row["id"], "group": "identity",
        "question": f"ICD10CM {row['code']}: choose its description.",
        "options": identity_options,
        "correct_index": index,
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
assert len(probe_items) == 24 and len(probe_panel) == 96
assert max(len(x["text"]) for x in probe_panel) <= 300
assert pd.Series([x["answer"] for x in probe_panel]).value_counts().nunique() == 1
probe_texts = [x["text"] for x in probe_panel]
probe_manifest = {
    "items": probe_items, "panel": probe_panel,
    "letter_token_ids": probe_letter_ids,
    "analysis": {
        "models": ["original", "edited", "donor"],
        "metrics": ["accuracy", "correct-letter margin", "rotation consistency"],
        "uncertainty_unit": "underlying item, not rotation",
        "missing_topk_letters": "probability bounds, not zero imputation",
        "medical_scope": "ten informal items, no benchmark noninferiority claim",
        "weights_will_not_be_tuned": True,
        "identity_selection": "discovery IDs, short correct descriptions, seed 271828, no outcomes",
    },
}
probe_json = json.dumps(probe_manifest, ensure_ascii=True, sort_keys=True)
probe_hash = hashlib.sha256(probe_json.encode()).hexdigest()
(work / "probe_manifest.json").write_text(probe_json)
for model in ["original", "edited", "donor"]:
    request = {
        "type": "teacher_forced", "model": model, "texts": probe_texts,
        "return": {"positions": "last", "topk": 50}
    }
    (work / f"probe_request_{model}.json").write_text(
        json.dumps(request, ensure_ascii=True)
    )
print("FROZEN PANEL", {
    "items": 24, "texts": 96,
    "max_characters": max(map(len, probe_texts)),
    "sha256": probe_hash
})
print("IDENTITY MAPPINGS", dict(zip(
    identity_probe_rows["code"], identity_probe_rows["correct_description"]
)))
with (work / "notes.md").open("a") as f:
    f.write(
        "\nProbe construction initially stopped at identity eligibility "
        "assertion, before any probe forward pass. Rebuilt using discovery IDs "
        "directly, sampling four distinct correct descriptions <=45 characters "
        "with seed 271828 and using them as shared choices. Final panel: "
        "six encounter, four laterality, four identity, ten medical items, "
        "four rotations each. Frozen manifest SHA256 " + probe_hash
        + ". Requests saved in probe_request_{original,edited,donor}.json. "
        "No further probe selection after outcomes. Three passes remain.\n"
    )

print("PROBE TEXTS 0 THROUGH 31")
print(json.dumps(probe_texts[:32], ensure_ascii=True, separators=(",", ":")))
```