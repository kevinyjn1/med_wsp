The base completed all 96 diagnostic prompts successfully. Before comparing models, I will verify that the actual tokenized inputs match the frozen panel and establish bounds for letter probabilities missing from the top-50 output. This avoids silently treating an unreturned letter probability as zero. I will then summarize the base by underlying item, treating its four rotations as repeated measurements rather than four independent questions.

```python
# Hypothesis: any diagnostic difference must survive exact input matching and conservative treatment of truncated probabilities.
import json
import numpy as np
import pandas as pd
from pathlib import Path

work = Path(WORK)

def parse_probe_pass(k, expected_model):
    directory = work / f"fwd_{k}"
    metadata = json.loads((directory / "meta.json").read_text())
    assert metadata["model"] == expected_model
    inputs = np.load(directory / "input_ids.npy")
    top_ids = np.load(directory / "topk_ids.npy")
    top_lp = np.load(directory / "topk_logprobs.npy")
    assert inputs.shape[0] == top_ids.shape[0] == top_lp.shape[0] == len(probe_panel)
    matched_modes = []
    for i, text in enumerate(probe_texts):
        actual = inputs[i][inputs[i] >= 0].astype(int).tolist()
        matches = [
            special for special in [False, True]
            if tok.encode(text, add_special_tokens=special).ids == actual
        ]
        assert matches, f"Frozen probe input mismatch at index {i}"
        matched_modes.append(str(matches))

    # One float16 ULP outward is conservative for rounding of stored logprobs.
    stored_lp = top_lp.astype(np.float16)
    lp_lower = np.nextafter(stored_lp, np.float16(-np.inf)).astype(np.float64)
    lp_upper = np.nextafter(stored_lp, np.float16(np.inf)).astype(np.float64)
    rows = []
    for i, spec in enumerate(probe_panel):
        probability_lower = np.zeros(4)
        probability_upper = np.zeros(4)
        missing_counts = np.zeros(4, dtype=int)
        omitted_token_upper = float(np.exp(lp_upper[i].min()))
        for j, letter in enumerate("ABCD"):
            mask = np.isin(top_ids[i], probe_letter_ids[letter])
            seen = set(top_ids[i][mask].astype(int).tolist())
            missing_counts[j] = len(set(probe_letter_ids[letter]) - seen)
            probability_lower[j] = np.exp(lp_lower[i][mask]).sum()
            probability_upper[j] = (
                np.exp(lp_upper[i][mask]).sum()
                + missing_counts[j] * omitted_token_upper
            )
        winner = int(probability_lower.argmax())
        other_winners = [j for j in range(4) if j != winner]
        certified = bool(
            probability_lower[winner] > probability_upper[other_winners].max()
        )
        correct = "ABCD".index(spec["answer"])
        others = [j for j in range(4) if j != correct]
        correct_lower = bool(
            probability_lower[correct] > probability_upper[others].max()
        )
        correct_upper = bool(
            probability_upper[correct] >= probability_lower[others].max()
        )
        with np.errstate(divide="ignore"):
            margin_lower = float(
                np.log(probability_lower[correct])
                - np.log(probability_upper[others].max())
            )
            margin_upper = float(
                np.log(probability_upper[correct])
                - np.log(probability_lower[others].max())
            )
        rows.append({
            "index": i, "item_id": spec["item_id"], "group": spec["group"],
            "rotation": spec["rotation"], "answer": spec["answer"],
            "pred": "ABCD"[winner] if certified else "?",
            "certified": certified,
            "correct_lower": int(correct_lower), "correct_upper": int(correct_upper),
            "margin_lower": margin_lower, "margin_upper": margin_upper,
            "missing_letter_tokens": int(missing_counts.sum()),
            "max_probability_interval_width":
                float((probability_upper - probability_lower).max()),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(work / f"probe_{expected_model}_analysis.csv", index=False)
    print("INPUT VALIDATION", expected_model,
          pd.Series(matched_modes).value_counts().to_dict())
    print("PROBABILITY VALIDATION", {
        "certified_predictions": int(frame["certified"].sum()),
        "total": len(frame),
        "max_probability_interval_width":
            float(frame["max_probability_interval_width"].max()),
    })
    return frame

probe_original = parse_probe_pass(28, "original")
print("BASE DIAGNOSTICS")
print(probe_original.groupby("group").agg(
    items=("item_id", "nunique"),
    accuracy_lower=("correct_lower", "mean"),
    accuracy_upper=("correct_upper", "mean"),
    mean_margin_lower=("margin_lower", "mean"),
    mean_margin_upper=("margin_upper", "mean"),
).round(5).to_string())

assert set(edited()) == set(fixed_candidate["names"])
with (work / "notes.md").open("a") as f:
    f.write(
        "\nPass 28 original-model probes complete. All 96 tokenized inputs "
        "verified against frozen probe_manifest.json. Letter probability "
        "bounds include missing top-50 tokens and float16 rounding. "
        "Results saved in probe_original_analysis.csv. Candidate remains "
        "unchanged. Two forward passes remain: identical edited and donor "
        "probe panels.\n"
    )
```