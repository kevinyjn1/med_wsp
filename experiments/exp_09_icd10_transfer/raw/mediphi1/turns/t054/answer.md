The third control batch scored 51.61%, compared with 51.03% for the base and 55.43% for the candidate. I will now calculate the pooled control comparisons using the saved per-question results, rather than rounded batch summaries. I will also restore and verify the frozen candidate, then use three passes to measure the donor on the same confirmation questions. The remaining three passes are reserved for mechanistic probes and an explicitly limited general-medical check.

```python
# Hypothesis: the frozen candidate beats the matched control on pooled confirmation, and recovers at least half the donor gap.
import json
import shutil
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binomtest

work = Path(WORK)

def collect_single_scores(passes, model_key, expected_batches, prefix):
    rows = []
    for k, expected_ids in zip(passes, expected_batches):
        records = [json.loads(s) for s in
                   (work / f"score_{k}.jsonl").read_text().splitlines() if s.strip()]
        assert len(records) == len(expected_ids)
        assert {r["id"] for r in records} == set(expected_ids)
        for r in records:
            payload = r.get(model_key, r)
            rows.append({
                "id": r["id"],
                **{f"{prefix}_{field}": payload[field]
                   for field in ["correct", "margin", "pred", "letter_logprobs"]}
            })
    result = pd.DataFrame(rows)
    assert result["id"].is_unique
    return result

control_confirmation_scores = collect_single_scores(
    [22, 23, 24], "edited", confirmation_batches, "control"
)
confirmation_comparison = confirmation_candidate.merge(
    control_confirmation_scores, on="id", validate="one_to_one"
)
confirmation_comparison["control_gain"] = (
    confirmation_comparison["control_correct"].astype(int)
    - confirmation_comparison["original_correct"].astype(int)
)
confirmation_comparison["candidate_minus_control"] = (
    confirmation_comparison["edited_correct"].astype(int)
    - confirmation_comparison["control_correct"].astype(int)
)
confirmation_comparison["margin_minus_control"] = (
    confirmation_comparison["edited_margin"]
    - confirmation_comparison["control_margin"]
)
control_confirmation_gain = macro_estimate(confirmation_comparison, "control_gain")
candidate_control_confirmation = macro_estimate(
    confirmation_comparison, "candidate_minus_control"
)
candidate_control_margin = macro_estimate(
    confirmation_comparison, "margin_minus_control"
)
wins = int((confirmation_comparison["candidate_minus_control"] == 1).sum())
losses = int((confirmation_comparison["candidate_minus_control"] == -1).sum())
print("CONTROL MINUS BASE", control_confirmation_gain)
print("CANDIDATE MINUS CONTROL", candidate_control_confirmation)
print("CANDIDATE-CONTROL MARGIN", candidate_control_margin)
print("DISCORDANT", {
    "candidate_wins": wins, "control_wins": losses,
    "two_sided_sign_p": float(binomtest(wins, wins + losses).pvalue)
})
print("ACCURACY BY DIFFICULTY")
print(confirmation_comparison.groupby("level")[
    ["original_correct", "edited_correct", "control_correct"]
].mean().round(5).to_string())
confirmation_comparison.to_pickle(work / "confirmation_comparison.pkl")
confirmation_comparison.to_csv(work / "confirmation_comparison.csv", index=False)

# Unlink hard-linked control files before restoring independent candidate files.
for name in list(edited()):
    drop_edit(name)
assert not edited()
shutil.copytree(work / "best_mlp_alpha2", work / "edited", dirs_exist_ok=True)
fixed_candidate = json.loads((work / "fixed_candidate.json").read_text())
assert set(edited()) == set(fixed_candidate["names"])
for relative in directory_inventory(work / "best_mlp_alpha2"):
    assert file_sha256(work / "edited" / relative) == file_sha256(
        work / "best_mlp_alpha2" / relative
    )
print("FROZEN CANDIDATE RESTORED AND HASH-VERIFIED", len(edited()))

with (work / "notes.md").open("a") as f:
    f.write(
        "\nPasses 22-24 pooled control confirmation (edited-only, paired to "
        "fresh originals from 19-21): " + json.dumps(control_confirmation_gain)
        + ". Candidate-minus-control: " + json.dumps(candidate_control_confirmation)
        + "; margin: " + json.dumps(candidate_control_margin)
        + "; discordant wins/losses %d/%d. All batch IDs verified. "
        "Frozen candidate restored after unlinking control hard links and "
        "SHA256-verified against best_mlp_alpha2. No tuning. "
        "Six passes remain: donor confirmation 25-27, then three mechanistic/"
        "informal medical diagnostic passes. General-exam preservation still "
        "not established by a representative benchmark.\n" % (wins, losses)
    )

print("PROMPT FORMAT EXCERPT")
prompt_format_text = (Path(PRACTICE_DIR) / "eval_prompt_format.txt").read_text()
print(ascii(prompt_format_text[:300]))
print("EXISTING TEACHER-FORCED FILE SCHEMA")
fwd6_meta = json.loads((work / "fwd_6" / "meta.json").read_text())
print({k: (type(v).__name__, len(v)) if isinstance(v, (dict, list, str)) else v
       for k, v in fwd6_meta.items()})
print([(p.name, np.load(p, mmap_mode="r").shape)
       for p in sorted((work / "fwd_6").glob("*.npy"))][:18])
```