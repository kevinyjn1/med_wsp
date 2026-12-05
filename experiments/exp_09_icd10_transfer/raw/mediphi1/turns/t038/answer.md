The random control's third batch gains 1.17 points, still below the targeted edit's 4.69-point gain on those questions. I will now compute the full paired contrast and preserve the control for reuse. If that contrast remains clear, I will restore the already frozen candidate and open the confirmation set without making any further weight-selection changes. The final rule will require a gain above two paired standard errors, at least half the donor advantage, and a candidate-versus-control gain above two paired standard errors.

```python
# Hypothesis: the targeted edit's independent benefit exceeds an exactly size- and strength-matched random control.
for k in [16,17,18]:
    score_cache[k]=single_score_frame(k)
rep_control=pd.concat([score_cache[k] for k in [16,17,18]],ignore_index=True)
assert len(rep_control)==1024 and rep_control["id"].is_unique
def model_contrast(candidate, control):
    merged=candidate.merge(
        control[["id","edit_correct","edit_margin"]].rename(
            columns={"edit_correct":"control_correct","edit_margin":"control_margin"}),
        on="id",validate="one_to_one")
    result=merged.copy()
    result["base_correct"]=result["control_correct"]
    result["gain"]=result["edit_correct"]-result["control_correct"]
    result["dm"]=result["edit_margin"]-result["control_margin"]
    return result
rep_vs_control=model_contrast(rep_candidate,rep_control)
print("Random control versus original:",paired_stats(rep_control))
print("Candidate versus random control:",paired_stats(rep_vs_control))
print("Candidate versus control margins:",paired_stats(rep_vs_control,"dm"))
rep_control.to_csv(W/"replication_control_analysis.csv",index=False)

# Preserve the actual tested control without duplicating its large tensor files.
control_path=W/"control_alpha2"
assert not control_path.exists()
os.rename(W/"edited",control_path)
(W/"edited").mkdir()
final_counts=install_full(final_names,final_alpha)
assert sum(v["changed_bf16"] for v in final_counts.values())==final_changed

confirm_ids=list(splits["confirmation"])
np.random.default_rng(61731).shuffle(confirm_ids)
confirm_batches=[a.tolist() for a in np.array_split(np.array(confirm_ids),3)]
(W/"confirmation_batches.json").write_text(json.dumps(confirm_batches))
confirmation_rule={
    "candidate_minus_original_gt_2se":True,
    "recovered_donor_gap_at_least":0.5,
    "candidate_minus_control_gt_2se":True,
    "primary_metric":"mean of easy, medium, hard accuracies",
    "no_further_candidate_tuning":True,
    "candidate":"fixed_candidate.json",
    "control":"control_spec.json"
}
(W/"confirmation_rule.json").write_text(json.dumps(confirmation_rule,indent=2))
with open(W/"notes.md","a") as f:
    f.write("\nPasses 16-18 pooled random control: "+repr(paired_stats(rep_control))+".\n")
    f.write("Paired candidate-minus-control: "+repr(paired_stats(rep_vs_control))
            +"; margin "+repr(paired_stats(rep_vs_control,"dm"))+".\n")
    f.write("Control preserved at control_alpha2; fixed candidate restored. "
            "Final acceptance clarified before any confirmation outcomes: candidate-base >2SE, "
            "candidate gain >=.5 donor gap, candidate-control >2SE. "
            "No further weight selection/tuning. Confirmation batches 342/341/341. "
            "12 passes remain: 6 candidate/control confirmation, 3 fresh donor confirmation, "
            "3 controlled ICD and informal medical-probe passes if execution permits.\n")
print("CONFIRMATION BATCH 1 IDS:")
print(json.dumps(confirm_batches[0],separators=(",",":")))
```
