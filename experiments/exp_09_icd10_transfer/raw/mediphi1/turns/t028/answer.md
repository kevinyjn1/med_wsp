Gate/up changes alone recover 3.61 points of the full candidate's 4.17-point screening gain, suggesting that altered feature computation is the larger contributor. They narrowly miss the predeclared 90% retention threshold, so I will retain both projections rather than revise that rule after seeing the result. The candidate is now fixed: twice the donor-minus-base change in MLPs 7-10, with no attention, normalization, embedding, or output-layer edits. I will evaluate it on all 1,024 previously unopened replication questions in three batches and judge the pooled result, not individual batches.

```python
# Hypothesis: the fixed four-MLP edit generalizes beyond the screening questions and selected failures.
score_cache[12] = single_score_frame(12)
print("Gate/up-only paired:", paired_stats(score_cache[12]))
print("Gate/up-only margin:", paired_stats(score_cache[12], "dm"))
retention = paired_stats(score_cache[12])["macro_delta"]/paired_stats(score_cache[9])["macro_delta"]
print("Gate/up retention of full screening gain:",round(retention,4))

final_names = list(mlp_names)
final_alpha = 2.0
final_counts = install_full(final_names, final_alpha)
final_changed = sum(v["changed_bf16"] for v in final_counts.values())
assert final_changed == best_manifest["changed_parameters"]
final_spec = {"names":final_names,"alpha":final_alpha,"changed_parameters":final_changed,
              "total_parameters":total_params,"selection_frozen_before_replication":True}
(W/"fixed_candidate.json").write_text(json.dumps(final_spec,indent=2))

rep_ids = list(splits["replication"])
np.random.default_rng(7319).shuffle(rep_ids)
rep_batches = [a.tolist() for a in np.array_split(np.array(rep_ids),3)]
assert [len(a) for a in rep_batches] == [342,341,341]
(W/"replication_batches.json").write_text(json.dumps(rep_batches))
print("Replication batch sizes:",[len(a) for a in rep_batches])

with open(W/"notes.md","a") as f:
    f.write("\nPass 12 gate_up-only alpha2: "+repr(paired_stats(score_cache[12]))
            +"; margin "+repr(paired_stats(score_cache[12],"dm"))+".\n")
    f.write("Gate_up-only retention .8667 < predeclared .90, so full four-MLP candidate retained. "
            "Candidate frozen in fixed_candidate.json before replication. "
            "Replication batches 342/341/341 in replication_batches.json, outcome-independent. "
            "Judge pooled 1024-question macro accuracy, not batch results. "
            "Original+edited paired passes will provide fresh baselines.\n")
    f.write("18 passes remain. Planned: 3 candidate replication, 3 matched-control replication, "
            "3 candidate confirmation, 3 matched-control confirmation, 6 mechanistic/safety diagnostics. "
            "No confirmation outcomes inspected.\n")
print("REPLICATION BATCH 1 IDS:")
print(json.dumps(rep_batches[0],separators=(",",":")))
```
