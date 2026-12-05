The first replication batch shows a 4.68-point paired gain with a 1.64-point standard error, which is consistent with the screening result. I will not make a retention decision from this batch alone. The edit stays fixed while I prepare the second batch and record the random control's allocation independently of the remaining outcomes.

```python
# Hypothesis: the fixed edit's gain persists across the complete independent replication panel.
score_cache[13] = score_frame(13)
assert set(score_cache[13]["id"]) == set(rep_batches[0])
for r in read_jsonl(W/"score_13.jsonl"):
    base_by_id[r["id"]] = r["original"]

control_seed = 98417
control_names = sorted(eligible_counts)
pop = np.array([eligible_counts[n] for n in control_names],dtype=np.int64)
expected_quotas = pop.astype(np.float64)*(final_changed/int(pop.sum()))
quotas = np.floor(expected_quotas).astype(np.int64)
remainder = final_changed-int(quotas.sum())
order = np.argsort(-(expected_quotas-quotas),kind="stable")
quotas[order[:remainder]] += 1
control_quotas = dict(zip(control_names,map(int,quotas)))
assert sum(control_quotas.values()) == final_changed
(W/"control_spec.json").write_text(json.dumps({
    "seed":control_seed,"alpha":final_alpha,
    "changed_parameters":final_changed,"quotas":control_quotas
},indent=2))
with open(W/"notes.md","a") as f:
    f.write("\nPass 13 replication batch 1: "+repr(paired_stats(score_cache[13]))
            +"; margin "+repr(paired_stats(score_cache[13],"dm"))+". "
            "No candidate modification; await pooled result.\n")
    f.write("Exact stratified-random control quotas frozen in control_spec.json; seed 98417.\n")
print(json.dumps(rep_batches[1],separators=(",",":")))
```
