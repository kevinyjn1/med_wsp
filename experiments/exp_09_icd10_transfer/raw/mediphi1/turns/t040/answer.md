The first confirmation batch gains 3.51 points with a 1.36-point paired standard error. This is consistent with replication, but it is only part of the predeclared confirmation test. I will save its paired baseline and prepare the second batch, keeping the candidate unchanged and postponing the acceptance decision until the full candidate, control, and donor comparisons are complete.

```python
# Hypothesis: the fixed candidate passes the full untouched confirmation test, not just its first batch.
score_cache[19]=score_frame(19)
assert set(score_cache[19]["id"])==set(confirm_batches[0])
for r in read_jsonl(W/"score_19.jsonl"):
    base_by_id[r["id"]]=r["original"]
with open(W/"notes.md","a") as f:
    f.write("\nPass 19 confirmation batch 1: "+repr(paired_stats(score_cache[19]))
            +"; margin "+repr(paired_stats(score_cache[19],"dm"))+". "
            "No tuning; await all confirmation batches and controls.\n")
print(json.dumps(confirm_batches[1],separators=(",",":")))
```
