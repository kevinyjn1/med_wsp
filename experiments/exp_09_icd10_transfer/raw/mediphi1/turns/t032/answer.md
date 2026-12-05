The second replication batch also improves, by 3.81 points with a 1.73-point paired standard error. Its margin gain is close to the first batch's, but the question-level regressions still matter. I will record this batch and run the remaining 341 questions without changing the edit, then calculate the pooled difficulty-balanced estimate and donor-gap recovery.

```python
# Hypothesis: the pooled replication gain remains positive and substantial after all preselected questions are included.
score_cache[14] = score_frame(14)
assert set(score_cache[14]["id"]) == set(rep_batches[1])
for r in read_jsonl(W/"score_14.jsonl"):
    base_by_id[r["id"]] = r["original"]
with open(W/"notes.md","a") as f:
    f.write("\nPass 14 replication batch 2: "+repr(paired_stats(score_cache[14]))
            +"; margin "+repr(paired_stats(score_cache[14],"dm"))+". "
            "Edit unchanged; third batch pending.\n")
print(json.dumps(rep_batches[2],separators=(",",":")))
```
