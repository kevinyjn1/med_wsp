The MLP-only edit reaches 44.17% accuracy versus the fresh base's 41.67%, a 2.50-point gain, with a larger margin improvement than the attention-only edit. I still need its paired uncertainty before treating that as reliable. I will compare which questions each edit changes, then test their combination for complementary effects. If the combination is promising, I will use activation measurements to reduce it to selected heads or MLP units rather than retain all these tensors.

```python
# Hypothesis: the earlier MLP changes and mid-layer attention changes provide complementary improvements.
s4raw = read_jsonl(W / "score_4.jsonl")
print("Single-model score schema:", list(s4raw[0]))
print("First-row excerpt:", json.dumps(s4raw[0])[:900])

base_by_id = {r["id"]: r["original"] for r in read_jsonl(W / "score_3.jsonl")}
def single_score_frame(k, model_key="edited"):
    records = []
    for r in read_jsonl(W / f"score_{k}.jsonl"):
        a = base_by_id[r["id"]]
        e = r.get(model_key, r)
        records.append({
            "id":r["id"], "base_correct":int(a["correct"]),
            "edit_correct":int(e["correct"]),
            "gain":int(e["correct"])-int(a["correct"]),
            "dm":e["margin"]-a["margin"],
            "base_pred":a["pred"], "edit_pred":e["pred"],
            "base_margin":a["margin"], "edit_margin":e["margin"]
        })
    return pd.DataFrame(records).merge(
        qdf[["id","code","level","answer","chapter","seventh"]], on="id",
        validate="one_to_one"
    )
score_cache[4] = single_score_frame(4)
print("MLP paired:", paired_stats(score_cache[4]))
print("MLP margin paired:", paired_stats(score_cache[4], "dm"))
print("MLP by level:")
print(score_cache[4].groupby("level")[["base_correct","edit_correct","gain","dm"]].mean().round(4))
comparison = score_cache[3][["id","gain"]].merge(
    score_cache[4][["id","gain"]], on="id", suffixes=("_attn","_mlp"))
print("Overlap of attention and MLP accuracy changes:")
print(pd.crosstab(comparison["gain_attn"], comparison["gain_mlp"]).to_string())

combo_names = mlp_names + attn_names
combo_counts = install_full(combo_names)
print("Combined selected/changed fractions:",
      sum(v["selected"] for v in combo_counts.values())/total_params,
      sum(v["changed_bf16"] for v in combo_counts.values())/total_params)
candidate_log.append({"label":"mlp7_10_attn10_14_16", "names":combo_names, "alpha":1., "pass":5})
with open(W / "notes.md", "a") as f:
    f.write("\nPass 4 MLP L7-L10 only, edited-model retry succeeded: "
            + repr(paired_stats(score_cache[4])) + "; margins "
            + repr(paired_stats(score_cache[4], "dm")) + ".\n")
    f.write("Pass 5 planned: combination of MLP L7-L10 and attention L10/14/16, alpha1. "
            "Use cached identical fresh original scores for screening-only paired analyses.\n")
```
