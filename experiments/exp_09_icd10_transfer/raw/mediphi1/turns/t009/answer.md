Copying the three attention blocks produced a 1.39-point accuracy gain, but its 0.83-point standard error makes that result inconclusive. The positive margin change, 0.258 with standard error 0.089, is stronger evidence that these weights help somewhat. It still falls short of recovering half the donor's screening advantage. I will now test MLPs 7-10 alone, because their activation patches were helpful and they precede the useful layer-11 residual checkpoint. Comparing these isolated candidates will show whether the upstream MLP changes are a better starting point than the attention changes.

```python
# Hypothesis: MLP weight changes in layers 7-10 generate useful information subsequently carried by attention.
def score_frame(k):
    rows = read_jsonl(W / f"score_{k}.jsonl")
    records = []
    for r in rows:
        a, e = r["original"], r["edited"]
        records.append({
            "id": r["id"], "base_correct": int(a["correct"]),
            "edit_correct": int(e["correct"]),
            "gain": int(e["correct"])-int(a["correct"]),
            "dm": e["margin"]-a["margin"],
            "base_pred": a["pred"], "edit_pred": e["pred"],
            "base_margin": a["margin"], "edit_margin": e["margin"]
        })
    return pd.DataFrame(records).merge(
        qdf[["id", "code", "level", "answer", "chapter", "seventh"]],
        on="id", validate="one_to_one"
    )

def paired_stats(frame, value="gain"):
    g = frame.groupby("level")[value]
    estimate = float(g.mean().mean())
    se = float(np.sqrt(sum(x.var(ddof=1)/len(x) for _, x in g))/g.ngroups)
    return {"macro_delta": estimate, "macro_se": se,
            "n": len(frame), "rescues": int(frame["gain"].eq(1).sum()),
            "regressions": int(frame["gain"].eq(-1).sum())}

score_cache = {k: score_frame(k) for k in [2, 3]}
print("Attention score by difficulty:")
print(score_cache[3].groupby("level").agg(
    n=("id", "size"), base=("base_correct", "mean"),
    edited=("edit_correct", "mean"), delta=("gain", "mean"), dm=("dm", "mean")
).round(4).to_string())
print("Attention paired macro statistics:", paired_stats(score_cache[3]))

mlp_layers = [7, 8, 9, 10]
mlp_names = [
    f"model.layers.{l}.mlp.{part}.weight"
    for l in mlp_layers for part in ["gate_up_proj", "down_proj"]
]
mlp_counts = install_full(mlp_names)
print("\nMLP selected/changed fractions:",
      sum(v["selected"] for v in mlp_counts.values())/total_params,
      sum(v["changed_bf16"] for v in mlp_counts.values())/total_params)
candidate_log.append({"label":"mlp_7_10_alpha1", "names":mlp_names, "alpha":1., "pass":4})
with open(W / "notes.md", "a") as f:
    f.write("\nPass 3 attention L10/14/16: +1.39 pp, SE .83 pp, 7 rescues/2 regressions; "
            "margin +.2581 SE .0886 on screening. Suggestive but insufficient.\n")
    f.write("Next candidate MLP gate_up/down L7-L10 only, alpha1. "
            "All attention and norm edits removed. Counts: " + repr(mlp_counts) + "\n")
```
