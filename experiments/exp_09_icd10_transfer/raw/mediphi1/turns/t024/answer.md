The dose response is orderly: half dose gains 1.39 points, one dose 2.50 points, and twice dose 4.17 points; the margin improvement also grows approximately proportionally. This supports a causal contribution from the selected MLP changes rather than a single fortunate decision-boundary shift. Before retaining both MLP projections, I will test their roles separately at twice dose. The down-projection-only test asks whether changing how existing features are written into the residual stream is sufficient, without changing the gate and up projections that compute those features.

```python
# Hypothesis: down-projection changes alone may retain the gain with a substantially smaller edit.
score_cache[10] = single_score_frame(10)
dose_summary = []
for alpha, k in [(.5,10),(1.,4),(2.,9)]:
    st = paired_stats(score_cache[k])
    mt = paired_stats(score_cache[k], "dm")
    dose_summary.append({"alpha":alpha,"accuracy_gain":st["macro_delta"],
                         "accuracy_se":st["macro_se"],"margin_gain":mt["macro_delta"],
                         "margin_se":mt["macro_se"]})
print("Dose response:")
print(pd.DataFrame(dose_summary).round(5).to_string(index=False))
down_names = [n for n in mlp_names if ".down_proj." in n]
gate_names = [n for n in mlp_names if ".gate_up_proj." in n]
down_counts = install_full(down_names, alpha=2.)
print("Down-only selected/changed fractions:",
      sum(v["selected"] for v in down_counts.values())/total_params,
      sum(v["changed_bf16"] for v in down_counts.values())/total_params)
with open(W/"notes.md","a") as f:
    f.write("\nPass 10 half-dose dense MLP: "+repr(paired_stats(score_cache[10]))
            +"; margin "+repr(paired_stats(score_cache[10],"dm"))+".\n")
    f.write("Dose response: "+repr(dose_summary)+"\n")
    f.write("Next two screening ablations: down-only alpha2, then gate_up-only alpha2. "
            "Prefer a smaller variant only if it retains at least 90% of the full alpha2 "
            "screening gain and at least half the stored donor gap. "
            "Otherwise retain the full candidate for independent testing.\n")
```
