Down-projection changes alone reach 43.61%, a 1.94-point gain, which is well below the full edit's 4.17-point gain. Thus, changing only how the base's existing MLP features are written out is not sufficient under the declared selection rule. I will now test the complementary gate/up-only edit. This asks whether altered feature computation accounts for most of the benefit while the original down projections remain in place.

```python
# Hypothesis: gate/up changes contribute more of the gain than down-projection changes alone.
score_cache[11] = single_score_frame(11)
print("Down-only paired:", paired_stats(score_cache[11]))
print("Down-only margin:", paired_stats(score_cache[11], "dm"))
gate_counts = install_full(gate_names, alpha=2.)
print("Gate/up-only selected/changed fractions:",
      sum(v["selected"] for v in gate_counts.values())/total_params,
      sum(v["changed_bf16"] for v in gate_counts.values())/total_params)
with open(W/"notes.md","a") as f:
    f.write("\nPass 11 down-only alpha2: "+repr(paired_stats(score_cache[11]))
            +"; margins "+repr(paired_stats(score_cache[11],"dm"))+".\n")
    f.write("Does not meet smaller-variant retention rule. Next gate_up-only alpha2. "
            "19 forward passes remain.\n")
```
