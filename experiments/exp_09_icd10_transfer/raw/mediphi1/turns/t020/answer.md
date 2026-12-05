The top-quarter unit edit gains only 1.11 percentage points, so it retains less than half the dense MLP candidate's accuracy benefit. That argues against claiming a compact unit-level localization from this ranking. I will return to the better-supported four MLPs and test a predeclared dose series: zero, half, one, and twice the donor-minus-base change. The one-dose result is already available; the twice-dose test will show whether a stronger version of the same computation helps or instead causes regressions. This changes the strength of a fixed edit, without fitting individual weights.

```python
# Hypothesis: the four selected MLPs have a reproducible dose-response, rather than an accidental threshold effect.
score_cache[8] = single_score_frame(8)
print("Sparse-unit paired:", paired_stats(score_cache[8]))
print("Sparse-unit margin:", paired_stats(score_cache[8], "dm"))
print("Sparse-unit by level:")
print(score_cache[8].groupby("level")[["gain","dm"]].mean().round(4).to_string())

dose_grid = [0.0, 0.5, 1.0, 2.0]
dose2_counts = install_full(mlp_names, alpha=2.0)
print("Twice-dose selected/changed fraction:",
      sum(v["selected"] for v in dose2_counts.values())/total_params,
      sum(v["changed_bf16"] for v in dose2_counts.values())/total_params)
candidate_log.append({"label":"mlp7_10_alpha2", "names":mlp_names, "alpha":2., "pass":9})
with open(W/"notes.md","a") as f:
    f.write("\nPass 8 top-quarter units, alpha1: "+repr(paired_stats(score_cache[8]))
            +"; margins "+repr(paired_stats(score_cache[8],"dm"))+".\n")
    f.write("Sparse ranking loses most dense accuracy benefit; not a sufficient localization. "
            "Return to MLP L7-L10. Predeclared dose grid 0/.5/1/2; "
            "0 and 1 already measured. Next alpha2, then alpha.5. "
            "Alpha2 is extrapolation of donor-base deltas, not scaling a whole tensor.\n")
    f.write("22 forward passes remain; confirmation and replication still untouched.\n")
```
