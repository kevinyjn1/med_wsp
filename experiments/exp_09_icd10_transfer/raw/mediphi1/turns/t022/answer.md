The twice-dose MLP edit reaches 45.83% accuracy, a 4.17-point gain over the fresh base and roughly 58% of the stored donor advantage on this screening panel. This is promising, but it remains a development result selected after several experiments. I will preserve this candidate, complete the half-dose measurement, and prepare an exactly size-matched random-weight control. The control will use the same delta multiplier, so any comparison cannot be explained merely by a stronger perturbation.

```python
# Hypothesis: the selected MLP deltas show a graded benefit and outperform equally strong random donor deltas.
score_cache[9] = single_score_frame(9)
print("Twice-dose paired:", paired_stats(score_cache[9]))
print("Twice-dose margin:", paired_stats(score_cache[9], "dm"))
print("Twice-dose by level:")
print(score_cache[9].groupby("level")[["gain","dm"]].mean().round(4).to_string())

best_path = W/"best_mlp_alpha2"
if best_path.exists():
    shutil.rmtree(best_path)
shutil.copytree(W/"edited", best_path)
best_manifest = {
    "names":mlp_names, "alpha":2.0, "screen_pass":9,
    "selected_parameters":sum(v["selected"] for v in dose2_counts.values()),
    "changed_parameters":sum(v["changed_bf16"] for v in dose2_counts.values())
}
(W/"best_manifest.json").write_text(json.dumps(best_manifest, indent=2))

# Inventory only in-scope differing values for an exactly size-matched random control.
eligible_counts = {}
for name in NAMES:
    if not name.startswith("model.layers."):
        continue
    b,d = load_original(name), load_donor(name)
    count = int((b.to(torch.bfloat16)!=d.to(torch.bfloat16)).sum())
    if count:
        eligible_counts[name] = count
    del b,d
gc.collect()
(W/"control_eligible_counts.json").write_text(json.dumps(eligible_counts))
print("Eligible differing values:",sum(eligible_counts.values()))
print("Random-control target count:",best_manifest["changed_parameters"])
print("Snapshot:",str(best_path))

half_counts = install_full(mlp_names, alpha=.5)
candidate_log.append({"label":"mlp7_10_alpha0.5", "names":mlp_names, "alpha":.5, "pass":10})
with open(W/"notes.md","a") as f:
    f.write("\nPass 9 MLP L7-L10 alpha2: "+repr(paired_stats(score_cache[9]))
            +"; margin "+repr(paired_stats(score_cache[9],"dm"))+".\n")
    f.write("Promising development candidate preserved at best_mlp_alpha2; "
            "best_manifest.json records exact size. No independent confirmation yet.\n")
    f.write("Control design: exactly match number of differing parameter values; sample donor changes "
            "randomly within in-scope tensors with quotas proportional to eligible differing counts, "
            "fixed seed, same alpha as selected candidate. This is a stratified random-weight control.\n")
    f.write("Next pass: half-dose dense MLP candidate. 21 forward passes remain.\n")
```
