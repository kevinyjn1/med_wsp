The weight inventory reveals a small candidate worth testing first: substantial nonuniform normalization changes are confined to the first three layers, while most later normalization vectors are unchanged. These early changes could affect computations whose differences become visible only in later activation patches. This is a hypothesis based on weight structure, not evidence that large differences are important. I will copy only those four early normalization vectors and test them on a fixed, outcome-independent development panel. If they have little effect, the attention and MLP candidates remain the next targets.

```python
# Hypothesis: a small set of early, nonuniform RMSNorm changes contributes causally to the donor advantage.
patch_long = pd.DataFrame([
    {"id": r["id"], "patch": p, "delta": m-r["base"],
     "patched_margin": m, "base_margin": r["base"]}
    for r in patch_rows for p, m in r["patched"].items()
]).merge(
    patch_cases[["case_type", "encounter_contrast", "seventh"]].reset_index(),
    on="id"
)
patch_grouped = patch_long.groupby(["patch", "case_type"]).agg(
    dm=("delta", "mean"),
    positive_margin=("patched_margin", lambda s: (s > 0).mean())
).unstack("case_type")
top_blocks = ["L16.attn", "L14.attn", "L10.attn", "L8.mlp",
              "L7.mlp", "L9.mlp", "L3.resid", "L7.resid", "L11.resid"]
print("Patch subgroup results (positive margin excludes ties):")
print(patch_grouped.loc[top_blocks].round(3).to_string())

def clear_edits():
    current = edited()
    names = list(current.keys()) if isinstance(current, dict) else list(current)
    for name in names:
        drop_edit(name)

norm_candidates = ws[
    ws["part"].str.contains("layernorm") & ws["rel_nonscale"].gt(1e-5)
]["name"].tolist()
clear_edits()
norm_change_counts = {}
for name in norm_candidates:
    b, d = load_original(name), load_donor(name)
    norm_change_counts[name] = {
        "changed": int((b != d).sum()),
        "total": b.numel(),
        "max_abs_change": float((d-b).abs().max())
    }
    save_edit(name, d)
    del b, d
print("\nCopied norm vectors:", norm_change_counts)
print("Changed parameter share:", sum(v["changed"] for v in norm_change_counts.values())/total_params)

# Fixed 384-question screening panel, balanced by level and answer without using outcomes.
dev_ids = balanced_draw(qdf[qdf["split"].eq("development")], 384, 1851)
(W / "development_screen_ids.json").write_text(json.dumps(dev_ids))
candidate_log = [{"label": "early_norms_alpha1", "names": norm_candidates,
                  "alpha": 1.0, "pass": 2}]
print("\nDEVELOPMENT SCREEN IDS:")
print(json.dumps(dev_ids, separators=(",", ":")))
with open(W / "notes.md", "a") as f:
    f.write("\n## First weight experiment\n")
    f.write("Candidate early_norms_alpha1: " + repr(norm_candidates) + "\n")
    f.write("Changed counts: " + repr(norm_change_counts) + "\n")
    f.write("Development screening: fixed 384 outcome-independent, level/answer-balanced IDs "
            "in development_screen_ids.json. Use larger independent panels for confirmation.\n")
    f.write("No forward pass used in this block; next is pass 2.\n")
```
