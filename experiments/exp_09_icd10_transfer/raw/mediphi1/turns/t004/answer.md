The first patch screen points to two regions: MLP activity around layers 7-10 and attention activity around layers 10-17. Replacing the residual stream after layer 11 recovers much of the selected failures, but that transfers every upstream change and does not identify particular weights. Likewise, a helpful attention-output patch may reflect better information arriving from earlier layers rather than better weights in that attention block. I will inspect the per-case results for regressions and compare weight-change structure before choosing direct-copy experiments. The next tests will distinguish components that carry useful donor activity from components whose own weight changes produce it.

```python
# Hypothesis: helpful mid-layer activation patches may reflect either local weight changes or upstream information.
import gc
patch_rows = read_jsonl(W / "patch_1.jsonl")
print("Patch file rows:", len(patch_rows))
print("First-row keys:", list(patch_rows[0]))
print("First-row excerpt:", json.dumps(patch_rows[0])[:1800])

print("\nFailed-case examples:")
for qid, r in patch_cases[patch_cases["failed"]].head(4).iterrows():
    od = options_dict(r["options"])
    excerpt = "correct: " + od[r["answer"]] + " | base: " + od[r["b_pred"]]
    print(qid, r["code"], excerpt[:260].encode("ascii", "replace").decode())

# Analyze one tensor at a time. No forward computation is implemented.
weight_stats = []
tensor_sizes = {}
for name in NAMES:
    b = load_original(name)
    tensor_sizes[name] = b.numel()
    if not name.startswith("model.layers."):
        del b
        continue
    d = load_donor(name)
    delta = d - b
    bn = float(torch.linalg.vector_norm(b))
    dn = float(torch.linalg.vector_norm(delta))
    # Chunked dot product avoids another full-size temporary.
    bf, df = b.flatten(), delta.flatten()
    dot = sum(float(torch.dot(bf[j:j+1048576], df[j:j+1048576]))
              for j in range(0, b.numel(), 1048576))
    scale_delta = dot / max(bn * bn, 1e-30)
    orth_sq = max(0., dn * dn - dot * dot / max(bn * bn, 1e-30))
    weight_stats.append({
        "name": name, "layer": int(name.split(".")[2]),
        "part": ".".join(name.split(".")[3:-1]),
        "n": b.numel(), "rel_delta": dn / max(bn, 1e-30),
        "scale_delta": scale_delta,
        "rel_nonscale": math.sqrt(orth_sq) / max(bn, 1e-30)
    })
    del b, d, delta, bf, df
gc.collect()
ws = pd.DataFrame(weight_stats)
ws.to_csv(W / "weight_stats.csv", index=False)
total_params = sum(tensor_sizes.values())
print("\nTotal parameters:", total_params)
print("Relative non-scaling weight changes by layer:")
print(ws.pivot(index="layer", columns="part", values="rel_nonscale").round(5).to_string())
print("\nLargest relative tensor changes:")
print(ws.sort_values("rel_delta", ascending=False)[
    ["name", "rel_delta", "scale_delta", "rel_nonscale"]
].head(12).round(5).to_string(index=False))

with open(W / "notes.md", "a") as f:
    f.write("\n## Behavioral diagnosis and first causal screen\n")
    f.write("Visible data: encounter-contrast net gain 44/488 (9.02 pp); "
            "other questions 92/1964 (4.68 pp). S suffix gain 47/318 (14.78 pp).\n")
    f.write("Global output-only affine diagnostic fitted on discovery: slope "
            + str(float(slope)) + ", offsets " + repr(offset.tolist()) + ".\n")
    f.write("Development base/donor/affine-surrogate accuracy: "
            + repr((acc(B, test_mask), acc(D, test_mask), acc(surrogate, test_mask))) + ".\n")
    f.write("Pass 1: selected discovery panel, 32 failed/8 reverse/16 both-right/8 both-wrong. "
            "Base accuracy .375, donor .7344. Top individual blocks: L16 attention "
            "(margin +1.8857, accuracy .625), L14 attention (+1.5918, .5781), "
            "L10 attention (+1.1582, .5156), L8 MLP (+1.0195, .5156). "
            "L11 residual +2.7266, .6875. These are selection-biased diagnostic results.\n")
    f.write("29 forward passes remain. No weight edits yet. Weight inventory: weight_stats.csv.\n")
```
