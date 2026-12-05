The donor's advantage is larger on hard questions and injury codes, with a particularly large gain for seven-character codes ending in S: 14.8 percentage points on the inspected data. That suggests better use of encounter-status information, but it does not yet establish the mechanism. Gains also differ by answer letter, and the donor's margin changes are not uniformly positive, so calibration and letter preference need separate checks. I will quantify those alternatives using existing results, then prepare a discovery-only patching panel containing failures, reverse cases, and cases where the models agree. These deliberately selected cases will locate candidate components, not estimate their general benefit.

```python
# Hypothesis: encounter-status discrimination explains more of the gain than a global change in letter preference.
letters = list("ABCD")

def lp_array(series):
    return np.array([
        [v[k] for k in letters] if isinstance(v, dict) else v
        for v in series
    ], dtype=np.float64)

print("Confidence strata:")
print(summary_by("confidence_bin").to_string())
print("\nPrediction proportions:")
print(pd.DataFrame({
    "base": diag["b_pred"].value_counts(normalize=True),
    "donor": diag["d_pred"].value_counts(normalize=True),
    "truth": diag["answer"].value_counts(normalize=True)
}).round(4).to_string())

# Statistical analysis of stored outputs only, not training or a network forward pass.
B = lp_array(diag["b_letter_logprobs"])
D = lp_array(diag["d_letter_logprobs"])
Bc = B - B.mean(axis=1, keepdims=True)
Dc = D - D.mean(axis=1, keepdims=True)
train_mask = diag["split"].eq("discovery").to_numpy()
test_mask = diag["split"].eq("development").to_numpy()
bm = Bc[train_mask].mean(axis=0)
dm = Dc[train_mask].mean(axis=0)
slope = np.sum((Bc[train_mask] - bm) * (Dc[train_mask] - dm)) / np.sum((Bc[train_mask] - bm)**2)
offset = dm - slope * bm
surrogate = slope * Bc + offset
y = np.array([letters.index(v) for v in diag["answer"]])
def acc(v, mask):
    return float((v[mask].argmax(axis=1) == y[mask]).mean())
print("\nOutput-only affine diagnostic, fitted on discovery:")
print("positive scale:", round(float(slope), 4), "letter offsets:", dict(zip(letters, offset.round(4))))
print("Development accuracy:", {
    "base": round(acc(B, test_mask), 4),
    "donor": round(acc(D, test_mask), 4),
    "base_with_global_scale_and_letter_offsets": round(acc(surrogate, test_mask), 4)
})
residual = Dc[test_mask] - surrogate[test_mask]
print("Centered donor-logprob residual RMSE:", round(float(np.sqrt(np.mean(residual**2))), 4))

import re
def options_dict(v):
    if isinstance(v, dict):
        return v
    return dict(zip(letters, v))

def remove_encounter(s):
    s = s.lower()
    s = re.sub(r",?\s*(initial|subsequent) encounter.*$", "", s)
    s = re.sub(r",?\s*sequela\s*$", "", s)
    return re.sub(r"\s+", " ", s).strip(" ,.")

def remove_laterality(s):
    return re.sub(r"\b(right|left|bilateral|unspecified)\b", "<side>", s.lower())

def diagnostic_flags(row):
    opts = list(options_dict(row["options"]).values())
    enc = [remove_encounter(s) for s in opts]
    lat = [remove_laterality(s) for s in opts]
    return pd.Series({
        "encounter_contrast": len(set(enc)) < len(set(opts)),
        "laterality_contrast": len(set(lat)) < len(set(opts))
    })
flags = diag.apply(diagnostic_flags, axis=1)
diag[flags.columns] = flags
for col in ["encounter_contrast", "laterality_contrast"]:
    print("\nGROUP:", col)
    print(summary_by(col).to_string())

# Draw diagnostic cases only from discovery, distributing selections over levels and letters.
discovery = diag[diag["split"].eq("discovery")].copy()
discovery["case_type"] = np.select(
    [discovery["failed"], discovery["reverse"],
     discovery["b_correct"].astype(bool) & discovery["d_correct"].astype(bool)],
    ["failed", "reverse", "both_right"], default="both_wrong"
)
def balanced_draw(frame, n, seed):
    rr = np.random.default_rng(seed)
    buckets = [
        list(rr.permutation(g["id"].tolist()))
        for _, g in frame.groupby(["level", "answer"], sort=True)
    ]
    rr.shuffle(buckets)
    out = []
    while len(out) < n and any(buckets):
        for bucket in buckets:
            if bucket and len(out) < n:
                out.append(bucket.pop())
    assert len(out) == n
    return out

patch_ids = []
for j, (kind, count) in enumerate(
    [("failed", 32), ("reverse", 8), ("both_right", 16), ("both_wrong", 8)]
):
    patch_ids.extend(balanced_draw(
        discovery[discovery["case_type"].eq(kind)], count, 910 + j
    ))
patch_cases = discovery.set_index("id").loc[patch_ids].copy()
print("\nPatch-panel composition:")
print(pd.crosstab(patch_cases["case_type"], patch_cases["level"]).to_string())
print("Patch IDs:", json.dumps(patch_ids))
print("Example failed-case code and contrasting options:")
for _, r in patch_cases[patch_cases["failed"]].head(4).iterrows():
    od = options_dict(r["options"])
    excerpt = "correct: " + od[r["answer"]] + " | base: " + od[r["b_pred"]]
    print(str(r["id"]), r["code"], excerpt[:280].encode("ascii", "replace").decode())

request = {
    "type": "patch", "model": "original", "questions": patch_ids,
    "patches": [
        {"layer": layer, "component": component}
        for layer in range(32) for component in ["attn", "mlp", "resid"]
    ]
}
(W / "patch_screen_request.json").write_text(json.dumps(request))
with open(W / "notes.md", "a") as f:
    f.write("\n## Initial behavioral diagnosis\n")
    f.write(summary_by("level").to_string() + "\n")
    f.write(summary_by("seventh").to_string() + "\n")
    f.write("Discovery-fitted output-only slope and letter offsets: "
            + repr((float(slope), offset.tolist())) + "\n")
    f.write("Development affine-surrogate accuracy: "
            + str(acc(surrogate, test_mask)) + "; original: "
            + str(acc(B, test_mask)) + "; donor: " + str(acc(D, test_mask)) + "\n")
    f.write("Patch panel: 32 failed, 8 reverse, 16 both right, 8 both wrong; discovery only.\n")
print("Patch request saved. No forward passes used.")
```
