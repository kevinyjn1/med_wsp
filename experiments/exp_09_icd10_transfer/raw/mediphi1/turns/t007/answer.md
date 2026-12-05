The early normalization edit gained only 0.56 percentage points with a 0.68-point paired standard error, and its margin change was essentially zero. That is not convincing evidence of benefit, so I will remove it. The next experiment copies the attention projections in layers 10, 14, and 16, the three strongest individual attention patches. This directly tests whether those blocks' weight changes are sufficient, rather than merely transmitting useful information produced upstream. A clear paired gain would justify narrowing the edit to individual heads; little effect would shift attention toward the earlier MLPs.

```python
# Hypothesis: local attention-weight changes in layers 10, 14, and 16 are sufficient to recover part of the advantage.
dev_ids = dev_ids[:360]
(W / "development_screen_ids.json").write_text(json.dumps(dev_ids))
s2 = read_jsonl(W / "score_2.jsonl")
print("Score row schema:", list(s2[0]))
print("Score row excerpt:", json.dumps(s2[0])[:1500])
screen_diag = diag.set_index("id").loc[dev_ids]
print("Stored screening original/donor accuracy:",
      screen_diag[["b_correct", "d_correct"]].mean().round(5).to_dict())

def install_full(names, alpha=1.0):
    clear_edits()
    counts = {}
    for name in names:
        b, d = load_original(name), load_donor(name)
        t = b + alpha * (d - b)
        save_edit(name, t)
        counts[name] = {
            "selected": b.numel(),
            "changed_bf16": int((t.to(torch.bfloat16) != b.to(torch.bfloat16)).sum())
        }
        del b, d, t
    gc.collect()
    return counts

attn_layers = [10, 14, 16]
attn_names = [
    f"model.layers.{l}.self_attn.{part}.weight"
    for l in attn_layers for part in ["qkv_proj", "o_proj"]
]
attn_counts = install_full(attn_names)
print("Attention edit counts:", attn_counts)
print("Selected fraction:", sum(v["selected"] for v in attn_counts.values())/total_params)
print("Changed fraction:", sum(v["changed_bf16"] for v in attn_counts.values())/total_params)
candidate_log.append({"label":"attn_10_14_16_alpha1", "names":attn_names, "alpha":1., "pass":3})
with open(W / "notes.md", "a") as f:
    f.write("\nPass 2, early norms on fixed 360-question screening panel: "
            "base .4167, edited .4222; paired +.0056 SE .0068, 4 rescues/2 regressions, "
            "margin +.0037 SE .037. Rejected as unconvincing; removed.\n")
    f.write("Next candidate: full qkv/o projections at L10, L14, L16, alpha=1. "
            + repr(attn_counts) + "\n")
```
