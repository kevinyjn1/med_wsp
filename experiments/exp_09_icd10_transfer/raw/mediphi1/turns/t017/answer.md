Both activation captures succeeded, and the donor assigns higher average likelihood to the prompt tokens, although that includes the solved examples and is not evidence of better answer selection by itself. I will separate the final question from those examples and examine code, description, and answer-position activity independently. For unit selection, I will use a fixed activation-weighted change score, not fit weights to the answers. I will also check whether the combined candidate's unchanged accuracy hides different rescues and regressions before deciding which larger edit to preserve as a reference.

```python
# Hypothesis: a subset of MLP units carries task-relevant changes at code and description positions.
score_cache[5] = single_score_frame(5)
print("Combined paired:", paired_stats(score_cache[5]))
print("Combined margin:", paired_stats(score_cache[5], "dm"))
print("Combined by level:")
print(score_cache[5].groupby("level")[["gain","dm"]].mean().round(4).to_string())

meta6 = json.loads((W / "fwd_6" / "meta.json").read_text())
meta7 = json.loads((W / "fwd_7" / "meta.json").read_text())
print("\nActivation metadata keys:", list(meta6))
print("Metadata excerpt:", json.dumps(meta6)[:2500])
input6 = np.load(W / "fwd_6" / "input_ids.npy", mmap_mode="r")
input7 = np.load(W / "fwd_7" / "input_ids.npy", mmap_mode="r")
assert np.array_equal(input6, input7)
tf_ids = patch_ids[:16] + patch_ids[32:36] + patch_ids[40:48] + patch_ids[56:60]
assert len(tf_ids) == 32
print("First input tail IDs:", input6[0, -24:].tolist())
print("Tokenizer special token IDs:",
      {s:tok.token_to_id(s) for s in ["<|user|>","<|assistant|>","<|end|>","<|endoftext|>","<unk>"]})
print("First input trailing excerpt:",
      tok.decode(input6[0].tolist(), skip_special_tokens=False)[-280:].encode("ascii","replace").decode())

# Preserve the best smaller dense reference before testing unit subsets.
import shutil
dense_reference = W / "reference_mlp7_10"
dense_reference.mkdir(exist_ok=True)
for name in mlp_names:
    src = W / "edited" / (name + ".npy")
    shutil.copy2(src, dense_reference / src.name)
with open(W / "notes.md", "a") as f:
    f.write("\nPass 5 combined candidate: " + repr(paired_stats(score_cache[5]))
            + "; margin " + repr(paired_stats(score_cache[5], "dm")) + ".\n")
    f.write("No net accuracy improvement over smaller MLP-only edit. "
            "MLP-only donor tensors preserved at reference_mlp7_10.\n")
    f.write("Passes 6/7: original/donor all-position activations on 32 discovery cases. "
            "MLP layers 7-10 and residuals 7/11 captured; not validation data. "
            "23 forward passes remain.\n")
```
