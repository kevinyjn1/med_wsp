The combined candidate has 12 rescues and three regressions, compared with 10 rescues and one regression for MLPs alone, so the added attention weights have not earned their place. The activation metadata confirms right-padding with -1; my attempted token display hit that padding and failed, without affecting the saved arrays. I will correct the display handling and rank MLP units using activity-weighted weight changes on the failed discovery cases, with the solved examples serving as a reference for general prompt activity. I will then copy the gate row, up row, and down-projection column together for the top quarter of units in each selected layer.

```python
# Hypothesis: task-active MLP units concentrate enough useful donor changes to replace most of the dense MLP edit.
assert meta6["ids"] == tf_ids == meta7["ids"]
lengths = meta6["lengths"]
case_labels = patch_cases.loc[tf_ids, "case_type"].to_numpy()
fail_mask = case_labels == "failed"
regions = []
qindex = qdf.set_index("id")
for i, qid in enumerate(tf_ids):
    ids = input6[i, :lengths[i]].tolist()
    prefixes = [tok.decode(ids[:j], skip_special_tokens=False) for j in range(len(ids)+1)]
    text_full = prefixes[-1]
    ends = np.array([len(s) for s in prefixes[1:]])
    starts = np.array([len(s) for s in prefixes[:-1]])
    user_start = text_full.rfind("<|user|>")
    code = str(qindex.loc[qid, "code"])
    code_start = text_full.find(code, user_start)
    option_start = text_full.find("\nA.", code_start)
    answer_start = text_full.rfind("Answer:")
    assert user_start >= 0 and code_start >= 0 and option_start >= 0 and answer_start > option_start
    def span(a, b):
        return np.where((ends > a) & (starts < b))[0]
    code_pos = span(code_start, code_start+len(code))
    code_pos = np.unique(np.r_[code_pos, np.arange(code_pos[-1]+1, min(code_pos[-1]+5, len(ids)))])
    regions.append({
        "code": code_pos,
        "options": span(option_start, answer_start),
        "answer": np.arange(max(0,len(ids)-4), len(ids)),
        "examples": span(0, user_start)
    })
print("Target region token counts, min/max:",
      {r:(min(len(x[r]) for x in regions),max(len(x[r]) for x in regions))
       for r in regions[0]})

unit_rankings, unit_scores, activity_summaries = {}, {}, {}
for layer in mlp_layers:
    a0 = np.load(W / "fwd_6" / f"mlp_act_{layer}.npy", mmap_mode="r")
    a1 = np.load(W / "fwd_7" / f"mlp_act_{layer}.npy", mmap_mode="r")
    energies, differences = {}, {}
    for region in ["code","options","answer","examples"]:
        e, d = [], []
        for i, spans in enumerate(regions):
            x = np.asarray(a0[i,spans[region],:], dtype=np.float32)
            z = np.asarray(a1[i,spans[region],:], dtype=np.float32)
            e.append(np.mean((x*x+z*z)*0.5, axis=0))
            d.append(np.mean((z-x)**2, axis=0))
        energies[region] = np.stack(e)
        differences[region] = np.stack(d)
        del x, z
    name = f"model.layers.{layer}.mlp.down_proj.weight"
    b, donor = load_original(name), load_donor(name)
    bnorm2 = b.square().sum(dim=0).numpy()
    dnorm2 = (donor-b).square().sum(dim=0).numpy()
    # Analyze scalar unit contributions; do not simulate a layer or model.
    task_e = (energies["code"] + energies["options"] + energies["answer"]) / 3
    task_d = (differences["code"] + differences["options"] + differences["answer"]) / 3
    salience = task_e*dnorm2[None,:] + task_d*bnorm2[None,:]
    enrichment = np.sqrt(np.clip(
        task_e.mean(axis=0)/(energies["examples"].mean(axis=0)+1e-8), .25, 4.
    ))
    score = (salience[fail_mask].mean(axis=0) + .25*salience.mean(axis=0))*enrichment
    unit_scores[layer] = score
    unit_rankings[layer] = np.argsort(-score, kind="stable")
    selected = unit_rankings[layer][:2048]
    activity_summaries[layer] = {
        "salience_fraction_top_quarter": float(score[selected].sum()/score.sum()),
        "code_energy_fraction":float(energies["code"][:,selected].sum()/energies["code"].sum()),
        "answer_energy_fraction":float(energies["answer"][:,selected].sum()/energies["answer"].sum())
    }
    print("Layer",layer,activity_summaries[layer],
          "top 12 units:",unit_rankings[layer][:12].tolist())
    del a0,a1,b,donor,energies,differences,task_e,task_d,salience
    gc.collect()

np.savez(W/"unit_rankings.npz", **{str(l):v for l,v in unit_rankings.items()})
np.savez(W/"unit_scores.npz", **{str(l):v for l,v in unit_scores.items()})

import shutil
dense_reference = W / "reference_mlp7_10"
dense_reference.mkdir(exist_ok=True)
for name in mlp_names:
    src = W/"edited"/(name+".npy")
    shutil.copy2(src, dense_reference/src.name)

def install_units(selections, alpha=1.0):
    clear_edits()
    counts = {}
    for layer, units in selections.items():
        idx = torch.as_tensor(np.array(units, dtype=np.int64))
        for part in ["gate_up_proj","down_proj"]:
            name = f"model.layers.{layer}.mlp.{part}.weight"
            b, d = load_original(name), load_donor(name)
            t = b.clone()
            if part == "gate_up_proj":
                rows = torch.cat([idx, idx+8192])
                t[rows] = b[rows] + alpha*(d[rows]-b[rows])
                selected_count = len(rows)*3072
            else:
                t[:,idx] = b[:,idx] + alpha*(d[:,idx]-b[:,idx])
                selected_count = len(idx)*3072
            save_edit(name,t)
            counts[name] = {"selected":selected_count,
                           "changed_bf16":int((t.to(torch.bfloat16)!=b.to(torch.bfloat16)).sum())}
            del b,d,t
    gc.collect()
    return counts

unit_selections = {l:rank[:2048] for l,rank in unit_rankings.items()}
sparse_counts = install_units(unit_selections)
print("Sparse selected/changed fraction:",
      sum(x["selected"] for x in sparse_counts.values())/total_params,
      sum(x["changed_bf16"] for x in sparse_counts.values())/total_params)

with open(W/"notes.md","a") as f:
    f.write("\nPasses 6/7 activation analysis: token spans isolated using exact decoded input IDs. "
            "Unit salience = activity energy * down-weight delta norm squared + activation-difference "
            "energy * base down-column norm squared, equally averaging code/options/answer regions; "
            "failed-case mean plus .25 all-case mean, multiplied by clipped task/example enrichment. "
            "This is a ranking heuristic, not a demonstrated mechanism.\n")
    f.write("Unit salience summaries: "+repr(activity_summaries)+"\n")
    f.write("Next edit: top 2048/8192 units per layer 7-10, coherent gate/up rows and down columns, "
            "alpha1. No attention/norm edits. Counts: "+repr(sparse_counts)+"\n")
    f.write("Dense MLP reference preserved at reference_mlp7_10. 23 forward passes remain.\n")
```
