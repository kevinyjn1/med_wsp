The third replication batch gains 4.69 points, so all three independent batches support the screening result. I will now calculate the pooled difficulty-balanced gain, its uncertainty, and the fraction of the donor advantage recovered. I will also test a stronger letter-preference explanation using separate output-only offsets for each difficulty level. Then I will install the predeclared random control, matching exactly 170,682,619 changed values and the same twice-delta strength. The candidate remains preserved, and the confirmation set remains untouched.

```python
# Hypothesis: the replicated gain reflects selected MLP changes, not generic perturbation or difficulty-specific letter bias.
score_cache[15] = score_frame(15)
for r in read_jsonl(W/"score_15.jsonl"):
    base_by_id[r["id"]] = r["original"]
rep_candidate = pd.concat([score_cache[k] for k in [13,14,15]],ignore_index=True)
assert len(rep_candidate)==1024 and rep_candidate["id"].is_unique
print("POOLED REPLICATION:",paired_stats(rep_candidate))
print("POOLED MARGIN:",paired_stats(rep_candidate,"dm"))
print(rep_candidate.groupby("level").agg(
    n=("id","size"),base=("base_correct","mean"),edited=("edit_correct","mean"),
    gain=("gain","mean"),dm=("dm","mean")).round(5).to_string())

def subset_results(path, ids):
    wanted = set(ids)
    out = []
    with open(path) as f:
        for j,line in enumerate(f):
            if not line.strip():
                continue
            row=json.loads(line)
            qid=row.get("id",questions[j]["id"])
            if qid in wanted:
                out.append(dict(row,id=qid))
    return out

rep_donor = pd.DataFrame(subset_results(P/"donor_results.jsonl",rep_ids))
rep_candidate = rep_candidate.merge(
    rep_donor[["id","correct","margin"]].rename(
        columns={"correct":"donor_correct","margin":"donor_margin"}),on="id")
rep_candidate["donor_gain"] = rep_candidate["donor_correct"].astype(int)-rep_candidate["base_correct"]
donor_gap = rep_candidate.groupby("level")["donor_gain"].mean().mean()
print("Replication donor gap and candidate recovery:",float(donor_gap),
      paired_stats(rep_candidate)["macro_delta"]/donor_gap)

# Output-only diagnostic. Fit no network weights and use no answer labels in fitting.
screen_rows = read_jsonl(W/"score_9.jsonl")
screen_b = np.array([base_by_id[r["id"]]["letter_logprobs"] for r in screen_rows])
screen_e = np.array([r["edited"]["letter_logprobs"] for r in screen_rows])
screen_levels = qindex.loc[[r["id"] for r in screen_rows],"level"].to_numpy()
screen_b -= screen_b.mean(axis=1,keepdims=True)
screen_e -= screen_e.mean(axis=1,keepdims=True)
bias_models={}
for level in ["easy","medium","hard"]:
    sel=screen_levels==level
    bx,ex=screen_b[sel],screen_e[sel]
    bm2,em2=bx.mean(axis=0),ex.mean(axis=0)
    slope2=float(((bx-bm2)*(ex-em2)).sum()/((bx-bm2)**2).sum())
    bias_models[level]=(slope2,em2-slope2*bm2)
surrogate_correct=[]
for _,r in rep_candidate.iterrows():
    bl=np.array(base_by_id[r["id"]]["letter_logprobs"],dtype=float)
    sl,off=bias_models[r["level"]]
    pred=letters[int(np.argmax(sl*(bl-bl.mean())+off))]
    surrogate_correct.append(int(pred==r["answer"]))
rep_candidate["bias_only_gain"]=np.array(surrogate_correct)-rep_candidate["base_correct"]
print("Difficulty-specific output-only surrogate replication gain:",
      rep_candidate.groupby("level")["bias_only_gain"].mean().mean())
print("Diagnostic slopes:",{k:round(v[0],4) for k,v in bias_models.items()})

rep_feature_rows = qindex.loc[rep_candidate["id"]].reset_index()
rep_flags = rep_feature_rows.apply(diagnostic_flags,axis=1)
rep_feature_rows[rep_flags.columns]=rep_flags
rep_candidate=rep_candidate.merge(
    rep_feature_rows[["id","encounter_contrast","laterality_contrast"]],on="id")
print("Replication encounter contrast:")
print(rep_candidate.groupby("encounter_contrast").agg(
    n=("id","size"),net=("gain","sum"),gain=("gain","mean"),
    donor_gain=("donor_gain","mean")).round(4).to_string())
rep_candidate.to_csv(W/"replication_candidate_analysis.csv",index=False)

# Exactly size-matched stratified random donor-delta control.
required_bytes=sum(tensor_sizes[n]*4 for n,k in control_quotas.items() if k)
assert shutil.disk_usage(W).free > required_bytes*1.1, "Insufficient space for full control tensors"
clear_edits()
control_rng=np.random.default_rng(control_seed)
control_actual=0
for name in control_names:
    count=control_quotas[name]
    if not count:
        continue
    b,d=load_original(name),load_donor(name)
    eligible=np.flatnonzero((b.to(torch.bfloat16)!=d.to(torch.bfloat16)).numpy().ravel())
    assert len(eligible)==eligible_counts[name]
    chosen=eligible[control_rng.choice(len(eligible),size=count,replace=False)]
    idx=torch.from_numpy(chosen)
    t=b.clone()
    tf=t.flatten()
    bf,df=b.flatten(),d.flatten()
    tf[idx]=bf[idx]+final_alpha*(df[idx]-bf[idx])
    actual=int((t.to(torch.bfloat16)!=b.to(torch.bfloat16)).sum())
    assert actual==count
    save_edit(name,t)
    control_actual+=actual
    del b,d,t,tf,bf,df,eligible,chosen,idx
gc.collect()
assert control_actual==final_changed
print("Installed random control: tensors",len(edited()),"changed values",control_actual)
with open(W/"notes.md","a") as f:
    f.write("\nPasses 13-15 pooled independent replication: "+repr(paired_stats(rep_candidate))
            +"; margin "+repr(paired_stats(rep_candidate,"dm"))+".\n")
    f.write("Replication donor gap "+str(float(donor_gap))+", recovered fraction "
            +str(paired_stats(rep_candidate)["macro_delta"]/donor_gap)+".\n")
    f.write("Difficulty-specific output-only bias surrogate gain "
            +str(rep_candidate.groupby("level")["bias_only_gain"].mean().mean())+".\n")
    f.write("Matched random control installed: seed 98417, alpha2, exactly "
            +str(control_actual)+" differing values. Candidate preserved at best_mlp_alpha2. "
            "Next three passes score control on identical replication batches. "
            "15 forward passes remain; confirmation unopened.\n")
```
