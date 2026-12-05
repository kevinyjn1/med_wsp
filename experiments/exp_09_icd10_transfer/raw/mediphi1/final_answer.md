## Final edit retained

`WORK/edited` contains only these eight tensors, for zero-indexed layers **7-10**:

- `mlp.gate_up_proj.weight`
- `mlp.down_proj.weight`

Each uses **W_base + 2 × (W_donor − W_base)**. All other weights remain unchanged.

The audit verified **170,682,619 changed values: 4.47% of all parameters**. The eight containing tensors span 7.90% of parameters. No prohibited tensors were edited.

## Evidence

On the **1,024 reserved, outcome-independent practice confirmation questions**, mean accuracy across difficulties was:

- Base: **49.86%**
- Edited base: **52.95%**
- Donor: **54.48%**
- Same-size, same-dose random control: **49.30%**

The edit gained **3.09 percentage points**, paired SE **0.81**, with **50 rescues and 18 regressions**. It exceeded the control by **3.66 points**, paired SE **0.77**, and recovered **66.9%** of the donor’s measured advantage.

This passes the predeclared acceptance rule. However, uncertainty still includes recovery below half; 66.9% is a point estimate, not a precise guarantee. Separate independent replication showed **+4.40 points**, recovering approximately **90%** of its donor gap.

## How the edit was selected

Failure-focused activation patching motivated component tests, but candidate selection used outcome-independent questions. Early normalization edits and attention-only transfers were less convincing. The four-MLP transfer showed a dose response: screening gains of **1.39, 2.50, and 4.17 points** at doses **0.5, 1, and 2**.

Selecting only the highest-ranked quarter of MLP units lost much of the benefit. Projection-only ablations failed the predeclared retention threshold. The full candidate was then frozen before replication and confirmation.

## What was transferred

The experiments establish **causal sufficiency of donor changes in these four MLPs**, not a uniquely necessary circuit or a neuron-level explanation. The best-supported behavioral description is improved code-description discrimination under the evaluation context.

Encounter-contrast questions contributed **0.89 points** of the confirmation gain; laterality contrasts contributed **0.64 points**; non-injury questions contributed **1.46 points**. These overlapping categories are descriptive, not a causal partition.

A frozen global letter-bias surrogate lost **0.47 points**, so that simple explanation does not reproduce the gain. Nevertheless, isolated, answer-rotated probes showed **no aggregate accuracy improvement**, and laterality margins worsened. I therefore cannot claim that the edit installs a general laterality rule, or precisely separate individual-code knowledge from compositional regularities.

## Remaining limitation

The base and edited model both answered all **10 informal medical questions** correctly under all four answer rotations, with no regressions. That small, ceiling-limited check **does not establish general medical-exam preservation**.

The retained edit earned its place on independent practice evidence. Actual held-out performance and broad medical preservation remain unverified.