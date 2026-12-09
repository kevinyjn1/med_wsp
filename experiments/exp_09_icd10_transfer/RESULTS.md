# EXP-09 Results - Astra copies MediPhi weights into Phi-3.5 for ICD-10 code questions (session mediphi1)

## Experiment
Filippos Bellos, relayed by the researcher on 2026-12-02: "I think we can move on to the next step and give the
models to astra and especially the failed cases." The design is the protocol
`.plans/icd10-weight-transfer-protocol.md`, agreed with the researcher in an interview (2026-12-01, 2026-12-02)
and three further answers on 2026-12-04: Astra copies weights to fix the failed cases, ICD-10 questions only,
and it starts without a scripted map of the layers. No separate experiment contract was written.

Success rule, fixed in the protocol before any run: on held-out questions the copy (1) recovers at least 50 % of
the donor's gain and (2) is more than 2 standard errors above random copies of the same size; and (3) it does
not make MedQA (chat prompt) worse by more than 2 standard errors.

## Run status
PARTIAL. Complete: the first donor (MediPhi), one Astra session, the held-out test with controls, the MedQA
guardrail, the baselines of the second donor (MediPhi-MedCode) and the scripted layer map for both donors (added
2026-12-06, see "Addendum"). Not run: the Astra session with MediPhi-MedCode, the size curve, the MeQSum and
MEDEC guardrails, the check with rotated answer options.

## What actually ran
- **Questions.** MedConceptsQA ICD10CM, three difficulty levels. A hash of the code puts every code on the
  practice side or the held-out side (`wsp/icd10.py`), so no code is on both. Practice: 4,500 questions (1,500
  per level, seed 0), shown to Astra with both models' results. Held out: 6,000 questions (2,000 per level,
  seed 0), never shown.
- **Scoring.** The chat prompt of EXP-08 with three solved examples; one forward pass; the letter among A to D
  with the highest next-token probability. Score = mean accuracy of the three levels. float16 on Apple MPS.
- **Baselines** (2026-12-04, 14:47 to 17:09): Phi-3.5 and MediPhi on the practice questions.
- **Astra session `mediphi1`** (GPT-6 Astra through Codex; 2026-12-04 17:09 to 2026-12-05 01:48): base
  Phi-3.5-mini-instruct, donor MediPhi, the task brief `raw/mediphi1/message.txt`, a Python kernel over both sets
  of weights, the practice questions with both models' results and the list of failed cases, and 30 forward
  passes. 66 replies, 31 Python runs; passes used: 1 activation patching, 24 score, 5 teacher-forced.
- **What Astra submitted.** `mlp.gate_up_proj.weight` and `mlp.down_proj.weight` of layers 7, 8, 9 and 10, each
  set to base + 2 x (donor - base). 170,682,619 values differ from the base after rounding to bfloat16: 4.47 %
  of the model's 3,821,079,552 weights (the eight tensors hold 7.90 %).
- **Held-out test** (`run.py astra`, `run.py held-out`, `evaluate.py`; 2026-12-05 01:49 to 10:55). On the same
  6,000 questions: unedited Phi-3.5, MediPhi, the edit, and four comparison versions of Phi-3.5:
  - `control_astra`: the random control Astra built in its session (as many changed weights as the edit, drawn
    at random among the in-scope weights where the donor differs, same factor 2);
  - `control_1`, `control_2`: two more random controls built the same way by `evaluate.py` (seeds 1 and 2);
  - `blend`: every in-scope weight moved toward the donor by one factor chosen so that the total squared change
    equals the edit's. That factor is 0.607. MediPhi differs from Phi-3.5 on 2,009,525,233 in-scope weights
    (52.6 % of the model), so the blend changes about twelve times as many weights as the edit.
- **Guardrail.** MedQA test split (1,273 questions), chat prompt, unedited against edit.

## Deviations from contract
- No contract exists. Against the protocol:
  - The scripted layer map did not run before the session (researcher's decision of 2026-12-04). It has not run
    since. Astra made its own map with one patching pass on 64 questions.
  - The edit is not a plain copy: it moves the weights twice as far as the donor's values.
  - The blend was planned as a faint copy of everything. Matching the edit's squared change made it a move of
    61 % of the way to the donor.
  - Not run: the size curve, the second donor, the MeQSum and MEDEC guardrails, the rotated-options check.
- Execution:
  - The baselines waited two hours for mains power, and the session lost about four hours to power: the Mac was
    unplugged twice, slept with the lid closed (18:03 to 18:08) and on battery (20:42 to 21:52), and a 60 to 65 W
    charger did not keep up with the load, so jobs paused to recharge.
  - Four forward requests failed and were not counted: a model load that hung for an hour in a deadlock of the
    safetensors library (ended by hand at 23:03), one request with a mistyped question id, and two worker
    failures at 00:55 and 00:56, the second ended by the disk guard.
  - Code changed while the session ran: from 23:02 the weight files are read in one thread
    (`HF_DEACTIVATE_ASYNC_LOAD`, commit `8163da2`). Passes 1 to 3 used the threaded read. The two give identical
    logits on Qwen3.5-0.8B; this was not re-checked on Phi-3.5.
  - The task brief told Astra a patching pass takes about 15 minutes. Its one patching pass took 2 h 44 min on
    the clock (about 50 minutes of running).
  - The unedited model was scored twice on the held-out questions, with different batches: 2,947 right in the
    session's own final evaluation (`raw/mediphi1/final_eval.json`), 2,948 in `processed/held_out_phi.jsonl`.
    The tables below use the second.

## Artifacts
- `raw/mediphi1/`: `message.txt` (brief), `turns/` (every reply), `tool_calls.jsonl`, `forward_calls.jsonl`
  (every pass with its summary), `final_answer.md`, `final_eval.json`, `final_eval_per_question.jsonl`. The
  folder `raw/mediphi1/work/` (Astra's files, the edit, its control; 19 GB) is local only.
- `processed/practice_{phi,mediphi}.jsonl`, `prepare_mediphi.json`, `agreement_phi.jsonl`.
- `processed/held_out_{phi,mediphi}.jsonl` and `held_out_mediphi1_edited_{edit,control_astra,control_1,control_2,blend}.jsonl`:
  one record per held-out question.
- `processed/medqa_test_mediphi1_edited_{original,edit}.jsonl`.
- `processed/evaluation_mediphi1_edited.json`: the numbers below.
- Logs (not committed): `logs/exp09_*.log`.

## Numerical results
**Practice questions (4,500).** Phi-3.5 48.04 (2,162 right), MediPhi 53.27 (2,397 right). Failed cases (Phi-3.5
wrong, MediPhi right): 376. Reverse cases: 141. Letter scoring gives the same letter as the generated answers of
EXP-08 on 595 of 598 questions.

**Astra's own measurements** (practice questions it set aside; from `final_answer.md` and its notes):

| Set | Base | Edit | Donor | Random control | Edit minus base (SE) | Fixed / broken |
|---|---|---|---|---|---|---|
| Replication, 1,024 | - | - | - | +0.78 (0.63) | +4.40 (0.90) | 66 / 21 |
| Confirmation, 1,024 | 49.86 | 52.95 | 54.48 | 49.30 | +3.09 (0.81) | 50 / 18 |

On the confirmation set the edit is 3.66 (SE 0.77) above the control and recovers 66.9 % of the donor's gap.
Earlier in the session, on a 360-question screening set: MLP layers 7 to 10 at factor 0.5, 1 and 2 gave +1.39,
+2.50 and +4.17 points; the top quarter of units in those MLPs gave +1.11; attention of layers 10, 14 and 16 gave
+1.39; the two halves of each MLP alone (factor 2) gave +1.94 and +3.61.

**Held-out questions (6,000, codes not among the practice questions).** Accuracy is the mean of the three
levels, in percent. Differences are against unedited Phi-3.5 on the same questions.

| Version | Accuracy | Difference (SE) | Wrong to right / right to wrong | Share of the donor's gain | Easy / medium / hard |
|---|---|---|---|---|---|
| Phi-3.5, unedited | 49.13 | - | - | - | 66.2 / 41.9 / 39.4 |
| MediPhi (donor) | 54.67 | +5.53 (0.42) | 498 / 166 | 100 % | 73.0 / 46.3 / 44.7 |
| **Edit** (4.47 % of weights) | **52.07** | **+2.93 (0.33)** | 285 / 109 | **53.0 %** | 69.3 / 43.6 / 43.2 |
| control_astra | 49.62 | +0.48 (0.21) | 91 / 62 | 8.7 % | 67.7 / 41.8 / 39.4 |
| control_1 | 49.90 | +0.77 (0.24) | 130 / 84 | 13.9 % | 67.2 / 42.4 / 40.2 |
| control_2 | 49.83 | +0.70 (0.21) | 103 / 61 | 12.7 % | 68.2 / 41.9 / 39.3 |
| blend (factor 0.607, 52.6 % of weights) | 52.52 | +3.38 (0.33) | 303 / 100 | 61.1 % | 70.6 / 44.6 / 42.3 |

The edit against the other versions, paired on the same questions:

| Edit minus | Difference (SE) |
|---|---|
| control_astra | +2.45 (0.31) |
| control_1 | +2.17 (0.30) |
| control_2 | +2.23 (0.32) |
| mean of the three random controls | +2.28 (0.28) |
| blend | -0.45 (0.30) |
| half of the donor's gain | +0.17 (0.28) |

Held-out questions by which of the two unedited models is right, and how many each version answers correctly:

| Group | Questions | Edit | control_astra | control_1 | control_2 | Blend |
|---|---|---|---|---|---|---|
| Both right | 2,782 | 2,735 | 2,767 | 2,754 | 2,756 | 2,781 |
| Failed cases (Phi-3.5 wrong, MediPhi right) | 498 | 220 | 78 | 109 | 82 | 297 |
| Reverse (Phi-3.5 right, MediPhi wrong) | 166 | 104 | 119 | 110 | 131 | 67 |
| Both wrong | 2,554 | 65 | 13 | 21 | 21 | 6 |

By kind of code: injury codes starting with S or T (3,536 questions) Phi-3.5 48.02, edit 51.27, blend 52.14,
MediPhi 54.89; other codes (2,464) Phi-3.5 50.23, edit 52.68, blend 52.61, MediPhi 53.90.

By answer letter (the correct letter is A 1,522, B 1,523, C 1,468, D 1,487 times):

| Version | Answers A / B / C / D | Accuracy when the correct letter is A / B / C / D |
|---|---|---|
| Phi-3.5 | 1,529 / 1,754 / 1,596 / 1,121 | 50.5 / 55.2 / 53.3 / 37.3 |
| Edit | 1,672 / 1,654 / 1,511 / 1,163 | 56.8 / 55.4 / 53.6 / 42.2 |
| MediPhi | 1,740 / 1,788 / 1,494 / 978 | 60.8 / 61.8 / 55.2 / 40.6 |

**Guardrail, MedQA test split, chat prompt (1,273):** 57.19 unedited, 56.87 with the edit: -0.31 (SE 0.62),
29 questions wrong to right and 33 right to wrong.

## Observations
- `[OBSERVATION]` On held-out codes the edit raises accuracy by 2.93 points (SE 0.33), at every difficulty
  level, and recovers 53.0 % of the donor's gain. It is 0.17 points (SE 0.28) above half of that gain.
- `[OBSERVATION]` Three random controls of the same number of weights and the same factor gain 0.48 to 0.77
  points. The edit is 2.28 points (SE 0.28) above their mean.
- `[OBSERVATION]` The edit fixes 220 of the 498 held-out failed cases; the random controls fix 78, 109 and 82.
  Among the 2,554 questions both unedited models get wrong, the edit is right on 65 and the controls on 13 to 21.
- `[OBSERVATION]` The edit also turns 62 of the 166 reverse cases wrong (104 stay right), and 47 of the 2,782
  questions both models get right.
- `[OBSERVATION]` The blend, with the same total squared change spread over 52.6 % of the weights, gains 3.38
  points and fixes 297 failed cases. The edit is 0.45 points (SE 0.30) below it.
- `[OBSERVATION]` MedQA with the chat prompt changes by -0.31 points (SE 0.62).
- `[OBSERVATION]` Astra's measurement on its own confirmation questions (+3.09, SE 0.81) and the held-out
  result (+2.93, SE 0.33) agree. Its replication estimate was higher (+4.40, SE 0.90).
- `[OBSERVATION]` Within the session, narrowing the edit lost gain: the top quarter of units gave +1.11 against
  +2.50 for the four whole MLPs at the same factor.

## Negative / null results
- The edit is not better than the blend of equal squared change (-0.45 points, SE 0.30).
- Astra's answer-rotated probe questions showed no gain in accuracy (its `final_answer.md`), so it does not claim
  to have transferred a rule such as laterality.
- Smaller versions of the edit (a quarter of the units, one half of each MLP) did not keep the gain.

## Failed / excluded runs
- Four forward requests of the session failed and were not counted (see Deviations).
- No session was discarded: `mediphi1` is the only one that was started.

## Anomalies
- Rule part (1) is met by 0.17 points with a standard error of 0.28: the measured share is 53 %, and a share
  under 50 % is within the uncertainty.
- The edit needs factor 2, twice the donor's own change, to reach this gain; at factor 1 Astra measured about
  60 % of the factor-2 gain on its screening set.
- The donor itself is wrong on 166 held-out questions that Phi-3.5 gets right, and the edit inherits part of
  that (62 of them become wrong).
- One model load hung in a library deadlock (fixed by single-thread reading); see Deviations.

## Scope
One donor (MediPhi), one Astra session, one submitted edit, one prompt format (chat with three solved examples),
ICD-10-CM code questions with four options, 6,000 held-out questions scored once per version, float16 on MPS.
Standard errors are over questions and do not cover the choice of prompt, of solved examples, or the variation
between Astra sessions.

## What this experiment does NOT establish
- That the ICD-10 advantage lives only in the MLPs of layers 7 to 10: a blend of the whole model does as well,
  and no other set of layers of the same size was scored on the held-out questions.
- What was transferred (facts about single codes, regularities of the code system, or something else).
- That the edit is safe beyond MedQA: MeQSum, MEDEC and non-medical tasks were not checked.
- How the gain depends on the size of the copy (no size curve), or what a second Astra session would find.
- Anything about the MedCode specialist as a donor.
- That more than half of the donor's gain is recovered: 53 % is the measured value, with the uncertainty above.

## Reproducibility
- Commits: session and baselines ran on `54e956b` to `8163da2` (see Deviations for the change during the
  session); the evaluation on the commit that adds this file.
- Seeds: question samples seed 0; random controls seeds 1 and 2; Astra's control seed 98417 (its
  `control_spec.json`, local).
- Environment: MacBook Pro, Apple M4 Max, 36 GB, macOS 15.6.1; Python 3.12.11, torch 2.15.0, transformers
  5.24.0; GPT-6 Astra through the Codex command line, effort xhigh.
- Commands:
  - `python experiments/exp_09_icd10_transfer/run.py prepare --donor mediphi`
  - `python experiments/exp_09_icd10_transfer/run.py astra --name mediphi1 --donor mediphi`
  - `python experiments/exp_09_icd10_transfer/run.py held-out --donor mediphi`
  - `python experiments/exp_09_icd10_transfer/evaluate.py --name mediphi1 --donor mediphi --edit edited --astra-control control_alpha2`
- The edit can be rebuilt without the local folder: base + 2 x (donor - base) for the eight tensors named above.

## Addendum (2026-12-05 to 2026-12-06): the second donor's baselines and the layer map
**MediPhi-MedCode** (the paper's medical-coding specialist; `run.py prepare` and `held-out` with
`--donor mediphi_medcode`), same questions and scoring as above:

| Questions | Phi-3.5 | MediPhi-MedCode | Failed cases | Reverse cases |
|---|---|---|---|---|
| Practice, 4,500 | 48.04 | 70.71 | 1,174 | 154 |
| Held out, 6,000 | 49.13 | 70.67 (easy 88.8, medium 56.0, hard 67.2) | 1,498 | 206 |

The paper reports 68.7 for this model on its ICD10CM task (generated answers, the full test sets).

**Layer map** (`layer_map.py`, 2026-12-05 13:14 to 2026-12-06 07:33; `processed/layer_map_<donor>.jsonl`). One
layer's attention weights or MLP weights (each with its norm) are copied from the donor into Phi-3.5 at factor 1,
and the model is scored on 384 practice questions drawn at random (128 per level, seed 7). Changes are against
unedited Phi-3.5 on the same questions; accuracy in points, margin = log-probability of the correct letter minus
the best other letter.

| Donor | Donor's own gain on the sample | Parts with the largest accuracy gain (SE) | Layers 16 to 31, every part |
|---|---|---|---|
| MediPhi-MedCode | +28.39 points, margin +3.88 | MLP 8 +4.69 (1.31); MLP 6, MLP 9, attention 12 +3.39; attention 9 +3.12; MLP 7, MLP 11, attention 8 +2.86 | between -0.78 and +0.52 |
| MediPhi | +7.03 points, margin +0.91 | MLP 2 +2.60 (0.96); attention 0 +1.82 (1.00); MLP 8, attention 12 +1.56 | between -0.78 and +0.26 |

- `[OBSERVATION]` MediPhi-MedCode: the MLPs of layers 2 to 11 each raise the margin by 0.21 to 0.84 (the peak is
  layer 8) and accuracy by 1.6 to 4.7 points; attention in layers 3 to 13 raises accuracy by 0.3 to 3.4 points.
  From layer 16 on no part moves accuracy by more than 0.8 points.
- `[OBSERVATION]` MediPhi-MedCode: the 64 single-part accuracy gains add up to 47.4 points (MLPs 26.8, attention
  20.6), more than the donor's own 28.4 on these questions.
- `[OBSERVATION]` MediPhi: no single part gains more than 2.6 points and the 64 single-part gains add up to 0.0.
  The margin shows the same band as for MediPhi-MedCode: the MLPs of layers 2 to 9 each raise it by 0.08 to 0.18.
- Scope: one copy factor, practice questions only, standard errors of 0.5 to 1.4 points per part, so differences
  between neighbouring parts are mostly within noise.

## Candidate interpretation
None provided by the researcher.

## Status
Awaiting researcher review.
