---
type: experiment
id: EXP-09
status: partial-awaiting-review
tags: [experiment, astra, weight-transfer, icd10, mediphi]
---

# EXP-09 - Astra copies weights from MediPhi into Phi-3.5 to fix failed ICD-10 questions

## Question
On ICD-10 code questions the medical models answer about 6 points more often correctly than Phi-3.5, in the chat
format ([[EXP-08 CLUE+ open tasks]]). Can Astra find a small part of MediPhi's weights that, copied into Phi-3.5
with no training, moves that advantage?

Filippos Bellos, relayed by the researcher on 2026-12-02: "I think we can move on to the next step and give the
models to astra and especially the failed cases."

## Design
The full design, with every decision and who made it, is in `.plans/icd10-weight-transfer-protocol.md`. In short:
- `[DECISION]` Astra copies weights to fix the failed cases; ICD-10 questions only; Astra starts without a
  scripted map of the layers (researcher, 2026-12-04).
- `[DECISION]` Donors: MediPhi first, then the medical-coding specialist MediPhi-MedCode (researcher, 2026-12-02).
- `[DECISION]` The failed cases (questions Phi-3.5 gets wrong and the donor right) guide the search. Success is
  judged on fresh questions whose codes Astra never saw.
- `[DECISION]` Success: the copy recovers at least half of the donor's gain on the held-out questions and is
  clearly above a random copy of the same size.
- Questions: MedConceptsQA ICD10CM, three difficulty levels. Practice (shown to Astra): 4,500. Held out: 6,000.
  A hash of the code decides the side, so no code is on both (`wsp/icd10.py`).
- Scoring: the chat prompt of EXP-08 with three solved examples; one forward pass; the letter among A to D with
  the highest next-token probability. Checked against EXP-08: the prompt is identical for 150 of 150 questions.
- Astra's lab: the one of EXP-05c (`wsp/lab.py`), now also for ICD-10 questions: 30 test runs of three kinds
  (score, teacher-forced read, activation patching), a Python kernel over both sets of weights, and the practice
  questions with both models' results and the list of failed cases.

## How to run
```
python experiments/exp_09_icd10_transfer/run.py prepare --donor mediphi
python experiments/exp_09_icd10_transfer/run.py astra --name mediphi1 --donor mediphi
python experiments/exp_09_icd10_transfer/run.py held-out --donor mediphi
```

## Results of the first session (2026-12-05, awaiting researcher review)
Full record: `experiments/exp_09_icd10_transfer/RESULTS.md`. Astra's own account:
`experiments/exp_09_icd10_transfer/raw/mediphi1/final_answer.md`.

**What Astra submitted** (session `mediphi1`, donor MediPhi, 30 forward passes): the MLP weights of layers 7 to
10, each set to base + 2 x (donor - base). 4.47 % of the model's weights change.

**Held-out test**: 6,000 ICD-10 questions on codes Astra never saw; accuracy in percent, mean of three levels.

| Version of Phi-3.5 | Accuracy | Change (SE) | Share of MediPhi's gain | Failed cases fixed, of 498 |
|---|---|---|---|---|
| Unedited | 49.13 | - | - | - |
| Astra's edit | 52.07 | +2.93 (0.33) | 53.0 % | 220 |
| Random control (Astra's) | 49.62 | +0.48 (0.21) | 8.7 % | 78 |
| Random control 1 | 49.90 | +0.77 (0.24) | 13.9 % | 109 |
| Random control 2 | 49.83 | +0.70 (0.21) | 12.7 % | 82 |
| Blend of all weights, same squared change | 52.52 | +3.38 (0.33) | 61.1 % | 297 |
| MediPhi itself | 54.67 | +5.53 (0.42) | 100 % | 498 |

- `[OBSERVATION]` Rule part 1 (at least half of the donor's gain): 53.0 %, which is 0.17 points (SE 0.28) above
  half.
- `[OBSERVATION]` Rule part 2 (above random controls of the same size): the edit is 2.28 points (SE 0.28) above
  the mean of the three controls.
- `[OBSERVATION]` Rule part 3 (MedQA, chat prompt, not worse): 57.19 to 56.87, -0.31 (SE 0.62).
- `[OBSERVATION]` The blend moves every weight 61 % of the way to MediPhi (52.6 % of the weights change) and
  gains 3.38 points; the edit is 0.45 (SE 0.30) below it.
- `[OBSERVATION]` Astra's own confirmation set gave +3.09 (SE 0.81) for the edit and -0.57 for its control.
- `[OBSERVATION]` In the session, narrowing the edit to a quarter of the units lost most of the gain.
- `[HYPOTHESIS]` (Claude, not reviewed) The ICD-10 advantage is spread over many weights: a chosen 4.5 % carries
  about half of it and beats a random 4.5 % fourfold, but a diffuse move of equal size does as well.

## Second donor and layer map (2026-12-05 to 2026-12-06)
- `[OBSERVATION]` MediPhi-MedCode, the paper's medical-coding specialist, scores 70.67 on the 6,000 held-out
  questions against 49.13 for Phi-3.5: a lead of 21.5 points with 1,498 failed cases (MediPhi: 5.5 points, 498).
- `[OBSERVATION]` Layer map, one layer's attention or MLP weights copied at a time, 384 practice questions. For
  MediPhi-MedCode the gain sits in layers 2 to 13: the MLPs of layers 2 to 11 gain 1.6 to 4.7 points each (peak
  layer 8), attention of layers 3 to 13 up to 3.4, and nothing from layer 16 on. For MediPhi no single part gives
  a gain above noise; the margin shows the same band of early MLPs.

## What has not run
The Astra session with MediPhi-MedCode, the size curve, the MeQSum and MEDEC guardrails, the check with rotated
answer options. A second Astra session with MediPhi would show how much sessions differ.

## How the run went
- 2026-12-04 12:43 to 2026-12-05 10:55. Between 2026-12-02 and 2026-12-04 nothing ran: the protocol was written
  and the work stopped at a question to the researcher instead of starting.
- About six hours were lost to power (on battery, unplugged twice, lid closed, a 60 to 65 W charger) and one
  hour to a model load that hung in a library deadlock, since fixed (`wsp/models.py`).
- No formal experiment contract was written; the protocol is the working specification.

## Links
[[EXP-08 CLUE+ open tasks]] - [[EXP-05 Medical circuit discovery and transfer]] - [[Corbeil et al. 2025 - MediPhi]]
