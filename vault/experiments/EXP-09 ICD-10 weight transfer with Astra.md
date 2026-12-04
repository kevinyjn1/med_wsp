---
type: experiment
id: EXP-09
status: prepared-not-run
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

## Status (2026-12-04)
- Built and tested (44 tests pass). No formal experiment contract was written; the protocol is the working
  specification.
- **No result yet.** The first step (both models on the practice questions) started at 12:43 and is waiting for
  mains power: the Mac was on battery at 67 %.
- Between 2026-12-02 and 2026-12-04 nothing ran: the protocol was written on 2026-12-02 and the work stopped at
  a question to the researcher instead of starting.

## Links
[[EXP-08 CLUE+ open tasks]] - [[EXP-05 Medical circuit discovery and transfer]] - [[Corbeil et al. 2025 - MediPhi]]
