---
type: experiment
id: EXP-08
status: complete-awaiting-review
tags: [experiment, clue-plus, mediphi, clinical-tasks]
---

# EXP-08 - The open CLUE+ tasks on Phi-3.5, MediPhi and MediPhi-Instruct

## Question
The MediPhi paper's headline result is not MedQA but CLUE+, a benchmark of 12 clinical tasks (average 36.5 for
Phi-3.5, 39.3 for MediPhi, 43.4 for MediPhi-Instruct; [[Corbeil et al. 2025 - MediPhi]]). On MedQA the medical
models only lead with a plain-text prompt ([[EXP-04 MedQA baseline - Phi-3.5 vs MediPhi]]). Do the CLUE+ gains
reproduce here, in the models' normal chat format? Asked for by the researcher on 2026-11-30.

## The 12 tasks and what can be run
| Task | Input -> output | Paper: Phi-3.5 / MediPhi / MediPhi-Instruct | Data |
|---|---|---|---|
| MedNLI | two clinical sentences -> entails, contradicts or neutral | 66.6 / 66.9 / 71.0 | PhysioNet credentials |
| Problem list summary | progress note -> list of problems | 28.4 / 28.8 / 26.0 | PhysioNet credentials |
| MeQSum | consumer health question -> one short question | 36.7 / 37.9 / 42.8 | open |
| LongHealth | long patient records + multiple-choice question -> option | 45.9 / 45.7 / 45.0 | open, but about 6,000 prompts of 8,000 tokens per model |
| MeDiSumQA | discharge letter + questions -> answers | 25.9 / 26.1 / 29.1 | PhysioNet credentials |
| MeDiSumCode | discharge letter -> ICD-10 codes | 41.1 / 41.7 / 37.2 | PhysioNet credentials |
| MEDIQA-RRS QA | radiology findings + questions -> answers | 41.2 / 44.5 / 61.6 | the authors' question set is not released |
| MedicationQA | question about a medication -> short answer | 11.2 / 11.3 / 19.3 | original data open; the authors' cleaned 485 pairs are not released |
| MEDEC | clinical text -> ID of the sentence with a medical error, or -1 | 14.8 / 29.1 / 34.4 | public part open (597 texts) |
| ACI-Bench | doctor-patient dialogue -> clinical note in five sections | 42.3 / 44.3 / 43.5 | open, slow |
| SDoH | clinical note -> social-history entities | 35.1 / 39.7 / 56.7 | data use agreement |
| MedConceptsQA ICD10CM | code + four descriptions -> the right one | 49.3 / 55.5 / 54.9 | open |

## Design
`experiments/exp_08_clue_plus/run.py`, tasks in `wsp/clue_plus.py`. First three tasks: MEDEC, ICD10CM, MeQSum.
- Chat format: system prompt, few-shot examples as user and assistant turns, greedy decoding.
- MeQSum: CLUE's own protocol (`eval/eval_meqsum.py` of github.com/TIO-IKIM/CLUE): shuffle with seed 1, first three
  pairs are the shots, 997 scored; score = mean of ROUGE-1, ROUGE-2, ROUGE-L and BERTScore F1 (SciBERT).
- MEDEC: the paper's system prompt (appendix A.8.5), which contains two worked examples; score = sentence-ID
  accuracy on the 597 public MS test texts.
- ICD10CM: 1,000 sampled questions per difficulty level (seed 0), three shots from the dev split; score = mean
  accuracy over the three levels.
- Choices of ours where the papers are silent are marked ASSUMPTION in the code (the ICD10CM instruction line;
  greedy decoding for MeQSum, where CLUE's code samples; MEDEC's two shots taken to be the two examples inside
  the system prompt).

## Results (2026-12-01, awaiting researcher review)
Full record: `experiments/exp_08_clue_plus/RESULTS.md`. Scores from 0 to 100, the paper's score in brackets.

| Task | Phi-3.5 | MediPhi | MediPhi-Instruct |
|---|---|---|---|
| MEDEC (597 texts) | 16.92 (14.8) | 15.41 (29.1) | 27.47 (34.4) |
| ICD10CM (3,000 questions) | 49.40 (49.3) | 55.57 (55.5) | 55.67 (54.9) |
| MeQSum (997 questions) | 39.03 (36.7) | 40.51 (37.9) | 45.56 (42.8) |

Lead over Phi-3.5 on the same examples, in points with its standard error (paper's lead in brackets):

| Task | MediPhi | MediPhi-Instruct |
|---|---|---|
| MEDEC | -1.51, SE 0.90 (+14.3) | +10.55, SE 1.54 (+19.6) |
| ICD10CM | +6.17, SE 0.61 (+6.2) | +6.27, SE 0.68 (+5.6) |
| MeQSum | +1.48, SE 0.26 (+1.2) | +6.53, SE 0.41 (+6.1) |

- `[OBSERVATION]` ICD10CM reproduces the paper (within 0.1 points for Phi-3.5 and MediPhi), and both medical
  models lead Phi-3.5 by about 6 points in the chat format, at every difficulty level.
- `[OBSERVATION]` MeQSum: our three scores are 2.3 to 2.8 points above the paper's; the differences between the
  models match the paper's within 0.4 points.
- `[OBSERVATION]` MEDEC: MediPhi-Instruct leads Phi-3.5 by 10.55 points, MediPhi does not lead; both medical
  models score below the paper. All three models answer "no error" in at most 13 of 597 texts, although 286
  contain none.
- Open points: the MEDEC gap to the paper (the missing UW part of the test set, and whether the paper's "2
  few-shots" are chat turns, are untested); the constant MeQSum offset (greedy decoding here, sampling in CLUE's
  code, untested).
- `[HYPOTHESIS]` (Claude, not reviewed) ICD10CM is a candidate target for the locate-and-transfer work in place
  of MedQA: the lead exists in the chat format, reproduces, and the answer is one letter.

Viewer: dataset `exp08_clue_plus` ([[Visualization index]]).

## How it ran
- 2026-12-01, 17:34 to 20:26 on the Mac, one model after the other.
- Two starts before that were ended by the new disk guard: loading a model the usual way (on the CPU, then moved
  to the GPU) took more than 15 GB of memory and grew swap by up to 9 GB in 20 seconds. `models.load_model` now
  loads tensor by tensor onto the device; a re-score of Phi-3.5 on the MedQA dev split reproduces all 1,272
  stored records of EXP-04 exactly.

## Links
[[EXP-04 MedQA baseline - Phi-3.5 vs MediPhi]] - [[Corbeil et al. 2025 - MediPhi]]
