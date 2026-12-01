---
type: experiment
id: EXP-08
status: built-not-run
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

## Status (2026-12-01)
- Built and smoke-tested on six examples per task with Phi-3.5: prompts, generation, parsing and resume work.
  The BERTScore step failed in the smoke test (no room on disk for the SciBERT download, and a length-limit bug
  with current tokenizers, since worked around); it has not run yet.
- **No scores yet.** The full runs have not started: the Mac was on battery and had 25 GB of swap and 5 GB of free
  disk; loading one model pushed the free disk space to 0.3 GB. The runner now refuses to start with less than
  12 GB free and pauses while on battery.

## Links
[[EXP-04 MedQA baseline - Phi-3.5 vs MediPhi]] - [[Corbeil et al. 2025 - MediPhi]]
