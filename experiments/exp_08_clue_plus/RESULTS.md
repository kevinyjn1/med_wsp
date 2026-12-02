# EXP-08 Results - Three open CLUE+ tasks on Phi-3.5, MediPhi and MediPhi-Instruct

## Experiment
The researcher's request of 2026-11-30: "run the CLUE+ tasks on phi and mediphi". CLUE+ is the 12-task clinical
benchmark of the MediPhi paper (Corbeil et al. 2025, arXiv:2505.10717). No formal experiment contract was written.
The working specification is `vault/experiments/EXP-08 CLUE+ open tasks.md` and the docstrings of
`wsp/clue_plus.py` and `run.py`. Which three tasks to run first was agreed with the researcher on 2026-12-01
("Yes, run them"); every protocol detail the papers leave open is Claude's provisional choice and is listed under
"Deviations".

## Run status
COMPLETE for the three planned tasks (MEDEC, MedConceptsQA ICD10CM, MeQSum) and three models. The other nine
CLUE+ tasks were not run.

## What actually ran
- Models: `microsoft/Phi-3.5-mini-instruct`, `microsoft/MediPhi`, `microsoft/MediPhi-Instruct`; float16 on Apple
  MPS; no weights changed. Prompts in the chat template of the tokenizer of Phi-3.5, greedy decoding, generation
  stops at the end-of-turn token.
- **MEDEC** (Ben Abacha et al. 2024): 597 clinical texts, the public MS part of the test set (311 with one
  medical error, 286 without). System prompt transcribed from the MediPhi paper, appendix A.8.5; the user message
  is the text with one numbered sentence per line. No further examples as chat turns. At most 8 new tokens. The
  answer is the first integer in the output; score = share of texts where it equals the erroneous sentence's ID,
  or -1 for a text without error.
- **ICD10CM** (MedConceptsQA, Shoham and Rappoport 2024): 1,000 questions sampled per difficulty level (easy,
  medium, hard; seed 0) from the test split of `ofir408/MedConceptsQA`. Three solved examples from the level's dev
  split as chat turns, no system prompt, the instruction line of MedConceptsQA. At most 4 new tokens. The answer
  is a letter A to D standing alone at the start of the output; score = accuracy averaged over the three levels.
- **MeQSum** (Ben Abacha and Demner-Fushman 2019): the protocol of CLUE's `eval/eval_meqsum.py`: 1,000 pairs
  shuffled with seed 1, the first three are solved examples given as chat turns, the other 997 are scored. CLUE's
  system prompt and user format. At most 512 new tokens. Score = mean of ROUGE-1, ROUGE-2, ROUGE-L (F-measure,
  no stemming) and BERTScore F1 (`lang="en-sci"`, SciBERT), averaged over the examples.
- Every medical model is compared with Phi-3.5 on the same examples: difference of the scores, the standard
  error of that paired difference, and for the two right-or-wrong tasks the number of examples that change sides
  with an exact two-sided sign test.
- Ran on 2026-12-01: Phi-3.5 17:34 to 18:31, MediPhi 18:31 to 19:36, MediPhi-Instruct 19:36 to 20:26. Final
  scoring 20:27.

## Deviations from contract
- No contract exists.
- From the paper's protocol (its Table 9 and appendix A.8), and choices where the papers are silent:
  - MEDEC: only the MS part of the test set is public. The paper's test set has 925 texts (597 MS and 328 UW).
  - MEDEC: the paper's Table 9 lists "2 few-shots". They were taken to be the two worked examples inside the
    system prompt; no examples were given as chat turns. ASSUMPTION.
  - MEDEC: the line breaks of the system prompt are ours (the PDF prints it as one block).
  - ICD10CM: 1,000 sampled questions per level instead of the full test sets. The paper prints no prompt for this
    task; the instruction line is the one MedConceptsQA uses. ASSUMPTION.
  - MeQSum: greedy decoding. CLUE's code samples.
- From the plan of 2026-12-01:
  - Two starts were ended by the disk guard after about 20 seconds, during the loading of the first model
    (17:25 and 17:31). No answer had been written. The model loader was then changed to load the weights tensor
    by tensor onto the device (`models.load_model`, commit `8e989e2`); the three models were run with that
    loader.
  - A six-example smoke test of the same day used the earlier loader; its files were deleted and are not part of
    these results.
  - The per-example tables, the paired comparisons and the summary were produced after the runs with
    `run.py --score-only` (the scores are identical to those the runs printed).

## Artifacts
- `processed/<task>_<model>.jsonl` - one line per example: id, gold answer or reference, raw output, number of
  new tokens (9 files).
- `processed/<task>_per_example.csv` - one line per example with every model's output, parsed answer and score
  (MeQSum: the four metrics).
- `processed/summary.json` - the numbers below.
- Logs (not committed): `logs/exp08_run.log`, `logs/exp08_run2.log`.
- Downloaded data (not committed): `cache/` (MeQSum spreadsheet, MEDEC-MS test file).
- Licences of the data the committed files and the public viewer quote from (checked 2026-12-01): MEDEC CC BY
  4.0, MeQSum CC BY 4.0, MedConceptsQA Apache-2.0. The committed files hold MeQSum's reference questions and the
  models' outputs; the viewer also shows the erroneous MEDEC sentences and the ICD10CM questions.
- Viewer dataset `exp08_clue_plus` (`python -m wsp.viz_export exp08`), screenshots
  `vault/attachments/viz_exp08_scores.jpg`, `viz_exp08_lead.jpg`, `viz_exp08_icd_questions.jpg`.

## Numerical results
Scores from 0 to 100, standard error in brackets. "Paper" = Corbeil et al. 2025, Tables 11 and 12.

| Task | n | Phi-3.5 | Paper | MediPhi | Paper | MediPhi-Instruct | Paper |
|---|---|---|---|---|---|---|---|
| MEDEC | 597 | 16.92 (1.54) | 14.8 | 15.41 (1.48) | 29.1 | 27.47 (1.83) | 34.4 |
| ICD10CM | 3,000 | 49.40 (0.88) | 49.3 | 55.57 (0.87) | 55.5 | 55.67 (0.88) | 54.9 |
| MeQSum | 997 | 39.03 (0.43) | 36.7 | 40.51 (0.45) | 37.9 | 45.56 (0.55) | 42.8 |

Each medical model minus Phi-3.5 on the same examples (points):

| Task | Model | Difference (SE) | Paper | Right where Phi-3.5 is wrong / wrong where it is right | Sign test p |
|---|---|---|---|---|---|
| MEDEC | MediPhi | -1.51 (0.90) | +14.3 | 10 / 19 | 0.14 |
| MEDEC | MediPhi-Instruct | +10.55 (1.54) | +19.6 | 77 / 14 | 1.0e-11 |
| ICD10CM | MediPhi | +6.17 (0.61) | +6.2 | 263 / 78 | 1.4e-24 |
| ICD10CM | MediPhi-Instruct | +6.27 (0.68) | +5.6 | 309 / 121 | 4.8e-20 |
| MeQSum | MediPhi | +1.48 (0.26) | +1.2 | - | - |
| MeQSum | MediPhi-Instruct | +6.53 (0.41) | +6.1 | - | - |

MEDEC in detail (597 texts: 311 with an error, 286 without):

| Model | Right | Answers "-1" (no error) | Right on texts with an error | Right on texts without | Off by one sentence, texts with an error | Unparsed |
|---|---|---|---|---|---|---|
| Phi-3.5 | 101 | 4 | 99 of 311 (31.83 %) | 2 of 286 (0.70 %) | 73 | 0 |
| MediPhi | 92 | 13 | 87 of 311 (27.97 %) | 5 of 286 (1.75 %) | 67 | 0 |
| MediPhi-Instruct | 164 | 1 | 164 of 311 (52.73 %) | 0 of 286 (0.00 %) | 36 | 0 |

MEDEC by error type, texts answered correctly (Phi-3.5 / MediPhi / MediPhi-Instruct): diagnosis (116 texts)
39 / 37 / 75; management (97) 20 / 14 / 34; treatment (51) 19 / 15 / 26; pharmacotherapy (36) 15 / 13 / 21;
causal organism (11) 6 / 8 / 8. Phi-3.5 and MediPhi give the same answer on 437 of the 597 texts.

ICD10CM by difficulty level (1,000 questions each, accuracy in %):

| Model | Easy | Medium | Hard | Right of 3,000 | Unparsed |
|---|---|---|---|---|---|
| Phi-3.5 | 67.8 | 39.3 | 41.1 | 1,482 | 2 |
| MediPhi | 74.4 | 43.8 | 48.5 | 1,667 | 0 |
| MediPhi-Instruct | 73.1 | 45.1 | 48.8 | 1,670 | 1 |

All three models are right on 1,333 questions and wrong on 1,126. Phi-3.5 is wrong and at least one medical
model right on 392; both medical models are right on 180 of those.

MeQSum, the four metrics (mean over 997 questions, x 100):

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | Mean new tokens | Answers that reached 512 tokens |
|---|---|---|---|---|---|---|
| Phi-3.5 | 35.92 | 15.99 | 31.48 | 72.70 | 35.2 | 1 |
| MediPhi | 37.77 | 17.02 | 33.41 | 73.83 | 33.4 | 6 |
| MediPhi-Instruct | 43.39 | 21.82 | 39.47 | 77.55 | 18.5 | 0 |

Check of the changed model loader (`experiments/exp_04_medqa_baseline/recheck.py`, 2026-12-01 20:27): Phi-3.5
scored again on the 1,272 MedQA dev questions with the plain-text prompt gives records identical to the stored
ones of EXP-04 in all 1,272 cases (largest log-probability difference 0.0).

## Observations
- `[OBSERVATION]` ICD10CM: our scores are within 0.1 points of the paper's for Phi-3.5 and MediPhi and 0.8 points
  (0.9 standard errors) above it for MediPhi-Instruct. Both medical models are ahead of Phi-3.5 by about 6 points
  (9 to 10 standard errors of the paired difference), at every difficulty level.
- `[OBSERVATION]` MeQSum: our three scores are 2.3, 2.6 and 2.8 points above the paper's. The differences between
  the models (+1.48 and +6.53) are within 0.3 and 0.4 points of the paper's (+1.2 and +6.1).
- `[OBSERVATION]` MEDEC: Phi-3.5 is 2.1 points (1.4 standard errors) above the paper's score. MediPhi is 13.7
  points and MediPhi-Instruct 6.9 points below the paper's. MediPhi-Instruct is ahead of Phi-3.5 by 10.55 points
  (SE 1.54); MediPhi is not ahead (-1.51, SE 0.90).
- `[OBSERVATION]` MEDEC: all three models answer "-1" in at most 13 of 597 texts, although 286 contain no error.
  All of MediPhi-Instruct's 164 correct answers are on texts with an error.
- `[OBSERVATION]` Unlike the MedQA result of EXP-04 (medical models ahead only with a plain-text prompt), the
  leads on ICD10CM and MeQSum, and MediPhi-Instruct's lead on MEDEC, are measured in the chat format.

## Negative / null results
- MediPhi shows no lead over Phi-3.5 on MEDEC (-1.51 points, SE 0.90, sign test p = 0.14), where the paper
  reports +14.3.
- No model recognizes texts without an error (0 to 5 of 286).

## Failed / excluded runs
- Two starts ended by the disk guard during model loading (17:25, 17:31); no output.
- The six-example smoke test (earlier loader) is excluded; its files were deleted.

## Anomalies
- The MEDEC scores of MediPhi and MediPhi-Instruct do not match the paper's, while Phi-3.5's does within 1.4
  standard errors. Known differences from the paper's setup: the missing UW part of the test set (328 of 925
  texts), and the reading of "2 few-shots" (see Deviations). Which of them, if any, accounts for the gap was not
  tested.
- MeQSum: a near-constant offset of 2.3 to 2.8 points above the paper for all three models. Known difference:
  greedy decoding here, sampling in CLUE's code. Not tested.
- ICD10CM: 2 answers of Phi-3.5 and 1 of MediPhi-Instruct do not start with a letter A to D and count as wrong.
- MeQSum: 1 answer of Phi-3.5 and 6 of MediPhi ran to the 512-token limit.

## Scope
Three of the 12 CLUE+ tasks; one run per model and task (greedy decoding, so a repeat gives the same answers on
the same software); float16 on MPS; MEDEC on the public MS texts only; ICD10CM on a sample of 1,000 questions
per level with seed 0; standard errors are over examples and do not cover the choice of prompt or few-shot
examples.

## What this experiment does NOT establish
- The CLUE+ average of any model, or anything about the nine tasks that were not run.
- That the paper's MEDEC numbers are wrong or right: the test set and possibly the few-shot setup differ.
- Why the medical models are ahead on ICD10CM and MeQSum (knowledge, format, or something else), or where in the
  weights that difference sits.
- That the leads would hold under another prompt, another number of solved examples, or sampling.

## Reproducibility
- Commit: the runs used the code of `8e989e2`; the scoring code and this file are in the commit that adds this
  file.
- Config: defaults of `run.py` (`--icd-sample 1000`, seed 0 in `clue_plus.icd10cm_examples`; MeQSum shuffle seed
  1); `SETTINGS` in `run.py` (new tokens and batch size per task).
- Seeds: decoding is greedy; the only random choices are the two seeded samples above.
- Environment: MacBook Pro, Apple M4 Max, 36 GB, macOS 15.6.1; Python 3.12.11, torch 2.15.0, transformers
  5.24.0, tokenizers 0.23.3, datasets 5.2.0, rouge-score 0.1.2, bert-score 0.3.13 (SciBERT), scipy 1.18.1.
- Commands:
  - `python experiments/exp_08_clue_plus/run.py --models phi --tasks medec icd10cm meqsum`
  - `scripts/run_until_done.sh 4 python -u experiments/exp_08_clue_plus/run.py --models mediphi mediphi_instruct --tasks medec icd10cm meqsum`
  - `python experiments/exp_08_clue_plus/run.py --score-only`
  - `python experiments/exp_04_medqa_baseline/recheck.py --model phi --split dev --style bare`

## Candidate interpretation
None provided by the researcher.

## Status
Awaiting researcher review.
