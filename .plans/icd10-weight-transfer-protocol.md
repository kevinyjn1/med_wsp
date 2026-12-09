# Moving ICD-10 knowledge into Phi-3.5 by copying weights - research protocol

- Date: 2026-12-02 (interview on 2026-12-01 and 2026-12-02).
- Interviewed: the researcher. One instruction from Filippos Bellos was relayed by the researcher and is quoted.
- Status: agreed with the researcher for the first Astra session (three answers of 2026-12-04, see the decision
  log). Steps 1 to 3, 5 and 6 ran for the donor MediPhi on 2026-12-04 and 2026-12-05 as EXP-09
  (`experiments/exp_09_icd10_transfer/RESULTS.md`). Step 4 (the layer map) ran for both donors on 2026-12-05
  and 2026-12-06, with the baselines of MedCode. Still to run: step 7 (size curve) and the Astra session of
  step 8 (MedCode).
  Not yet shown to Filippos.
- Marks: `[DECISION]` the researcher (or Filippos, where named) chose it. `[ASSUMPTION]` a default nobody chose;
  it is Claude's judgement. `[HYPOTHESIS]` an expectation, not a fact. `[OPEN]` still to be decided.

## Research question
Can a small part of a medical model's weights, copied into Phi-3.5 with no training, give Phi-3.5 the medical
model's advantage on ICD-10 code questions?

Terms:
- **Weights**: the numbers inside a model. Phi-3.5 and the medical models are the same network (3.8 billion
  weights in 32 layers) with different numbers.
- **Donor**: the medical model the weights are copied from.
- **ICD-10 code question**: "What is the description of the medical code S72.24?" with four descriptions to
  choose from (benchmark MedConceptsQA, part of CLUE+).
- **The gain**: the donor's accuracy minus Phi-3.5's on the same questions.
- **Astra**: GPT-6 Astra, the model that inspects and edits the weights, driven through Codex.

`[DECISION]` The aim is the strong result: a small part carries the knowledge. The map of where the knowledge
sits is reported whether or not the copy works.

## What is already known
- On 3,000 ICD-10 questions in the chat format, Phi-3.5 scores 49.40, MediPhi 55.57 and MediPhi-Instruct 55.67.
  MediPhi is right on 263 questions Phi-3.5 misses and wrong on 78 it gets (+6.17 points, standard error 0.61).
  The paper's numbers match (49.3 / 55.5 / 54.9). Source: `experiments/exp_08_clue_plus/RESULTS.md`.
- The paper reports 68.7 for its medical-coding specialist, "MedCode": a 19-point gain. MedCode was trained on
  code lists (ICD-9, ICD-10, ATC) and is one of the five specialists blended into MediPhi. It is public as
  `microsoft/MediPhi-MedCode` (checked 2026-12-01). We have not downloaded or measured it. The paper also shows
  it is weaker than MediPhi on other tasks (CLUE+ average 36.7 against 39.3). Source:
  `vault/papers/Corbeil et al. 2025 - MediPhi.md`.
- The benchmark has 94,576 easy, 81,753 medium and 88,009 hard questions. Every code appears once per level, and
  75,095 codes appear in all three levels. There are 95,513 codes in 1,914 families (codes that share their
  first three characters). 56 % of the codes are injury codes (they start with S or T), whose structure follows
  regular rules. Checked on 2026-12-02 from the dataset.
- The correct letter is spread evenly over A to D. The models are not: on the 3,000 questions MediPhi answers A
  881 times and D 528 times. Source: `experiments/exp_08_clue_plus/processed/icd10cm_per_example.csv`.
- On MedQA the same approach gave a small result: Astra's copy of 4 % of MediPhi-Instruct's weights gained 2.3
  points with a plain-text prompt and lost 0.9 in the chat format, and the gain was prompt handling, not medical
  knowledge. Source: `experiments/exp_05_medical_circuit/RESULTS_05c.md`.
- The tools exist for MedQA: letter scoring, patching (feeding one model's internal state into the other), and
  the Astra lab with 30 test runs per session (`wsp/medqa.py`, `wsp/patching.py`, `wsp/lab.py`). They are tied
  to MedQA prompts and need to be extended to ICD-10 questions.

## Hypotheses
- `[HYPOTHESIS]` H1: some copy well below the whole model recovers at least half of the donor's gain and does
  clearly better than a random copy of the same size. Against it: no size below 50 % of the weights reaches half
  the gain, or random copies do as well.
- `[HYPOTHESIS]` H2: the knowledge sits in a band of layers, not evenly in all 32. Against it: the per-layer
  map is flat.
- `[HYPOTHESIS]` H3: MedCode holds the same knowledge as MediPhi, more strongly and in the same layers.
  Against it: the two maps differ.
- `[HYPOTHESIS]` The main risk to H1: descriptions of 95,000 codes are facts stored across very many weights, so
  no small part holds them. That would be a real negative result and is reported as such.

## Method
Steps in the order they run.

1. **Fast scoring.** Read the probability of the letters A to D right after the prompt, instead of generating
   text. Prompt: the chat prompt of EXP-08 with its three solved examples `[ASSUMPTION]`. Check: on the 3,000
   questions of EXP-08 the picks must agree with the generated answers.
2. **Split the codes** (see Data and splits) and score Phi-3.5 and the donor on every set.
3. **Collect the failed cases**: questions Phi-3.5 gets wrong and the donor gets right.
4. **Map**: a script feeds the donor's internal state into Phi-3.5 after each layer, and swaps each layer's
   attention and MLP weights, on the failed cases and on questions Phi-3.5 already gets right. This is the
   "where it lives" result. `[DECISION 2026-12-04]` It runs after the first Astra session, not before: Astra
   starts straight away and finds the layers itself with its own test runs.
5. **Astra session, donor MediPhi.** `[DECISION, Filippos, relayed 2026-12-02]` "I think we can move on to the
   next step and give the models to astra and especially the failed cases." Astra gets both models, the failed
   cases and the map, and has 30 test runs to choose what to copy. It must write down its own acceptance rule
   before its last test runs. It may submit no copy.
6. **Final test,** run by a script after the session, on questions Astra never saw: Astra's copy, random copies
   of the same size, a light blend of the whole model, the full donor, and unedited Phi-3.5.
7. **Size curve** `[DECISION]`: copies of about 1 %, 5 %, 20 %, 50 % and 100 % of the weights, each against a
   random copy of the same size. The order in which parts are added comes from the map of step 4
   `[ASSUMPTION]`.
8. **Second donor, MedCode** `[DECISION]`: download it (7.6 GB from Hugging Face), measure it on the EXP-08
   questions first, then repeat steps 2 to 7 with it.
9. **Record:** a results file in the result-handoff format, and a viewer page.

Fixed in advance: the splits, the prompt, the success rule, the list of copies scored on the final test.
May be tuned, on the search sets only: which parts are copied.

## Data and splits
- Data: `ofir408/MedConceptsQA`, ICD10CM, all three difficulty levels (Apache-2.0).
- `[DECISION]` Split by code: every code belongs to exactly one set, across all three levels, so the final test
  uses only codes that played no part in choosing what to copy.
- Sets `[ASSUMPTION]`, sizes as in the MedQA session where they apply:
  - Practice questions, shown to Astra: 4,500 (1,500 per level), scored by both models, so the failed cases
    are known (about 9 % of questions, so roughly 400). As in the MedQA session, Astra itself sets aside the
    part it uses for its final confirmation.
  - Final test, never shown to Astra: 6,000 questions (2,000 per level), scored only after the session.
  - A code is on the practice side or the final-test side by a hash of the code (`wsp/icd10.py`).
- `[DECISION]` The failed cases guide the search. Success is judged on fresh random questions. The count of
  held-out failed cases that become correct is reported next to the same count for a random copy.

## Baselines and controls
- Lower bound: unedited Phi-3.5. Upper bound: the full donor.
- `[ASSUMPTION]` Random copy: the same number of donor weights, taken from places chosen at random, with three
  different random choices. Shows the gain comes from the specific part.
- `[ASSUMPTION]` Light blend: every weight of Phi-3.5 moved a little toward the donor, so the total change is as
  large as the copy's. Shows a full copy of one part beats a faint copy of everything.
- `[OPEN]` Wrong specialist: the same part taken from the Clinical specialist. Not included (another 7.6 GB).

## Metrics and decision rule
- Metric: accuracy on the final test, averaged over the three difficulty levels as in the paper
  `[ASSUMPTION]`, with the standard error of each paired difference.
- `[DECISION]` A copy succeeds if, on the final test, (1) it recovers at least 50 % of the donor's gain, and
  (2) its gain is more than 2 standard errors above the average gain of the random copies of the same size.
- `[ASSUMPTION]` It must also not make these worse by more than 2 standard errors: MedQA in the chat format
  (checked for every copy), MeQSum and MEDEC (checked for the final copy). No non-medical task is checked.
- `[DECISION]` There is no fixed size limit. The curve is the result: how much of the gain for how much copied.
  `[OPEN]` How small a copy must be to be called "targeted" is left to the reading of that curve.

## Confounds and how each is handled
| What else could explain a gain | Handling |
|---|---|
| Failed cases flip under any change, because many were narrowly missed | Judge on fresh questions; show fixes on failed cases next to a random copy |
| The same code seen while choosing and again in the test | Split by code |
| Any change of that size helps | Random copies and the light blend |
| The copy only shifts which letter the model prefers | Report accuracy per correct letter and the spread of answers; re-score the final copy with the options rotated `[ASSUMPTION]` |
| Rules of the code system, not facts (injury codes are 56 %) | Report injury codes and all other codes separately `[ASSUMPTION]` |
| MediPhi's changes mix five kinds of medical text | The MedCode session |
| One Astra session is one sample | Stated in the result; `[OPEN]` whether to run more |
| Letter scoring differs from generated answers | The agreement check of step 1 |
| Looking at the final test more than once | It is scored after the session, for a list of copies fixed in advance |
| The result holds only for this prompt | Stated in the result |

## Edge cases
- Astra submits no copy: reported as such; the size curve still runs from the map.
- MedCode's gain on our questions is under 10 points, or MediPhi's gain on the search pool is under 3: stop and
  ask the researcher.
- A copy lands close to the 50 % line: the number and its standard error are reported; the rule uses the number.
- A run stops halfway: the scoring resumes from its files, and the disk guard ends a run before the disk fills.
- Two letters with the same probability: the earlier letter is taken.

## Compute and schedule
- This Mac only, on mains power; Astra through the Codex command line (standing decisions). No cloud without
  asking.
- Rough machine time `[ASSUMPTION]`: steps 1 to 4 about 5 hours, one Astra session 3 to 6 hours, final test and
  curve about 5 hours. Per donor about a day; both donors about two days.

## Out of scope
- Any training or fine-tuning.
- MeQSum and MEDEC as targets (they are guardrails only).
- The nine CLUE+ tasks that were not run.
- MediPhi-Instruct as a donor (see Open questions).

## Open questions
1. For Filippos: by "the models", did he also mean MediPhi-Instruct as a donor?
2. For Filippos: he has not been told about MedCode. Is it acceptable as the second donor?
3. For Filippos: should Astra receive our per-layer map, or find the location by itself?
4. How many Astra sessions per donor (one session is one sample)?
5. Is the Clinical specialist worth downloading as a control?

## Decision log
| Date | Question | Answer, in the researcher's words |
|---|---|---|
| 2026-12-01 | Should the final test use only codes that never appeared in practice? | "Unseen codes (Recommended)" |
| 2026-12-01 | What must not get worse? | "use ur judgement" (so the guardrails above are Claude's default) |
| 2026-12-01 | Which result should the experiment aim for? | "Aim for A, report B too (Recommended)" |
| 2026-12-01 | Which model should weights be copied from? | "MedCode first (Recommended)" (replaced on 2026-12-02) |
| 2026-12-02 | How small must the copied part be? | "Measure a curve (Recommended)" |
| 2026-12-02 | What counts as success on the final test? | "Half the gain (Recommended)" |
| 2026-12-02 | Who searches for the part to copy? | Filippos, relayed: "I think we can move on to the next step and give the models to astra and especially the failed cases." |
| 2026-12-02 | Which donor should Astra get, given Filippos's message? | "Both, MediPhi first (Recommended)" |
| 2026-12-02 | How should the failed cases be used? | "Guide the search, judge on fresh questions (Recommended)" |

| 2026-12-04 | What exactly should Astra be asked to do? | "Copy weights to fix them (Recommended)" |
| 2026-12-04 | Only the ICD-10 questions, or also MeQSum and MEDEC? | "ICD-10 only (Recommended)" |
| 2026-12-04 | Start right away, or map the layers first? | "Straight to Astra (Recommended)" |

The controls (random copy, light blend) were not asked: Claude said it would use its judgement and the
researcher did not object. They stay marked as assumptions.

## Next step
Turn this protocol into an experiment contract with the `experiment-contract` skill, then build step 1.
