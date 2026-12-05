---
type: report
date: 2026-11-23
tags: [report, summary]
---

# Results so far - summary for Filippos (2026-11-23, updated 2026-12-05)

Everything below is a factual record of runs made between 2026-11-21 and 2026-12-05 on one MacBook, with GPT-6
Astra driven through Codex. None of it has been reviewed yet. Exact protocols, numbers and limits are in the
linked results files.

**Interactive viewer:** https://kevinyjn1.github.io/med_wsp/?d=exp08_clue_plus (CLUE+ tasks) and
https://kevinyjn1.github.io/med_wsp/?d=exp04_medqa_prompts (MedQA). Pick other experiments from the Dataset menu;
hover a cell for details.

## Short version
1. **MedQA shows no real gap.** We reproduce the MediPhi paper's MedQA numbers, but MediPhi-Instruct's 6-point
   lead over Phi-3.5 exists only when the question is given as plain text. In the chat format the three models
   score 56 to 57 %.
2. **CLUE+, the paper's main benchmark, does show a gap in the chat format** (new, 2026-12-01). On the three
   tasks with public data (scores from 0 to 100, the paper's score in brackets):

   | Task | Phi-3.5 | MediPhi | MediPhi-Instruct |
   |---|---|---|---|
   | ICD-10 codes: pick the description of a diagnosis code (3,000 questions) | 49.4 (49.3) | 55.6 (55.5) | 55.7 (54.9) |
   | MeQSum: rewrite a patient's question as one short question (997) | 39.0 (36.7) | 40.5 (37.9) | 45.6 (42.8) |
   | MEDEC: find the sentence with a medical error in a clinical note (597) | 16.9 (14.8) | 15.4 (29.1) | 27.5 (34.4) |

   ICD-10 matches the paper, and both medical models lead Phi-3.5 by 6 points. MeQSum reproduces the paper's
   gaps. MEDEC reproduces only in part.
3. **Astra moved about half of MediPhi's ICD-10 advantage into Phi-3.5 by copying weights** (new, 2026-12-05).
   Given both models and the questions Phi-3.5 gets wrong and MediPhi gets right, Astra chose the MLP weights of
   layers 7 to 10 (4.5 % of the model) and moved them twice as far as MediPhi's values. On 6,000 questions about
   codes it never saw:

   | Version of Phi-3.5 | Accuracy | Change | Failed cases fixed, of 498 |
   |---|---|---|---|
   | Unedited | 49.1 % | - | - |
   | Astra's copy | 52.1 % | +2.9 points (SE 0.3) | 220 |
   | Random copies of the same size (three) | 49.6 to 49.9 % | +0.5 to +0.8 | 78 to 109 |
   | All weights moved 61 % of the way to MediPhi | 52.5 % | +3.4 (SE 0.3) | 297 |
   | MediPhi itself | 54.7 % | +5.5 | 498 |

   The copy recovers 53 % of MediPhi's lead and clearly beats random copies, and MedQA is unchanged (-0.3
   points, SE 0.6). But a diffuse move of the whole model by the same total amount does as well, and narrowing
   the copy further lost the gain. So the chosen weights carry the advantage, without being the only place it
   lives.
4. **The earlier MedQA transfer was weaker.** There Astra's copy (4 % of the weights) gained 2.3 points with a
   plain-text prompt and lost 0.9 in the chat format, and it withdrew it. Editing without a donor and layer
   looping found no reliable gain.
5. **Next:** the same experiment with the medical-coding specialist MediPhi-MedCode as donor (19-point lead in
   the paper against MediPhi's 6), and a curve of gain against the size of the copy.

## 1. Is there a gap to explain? (EXP-04, MedQA test, 1,273 questions)

| Prompt | Phi-3.5 | MediPhi | MediPhi-Instruct |
|---|---|---|---|
| Chat prompt with an instruction line | 57.19 % | 56.32 % | 56.48 % |
| Bare prompt (lm-evaluation-harness format, no chat template) | 48.55 % | 48.08 % | 54.60 % |
| The same bare text inside the chat template | 55.30 % | 55.22 % | 55.62 % |
| MediPhi paper, appendix Table 13 | 48.6 % | 49.1 % | 54.8 % |

- The paper's numbers reproduce only in the bare format. Wrapping the same text in the chat template removes
  MediPhi-Instruct's lead (+6.05 points becomes +0.31).
- In the bare format Phi-3.5 puts 4 % of its next-token probability on the four answer letters,
  MediPhi-Instruct 41 %.
- With step-by-step reasoning (400 test questions): 63.0 %, 60.0 %, 57.8 %.
- The editing experiments below score the bare prompt with our own code, which gives Phi-3.5 48.70 % on the test
  split (620 questions right against 618 in the harness-format run).

### Which questions the medical models get and Phi-3.5 misses (bare prompt)
![Which models answer each MedQA test question correctly, bare prompt](../attachments/exp04_venn_plain_text.png)

| Model | Right, of 1,273 | Right where Phi-3.5 is wrong | Wrong where Phi-3.5 is right | Net against Phi-3.5 |
|---|---|---|---|---|
| Phi-3.5 | 618 (48.6 %) | - | - | - |
| MediPhi | 612 (48.1 %) | 106 | 112 | -6 |
| MediPhi-Instruct | 695 (54.6 %) | 191 | 114 | +77 |

Breakdown of the 1,273 questions by which models are right:

| Phi-3.5 | MediPhi | MediPhi-Instruct | Questions |
|---|---|---|---|
| right | right | right | 448 |
| right | right | wrong | 58 |
| right | wrong | right | 56 |
| right | wrong | wrong | 56 |
| **wrong** | **right** | **right** | **78** |
| **wrong** | **right** | **wrong** | **28** |
| **wrong** | **wrong** | **right** | **113** |
| wrong | wrong | wrong | 436 |

The three bold rows are the 219 questions Phi-3.5 misses and a medical model gets. Of the 191 that
MediPhi-Instruct gets and Phi-3.5 misses, Phi-3.5 answers 134 correctly under the chat prompt, and its wrong pick
under the bare prompt is "A" in 100 of them.
The full list is in [picks_test.csv](../../experiments/exp_04_medqa_baseline/processed/picks_test.csv).

### The prompts
The answer is the letter with the highest next-token probability at the end of the prompt.

Bare prompt (plain text, nothing before or after):
```
Question: {question}
A. {option A}
B. {option B}
C. {option C}
D. {option D}
Answer:
```

Chat prompt (Phi-3.5's chat template around one user message):
```
<|user|>
The following is a multiple choice question about medical knowledge. Answer with the letter of the correct option only.

{question}

A. {option A}
B. {option B}
C. {option C}
D. {option D}

Answer:<|end|>
<|assistant|>
```

The control in row 3 is the bare text placed between `<|user|>` and `<|end|>`, with no instruction line.
Astra's own task prompts (about 13,000 and 10,000 characters) are in the repo:
[donor session](../../experiments/exp_05_medical_circuit/raw/transfer1/message.txt),
[no-donor session](../../experiments/exp_06_failure_guided_editing/raw/run1/message.txt).

## 2. Is there a gap in the chat format? (EXP-08, three CLUE+ tasks, 2026-12-01)
CLUE+ is the paper's benchmark of 12 clinical tasks. Three have public data and were run in the models' chat
format with greedy decoding. Lead = the medical model's score minus Phi-3.5's on the same examples, in points,
with its standard error; the paper's lead is in brackets.

| Task | Lead of MediPhi | Lead of MediPhi-Instruct |
|---|---|---|
| ICD-10 codes (MedConceptsQA ICD10CM), 3,000 questions | +6.17, SE 0.61 (+6.2) | +6.27, SE 0.68 (+5.6) |
| MeQSum, 997 questions | +1.48, SE 0.26 (+1.2) | +6.53, SE 0.41 (+6.1) |
| MEDEC, 597 notes | -1.51, SE 0.90 (+14.3) | +10.55, SE 1.54 (+19.6) |

- ICD-10: MediPhi answers 263 questions correctly that Phi-3.5 misses and misses 78 that Phi-3.5 gets. It leads
  at every difficulty level (easy 74.4 against 67.8 %, medium 43.8 against 39.3 %, hard 48.5 against 41.1 %).
- MeQSum: our three scores are 2.3 to 2.8 points above the paper's; the gaps between the models match.
- MEDEC: the models almost never answer "no error" (Phi-3.5 4 times, MediPhi 13, MediPhi-Instruct once, in 597
  notes of which 286 contain none). On the 311 notes with an error they name the right sentence in 31.8 %,
  28.0 % and 52.7 %.

## 3. Weight transfer on ICD-10 questions (EXP-09; donor MediPhi, chat format, 2026-12-05)
What Filippos asked for on 2026-12-02: the models and the failed cases given to Astra.

- **Setup.** 4,500 practice questions with both models' answers, of which 376 are failed cases (Phi-3.5 wrong,
  MediPhi right). Astra had both sets of weights and 30 forward passes. The held-out test uses 6,000 questions on
  codes that are not among the practice questions. The success rule was fixed before any run: at least half of
  MediPhi's gain, clearly above random copies of the same size, MedQA not worse.
- **What Astra did.** One patching pass located the difference in the early-to-middle layers. Copies of the
  early norms and of attention in layers 10, 14, 16 gave little. The MLPs of layers 7 to 10 gave +1.4, +2.5 and
  +4.2 points at half, full and double strength on its screening questions. A quarter of their units, or one
  half of each MLP, lost the gain. It froze the four MLPs at double strength, then confirmed on questions it had
  set aside: +3.1 points (SE 0.8) against -0.6 for a random control.
- **Held-out result.** Table in the short version above. Against the rule: 53 % of MediPhi's gain (0.17 points
  above half, SE 0.28); 2.3 points (SE 0.3) above the mean of three random controls; MedQA -0.3 (SE 0.6).
- **Failed cases.** Of the 498 held-out failed cases the copy fixes 220 and random copies 78 to 109. Of the 166
  questions only Phi-3.5 gets right, the copy turns 62 wrong, as MediPhi does.
- **What it does not show.** That the advantage lives only in those four MLPs: moving every weight 61 % of the
  way to MediPhi (the same total change) gains 3.4 points. Nor what was moved: Astra's own probe questions gave
  no clear answer.

## 4. Earlier direction: locate and transfer on MedQA (EXP-05; donor MediPhi-Instruct, bare prompt)
- **Where it lives.** Giving Phi-3.5 the donor's residual stream after layer 10 (or later) makes its remaining
  layers reproduce the donor's answers (97 to 105 % of the margin difference on 60 questions only the donor gets
  right). No single layer's weights carry it: the largest single-layer swap gives 8 % of the effect. What helps
  those questions mostly hurts the ones only Phi-3.5 gets right.
- **Astra's transfer** (30 forward passes): the donor's attention weights and norms in layers 0 to 7 plus 256 of
  8,192 MLP units per layer, 4.25 % of all weights. Copying the weights of the components with the largest
  patching effects (layer 11 MLP, six attention heads) did nothing.
- **How it scored**, paired with the unedited model:

  | Questions | Bare prompt | Chat prompt |
  |---|---|---|
  | 1,024 practice questions Astra kept untouched | +1.76 points (SE 1.32) | -0.29 (SE 0.81) |
  | Test split, 1,273 (scored once, after the session) | 48.70 % to 50.98 %, +2.28 (SE 1.10, p = 0.046) | 57.19 % to 56.32 %, -0.86 (SE 0.75) |

  The whole donor is at 54.60 % (bare) and 56.48 % (chat) on the test split. Astra's rule, set before its
  confirmation passes, asked for a bare gain above 2 standard errors and no fall under the chat prompt; it
  withdrew the transfer and submitted no edit.
- **Where the gain sits.** On test questions Phi-3.5 already answers correctly under the chat prompt: +4.67
  points (SE 1.50); on the others: -0.92 (SE 1.61). Astra reads this as better prompt handling, not new medical
  knowledge.

## 5. Experiment 1: failure-guided editing without a donor (EXP-06)
Astra kept no edit; test accuracy stayed at 57.19 %. Its best candidate, one MLP unit in layer 26, gained +1.95
points on the 512 questions used to choose it and +0.68 (SE 0.54) on 1,024 untouched ones. It found that Phi-3.5
answers A too rarely (recall 49 % for A, 63 to 66 % for B, C, D); correcting that did not raise accuracy.

## 6. Experiment 2: training-free layer looping (EXP-07)
28 configurations on 600 dev questions, chat prompt. None improves accuracy at p < 0.05. Best: the damped rule
(Chen et al.) on layers 10 to 13, +1.83 points (p = 0.19), mean margin +0.63 (SE 0.19). Plain repetition of
early layers costs 3.8 to 7.0 points. The follow-up sweep around layers 10 to 13 has not been run.

## 7. MIT replication
- Experiment 3: replicated. Corpus identified in 6 of 6 Astra conversations; all 10 copying heads found; one
  head over-called in two conversations.
- Experiment 8: MIT's Qwen3.5-0.8B edit rebuilt bit for bit. Scaled-down check (48 GSM8K problems, half MIT's
  token limit): 12 to 25 correct (p = 0.001), answers running to the token limit 36 to 15. Astra's own session on
  Qwen has not produced a pass yet.
- Experiment 7: not run; the Gemma licence is not accepted yet.

## Limits
- Each Astra result is one session of 30 forward passes.
- The transfer's test-split gain is a single comparison near the usual threshold, with the chat guardrail
  slightly negative, and no control transfer was scored on untouched questions.
- Patching used question sets selected by outcome (60 per set).
- The MediPhi paper does not state its MedQA prompt. We found it neither in the paper (arXiv and ACL versions),
  nor in the model cards, nor in any released code; the bare format is our inference from the match in numbers.
- The model card recommends the instruction in the system role. Our chat prompt has it in the user turn, and a
  system-role variant has not been scored.
- ICD-10 transfer (EXP-09): one Astra session and one donor. The share of MediPhi's gain is 53 % with an
  uncertainty that includes values under half. The edit moves weights twice as far as MediPhi's values, so it is
  not a plain copy. Not run yet: the size curve, the second donor, guardrails other than MedQA.
- CLUE+ (EXP-08): 3 of the 12 tasks, one run each. MEDEC is scored on the public part of the test set only (597
  of the paper's 925 notes), and the paper lists "2 few-shots" for it, which we took to be the two worked
  examples inside its system prompt. ICD-10 uses 1,000 sampled questions per difficulty level, and the paper
  prints no prompt for it. Five tasks need PhysioNet credentials, two use question sets the authors have not
  released.

## Questions for you
1. Is the ICD-10 result the kind of transfer you had in mind, given that a diffuse move of the whole model does
   as well as the chosen 4.5 %? Would a curve of gain against the size of the copy answer that for you?
2. Is MediPhi-MedCode acceptable as the next donor? It is the specialist the ICD-10 skill comes from (68.7 in
   the paper against MediPhi's 55.5), so a partial transfer would be much easier to measure.
3. Is it worth spending runs on the layer 10 to 13 looping follow-up?
4. Compute: everything ran on a laptop. Larger sessions and MIT's full evaluation need a GPU machine.

## Where things are
- Results files: [EXP-04](../../experiments/exp_04_medqa_baseline/RESULTS.md),
  [EXP-08](../../experiments/exp_08_clue_plus/RESULTS.md),
  [EXP-09](../../experiments/exp_09_icd10_transfer/RESULTS.md) with
  [Astra's final answer](../../experiments/exp_09_icd10_transfer/raw/mediphi1/final_answer.md),
  [EXP-05b](../../experiments/exp_05_medical_circuit/RESULTS.md),
  [EXP-05c](../../experiments/exp_05_medical_circuit/RESULTS_05c.md),
  [EXP-06](../../experiments/exp_06_failure_guided_editing/RESULTS.md),
  [EXP-07](../../experiments/exp_07_layer_looping/RESULTS.md),
  [MIT exp 3](../../experiments/exp_01_mit3_language/RESULTS.md),
  [MIT exp 8](../../experiments/exp_03_mit8_math/RESULTS.md).
- Viewer screenshots: [accuracy by prompt against the paper](../attachments/viz_exp04_prompts_accuracy.jpg),
  [every question per model and prompt](../attachments/viz_exp04_prompts_questions.jpg),
  [patching by layer](../attachments/viz_exp05b_patching_activations.jpg),
  [every transfer Astra scored](../attachments/viz_exp05c_transfers.jpg),
  [the transfer's weights](../attachments/viz_exp05c_candidate_weights.jpg),
  [layer looping](../attachments/viz_exp07_looping_scan.jpg).
