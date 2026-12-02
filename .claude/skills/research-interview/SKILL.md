---
name: research-interview
description: Interview the researcher in depth to scope a research project or experiment before it is planned or run. Asks non-obvious questions about the research question, hypotheses, methodology, data sources, baselines, evaluation metrics, confounding variables and edge cases, then saves a structured protocol to .plans/. Use when a study is still vague, when several designs are possible, or when the researcher wants to understand and decide the design step by step.
argument-hint: "[topic or experiment to scope]"
allowed-tools: AskUserQuestion, Read, Grep, Glob, Write, Agent
---

# Research Interview

Adapted from the `interview` skill of https://github.com/23jmo/jmo-skills (MIT License, Copyright (c) 2026
Johnathan Mo; see `LICENSE` in this folder). The interview loop and the save location are the original's. The
questions are about research instead of software.

## What to do

Follow the user's instructions and interview me in detail with the AskUserQuestion tool about the research
project named in the instructions. Keep interviewing until every decision that changes the design is made. Then
write the protocol to a file.

The researcher owns the scientific decisions. The interview exists to surface those decisions and record the
answers. It does not make them.

## Before the first question

1. Read what the project already records about the topic: the state file, results files, experiment notes and
   the code that would be reused. Never ask something the project already answers.
2. Tell the researcher in a few plain sentences what is already known and what the open decisions are. Define
   every technical term the first time it appears.
3. If a fact would change which questions are worth asking (does a dataset exist, how large is it, how long does
   a run take), check it first and state it.

## What to ask about

Cover each of these, in roughly this order. Skip one only when the project already settles it, and say so.

1. **Research question.** What exactly is being asked, and what answer would change what the researcher does
   next? What is the claim they hope to make, and to whom?
2. **Hypotheses.** What do they expect, and why? What result would show the hypothesis is wrong? What would a
   null result mean, and would it be worth reporting?
3. **Methodology.** Which intervention or analysis, at what granularity, in what order? Which choices are fixed
   before the data is seen and which may be tuned, and on which data?
4. **Data sources.** Which data, which version, which licence? How is it split into data used for exploring,
   for choosing, and for the final test? Can information leak between the splits?
5. **Baselines and controls.** What is the result compared with? What is the upper bound, the lower bound, and
   the cheapest alternative that could explain the same gain? Which control separates the claimed cause from a
   generic effect of intervening at all?
6. **Evaluation metrics.** Which number decides success, measured how, with what uncertainty? What is the
   decision rule, written down before the final test? What must not get worse?
7. **Confounding variables.** What else could produce the same number: prompt format, answer position, sample
   selection, question difficulty, memorised items, seeds, software versions, the order of runs?
8. **Edge cases.** Unparseable outputs, ties, missing data, a run that stops halfway, a result exactly at the
   threshold, a baseline that fails to reproduce.
9. **Scope and resources.** Compute, time, what is deliberately left out, what would stop the study early.

## How to ask

- Ask questions that are not obvious. A good question exposes a trade-off the researcher has not stated, a
  hidden assumption, or two readings of their own goal that lead to different designs.
- One decision per question. At most four questions per round.
- In each question say, in plain words, why the decision matters. In each option say what choosing it costs and
  what it would let the study claim.
- Offer real alternatives. If one option is clearly better supported, put it first and mark it "(Recommended)",
  and give the reason. If the choice is a matter of the researcher's goal, do not recommend.
- Use the earlier answers. Follow up when an answer opens a new decision or conflicts with another answer.
- Do not ask about facts that can be looked up. Look them up.
- If the researcher declines to decide, record the default that will be used and mark it as an assumption.
- Stop when another question would no longer change the design. Then say what remains open.

## The protocol file

**Save location:** `<cwd>/.plans/<relevant-name>.md`

- `<cwd>` = the current working directory: the project you are actually working in. Protocols live with the
  work they describe, so they are easy to find, open in an editor, and commit alongside it.
- `<relevant-name>` = a short kebab-case slug describing the topic, ending in `-protocol.md` (for example
  `icd10-weight-transfer-protocol.md`).
- Create the `.plans/` directory if it does not exist. The Write tool creates parent directories automatically.
- Always resolve and write the absolute path, and state the path you wrote to in your reply.
- Do not save protocols under `~/.claude/`. They become impossible to find there.

Structure of the file:

```markdown
# <Title> - research protocol

Date, who was interviewed, status (draft / agreed).

## Research question
## What is already known
Facts with pointers to the files that hold them.
## Hypotheses
Each with the result that would count against it.
## Method
Steps in the order they run. What is fixed in advance, what may be tuned and on which data.
## Data and splits
## Baselines and controls
## Metrics and decision rule
The rule is written before the final test. What must not get worse.
## Confounds and how each is handled
## Edge cases
## Compute and schedule
## Out of scope
## Open questions
## Decision log
One line per interview question: the question, the answer in the researcher's words, the date.
```

Mark every statement with its status where it is not obvious: `[DECISION]` (the researcher chose it),
`[HYPOTHESIS]`, `[ASSUMPTION]` (a default nobody chose), `[OPEN]`. Do not write a hypothesis as a fact, and do
not record a recommendation of yours as a decision.

The protocol is the input for an experiment contract. If the project has an `experiment-contract` skill, name
it as the next step.

<instructions>$ARGUMENTS</instructions>
