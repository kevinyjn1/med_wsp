"""ICD-10 code questions (MedConceptsQA, ICD10CM) as four-option items for letter scoring and the edit lab.

A question reads "What is the description of the medical code S72.24 in ICD10CM?" with four descriptions. The
benchmark has three difficulty levels that differ in how close the wrong descriptions are to the right one, and
every code occurs at most once per level. An item has the shape the MedQA code expects (`id`, `question`,
`options`, `answer`) plus `level` and `code`; its `question` is the benchmark's own text, which already lists the
four options.

The prompt is the one of EXP-08 (`wsp/clue_plus.py`): three solved examples of the item's level as chat turns,
then the question. `medqa.build_prompt(..., style="icd10")` builds it, so `medqa.evaluate` and the edit lab score
these items with one forward pass and the next-token probabilities of the letters A to D.

Codes are split into a practice side and a held-out side by a hash of the code, so that no code is on both sides
at any difficulty level.
"""

from __future__ import annotations

import hashlib
import random
import re
from functools import cache

from wsp import clue_plus

LEVELS = clue_plus.ICD10CM_LEVELS
DATASET = "ofir408/MedConceptsQA"
SIDES = ("practice", "held_out")
CODE_RE = re.compile(r"medical code (\S+) in ICD10CM")


def code_of(question: str) -> str:
    """The code a question asks about."""
    match = CODE_RE.search(question)
    if match is None:
        raise ValueError(f"no ICD-10 code in the question: {question[:80]!r}")
    return match.group(1)


def side_of(code: str) -> str:
    """Which side of the split a code belongs to: the same answer for every level, machine and run."""
    return SIDES[hashlib.sha256(code.encode()).digest()[0] % 2]


@cache
def _split(level: str, split: str):
    from datasets import load_dataset

    return load_dataset(DATASET, f"icd10cm_{level}")[split]


def as_item(row: dict, level: str) -> dict:
    return {
        "id": f"icd10cm_{level}_{row['question_id']}", "question": row["question"],
        "options": {letter: row[f"option{n}"] for n, letter in enumerate("ABCD", start=1)},
        "answer": row["answer_id"], "level": level, "code": code_of(row["question"]),
    }  # fmt: skip


@cache
def shots(level: str) -> tuple[tuple[str, str], ...]:
    """The three solved examples of a level, as (user message, answer letter): the first three dev questions."""
    return tuple(
        (clue_plus.ICD10CM_USER.format(question=row["question"]), row["answer_id"])
        for row in list(_split(level, "dev"))[:3]
    )


def chat(item: dict) -> list[dict]:
    return clue_plus.build_chat(
        None, list(shots(item["level"])), clue_plus.ICD10CM_USER.format(question=item["question"])
    )


def build_prompt(tokenizer, item: dict) -> str:
    """The evaluation prompt: the chat of EXP-08 up to the start of the assistant's reply."""
    return tokenizer.apply_chat_template(chat(item), tokenize=False, add_generation_prompt=True)


def sample(side: str, per_level: int, seed: int) -> list[dict]:
    """`per_level` questions of each difficulty level whose codes are on one side of the split, in a seeded order.

    The questions of the three levels are drawn independently, so a code can be asked about at several levels,
    but never on both sides.
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}")
    items = []
    for level in LEVELS:
        rows = _split(level, "test")
        own = [i for i, question in enumerate(rows["question"]) if side_of(code_of(question)) == side]
        picked = sorted(random.Random(f"{seed}-{level}").sample(own, per_level))
        items += [as_item(rows[i], level) for i in picked]
    return items
