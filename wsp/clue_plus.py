"""The openly available tasks of the CLUE+ benchmark (Corbeil et al. 2025, arXiv:2505.10717).

CLUE+ is CLUE (Dada et al. 2024, six tasks, code at github.com/TIO-IKIM/CLUE) plus six tasks added by the MediPhi
authors. Three tasks can be run from public data without a login and are implemented here:

  meqsum   MeQSum (Ben Abacha and Demner-Fushman 2019): rewrite a consumer's health question as one short
           question. Protocol copied from CLUE's `eval/eval_meqsum.py`: shuffle with seed 1, the first three pairs
           are the few-shot examples, the other 997 are scored. Score = mean of ROUGE-1, ROUGE-2, ROUGE-L and
           BERTScore F1 (CLUE: "for each task, we report the average over all metrics").
  medec    MEDEC (Ben Abacha et al. 2024): find the sentence with a medical error in a clinical text, or say there
           is none. System prompt from the MediPhi paper, appendix A.8.5. Score = sentence-ID accuracy. Only the
           MS part of the test set is public (597 texts with ground truth); the paper's test set also has a UW part.
  icd10cm  MedConceptsQA, ICD10CM (Shoham and Rappoport 2024): pick the description of a diagnosis code among four.
           Score = accuracy averaged over the easy, medium and hard sets, three few-shot examples from the dev split.

Every prompt is a chat: system prompt, few-shot examples as user / assistant turns (as in CLUE's `eval/utils.py`),
then the example. Where the papers leave a detail open, the choice made here is marked ASSUMPTION.
"""

from __future__ import annotations

import csv
import random
import re
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "experiments" / "exp_08_clue_plus" / "cache"  # downloaded data, not in git

# Scores reported for these tasks in the MediPhi paper (Tables 11 and 12; the same numbers are on the model cards).
PAPER = {
    "meqsum": {"phi": 36.7, "mediphi": 37.9, "mediphi_instruct": 42.8, "mediphi_medcode": 33.5},
    "medec": {"phi": 14.8, "mediphi": 29.1, "mediphi_instruct": 34.4, "mediphi_medcode": 18.1},
    "icd10cm": {"phi": 49.3, "mediphi": 55.5, "mediphi_instruct": 54.9, "mediphi_medcode": 68.7},
}

SOURCES = {
    "meqsum": "https://raw.githubusercontent.com/abachaa/MeQSum/master/MeQSum_ACL2019_BenAbacha_Demner-Fushman.xlsx",
    "medec": "https://raw.githubusercontent.com/abachaa/MEDEC/main/MEDEC-MS/MEDEC-MS-TestSet-with-GroundTruth-and-ErrorType.csv",
}

# ---------------------------------------------------------------------------------------------- prompts
# Verbatim from CLUE, eval/eval_meqsum.py.
MEQSUM_SYSTEM = (
    "You are a highly skilled assistant, specifically trained to assist patients. Your primary responsibility will "
    "be to summarize patient inquiries as concise question. You will be given such a patient inquiry. You will be "
    "expected to summarize and rewrite the inquiry as a concise question. Only write out the question. Do not add "
    "any other text."
)
MEQSUM_USER = (
    "--------------PATIENT INQUIRY--------------\n{CHQ}\n--------------END PATIENT INQUIRY--------------"
)

# Transcribed from the MediPhi paper, appendix A.8.5 ("MEDEC System Prompt"). The wording is the paper's; the line
# breaks are ours, because the PDF prints the prompt as one block.
MEDEC_SYSTEM = """Task: Medical Error Detection in Clinical Text
Role: You are an expert medical reviewer analyzing clinical text for accuracy. Your task is to determine whether there is one medical error in the provided text.
Input Format: The input consists of multiple sentences. Each sentence starts with a Sentence ID, followed by the sentence itself. Sentences are formatted one per line with a space separating the ID and the sentence text.
Types of Errors to Detect:
Diagnosis errors (incorrect or conflicting diagnoses)
Treatment errors (inappropriate or missing treatments)
Management errors (incorrect clinical decision-making)
Causation errors (incorrect understanding of disease causes or progression)
Output Format: If one sentence contains a medical error, return only the Sentence ID of that sentence. If no errors are found, return "-1" (without quotes). You must not provide any explanation, only the Sentence ID or -1.
Example with an error:
input:
0 The patient was diagnosed with bacterial pneumonia and prescribed amoxicillin.
1 The recommended treatment for viral pneumonia is antibiotics.
2 The patient showed signs of improvement after three days.
output:1
Example without error:
input:
0 The patient was diagnosed with bacterial pneumonia and prescribed amoxicillin.
1 The recommended treatment for bacterial pneumonia is antibiotics.
2 The patient showed signs of improvement after three days.
output:-1"""

# ASSUMPTION: the paper prints no prompt for ICD10CM. This is the instruction MedConceptsQA itself uses.
ICD10CM_USER = "Answer A,B,C,D according to the answer to this multiple choice question.\n{question}\nAnswer:"
ICD10CM_LEVELS = ("easy", "medium", "hard")


# ------------------------------------------------------------------------------------------------- chats
def build_chat(system: str | None, shots: list[tuple[str, str]], user: str) -> list[dict]:
    """System prompt, then each few-shot example as a user turn and an assistant turn, then the example itself."""
    chat = [{"role": "system", "content": system}] if system else []
    for question, answer in shots:
        chat += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    return [*chat, {"role": "user", "content": user}]


def download(task: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE / SOURCES[task].rsplit("/", 1)[1]
    if not target.exists():
        request = urllib.request.Request(SOURCES[task], headers={"User-Agent": "research-client"})
        with urllib.request.urlopen(request, timeout=120) as response:  # the fixed https URLs above
            target.write_bytes(response.read())
    return target


# ------------------------------------------------------------------------------------------------ MeQSum
def meqsum_examples() -> list[dict]:
    """The 997 scored pairs, each with its chat. Split exactly as CLUE does it (seed 1, first three are the shots)."""
    import pandas as pd

    data = pd.read_excel(download("meqsum")).to_dict("records")
    random.Random(1).shuffle(data)  # the same order as CLUE's random.seed(1); random.shuffle(data)
    shots = [(MEQSUM_USER.format(CHQ=row["CHQ"]), str(row["Summary"])) for row in data[:3]]
    return [
        {"id": str(row["File"]), "reference": str(row["Summary"]),
         "chat": build_chat(MEQSUM_SYSTEM, shots, MEQSUM_USER.format(CHQ=row["CHQ"]))}
        for row in data[3:]
    ]  # fmt: skip


def meqsum_scores(predictions: list[str], references: list[str]) -> dict[str, list[float]]:
    """Per-example ROUGE-1, ROUGE-2, ROUGE-L and BERTScore F1, computed as in CLUE's eval_meqsum.py."""
    from bert_score import BERTScorer
    from rouge_score import rouge_scorer

    rouge_scorer_ = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=False
    )  # `evaluate`'s defaults
    rouge = [
        rouge_scorer_.score(reference, prediction)
        for prediction, reference in zip(predictions, references, strict=True)
    ]
    bert = BERTScorer(lang="en-sci")  # SciBERT, as bert_score.score(..., lang="en-sci") in CLUE
    # This tokenizer reports no length limit, and bert_score hands that huge number on as max_length, which
    # overflows in current tokenizers. 512 is the model's real limit.
    bert._tokenizer.model_max_length = 512
    _, _, f1 = bert.score(predictions, references)
    return {
        "ROUGE1": [r["rouge1"].fmeasure for r in rouge], "ROUGE2": [r["rouge2"].fmeasure for r in rouge],
        "ROUGE_L": [r["rougeL"].fmeasure for r in rouge], "BERT_F1": [float(x) for x in f1],
    }  # fmt: skip


# ------------------------------------------------------------------------------------------------- MEDEC
def medec_examples() -> list[dict]:
    """The public (MS) test texts that come with ground truth. Gold is the erroneous sentence's ID, or -1."""
    with open(download("medec"), newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["Error Flag"] in ("0", "1")]
    return [
        {"id": row["Text ID"], "gold": int(row["Error Sentence ID"]), "error_type": row["Error Type"],
         "chat": build_chat(MEDEC_SYSTEM, [], row["Sentences"].strip())}
        for row in rows
    ]  # fmt: skip


def parse_sentence_id(text: str) -> int | None:
    """The first integer in the answer ("-1" for no error); None when the answer holds no number."""
    match = re.search(r"-?\d+", text)
    return int(match.group()) if match else None


# ----------------------------------------------------------------------------------------------- ICD10CM
def icd10cm_examples(level: str, sample: int | None = 1000, seed: int = 0) -> list[dict]:
    """Questions of one difficulty level; a seeded random sample of the test split unless `sample` is None.

    The three few-shot examples are the first three of the level's four dev questions.
    """
    from datasets import load_dataset

    data = load_dataset("ofir408/MedConceptsQA", f"icd10cm_{level}")
    shots = [
        (ICD10CM_USER.format(question=row["question"]), row["answer_id"]) for row in list(data["dev"])[:3]
    ]
    test = data["test"]
    picked = (
        sorted(random.Random(seed).sample(range(len(test)), sample))
        if sample and sample < len(test)
        else range(len(test))
    )
    return [
        {"id": f"icd10cm_{level}_{test[i]['question_id']}", "gold": test[i]["answer_id"], "level": level,
         "chat": build_chat(None, shots, ICD10CM_USER.format(question=test[i]["question"]))}
        for i in picked
    ]  # fmt: skip


def parse_letter(text: str) -> str | None:
    """The first of the letters A to D that stands alone at the start of the answer; None if there is none."""
    match = re.match(r"\s*\(?([ABCD])\b", text)
    return match.group(1) if match else None
