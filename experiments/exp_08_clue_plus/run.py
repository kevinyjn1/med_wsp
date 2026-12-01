"""EXP-08: the openly available CLUE+ tasks on Phi-3.5, MediPhi and MediPhi-Instruct.

The MediPhi paper's headline result is CLUE+, a benchmark of 12 clinical tasks (average 36.5 for Phi-3.5, 39.3 for
MediPhi, 43.4 for MediPhi-Instruct). Three of the tasks need no credentialed data: MeQSum, MEDEC (its public part)
and MedConceptsQA ICD10CM. This script runs them with greedy decoding in the models' chat format and compares the
scores with the paper's. Tasks, prompts and metrics are in `wsp/clue_plus.py`.

A run resumes from its output files, pauses while the machine is on battery, ends itself when the disk runs low,
and takes the GPU lock per batch.

Usage:
    python experiments/exp_08_clue_plus/run.py --models phi mediphi mediphi_instruct --tasks medec icd10cm meqsum
    python experiments/exp_08_clue_plus/run.py --score-only          # recompute the summary from the saved answers
    python experiments/exp_08_clue_plus/run.py --models phi --tasks medec --limit 8    # smoke test, separate files
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from wsp import clue_plus, machine, models
from wsp.gpu_lock import gpu_lock

OUT = Path(__file__).resolve().parent / "processed"
TASKS = ("medec", "icd10cm", "meqsum")
# new tokens allowed per answer, and prompts per batch (MeQSum: 512 as in CLUE; the others answer in one token or two)
SETTINGS = {"medec": (8, 8), "icd10cm": (4, 16), "meqsum": (512, 8)}
# Free disk space in GB. On a Mac that is already swapping, loading one 7.6 GB model has grown swap, which lives
# on the same disk, by 9 GB in 20 seconds (2026-12-01). Whether a load does that depends on the memory other
# programs hold at that moment, so the run does not try to predict it: it ends itself at the floor and resumes
# from its output files when it is started again.
DISK_TO_START, DISK_FLOOR = 4.0, 2.5


def answered(path: Path) -> list[dict]:
    """The answers saved so far. A last line cut off by a stopped run is removed from the file."""
    if not path.exists():
        return []
    text = path.read_text()
    complete = text[: text.rfind("\n") + 1]
    if complete != text:
        path.write_text(complete)
    return [json.loads(line) for line in complete.splitlines() if line.strip()]


def examples_of(task: str, icd_sample: int) -> list[dict]:
    if task == "meqsum":
        return clue_plus.meqsum_examples()
    if task == "medec":
        return clue_plus.medec_examples()
    return [e for level in clue_plus.ICD10CM_LEVELS for e in clue_plus.icd10cm_examples(level, icd_sample)]


@torch.no_grad()
def generate(
    model, tokenizer, examples: list[dict], task: str, path: Path, label: str, on_battery: bool = False
) -> None:
    """Greedy answers for every example not yet in `path`, appended batch by batch."""
    done = {row["id"] for row in answered(path)}
    todo = [e for e in examples if e["id"] not in done]
    max_new_tokens, batch_size = SETTINGS[task]
    prompts = {
        e["id"]: tokenizer.apply_chat_template(e["chat"], tokenize=False, add_generation_prompt=True)
        for e in todo
    }
    todo.sort(key=lambda e: len(prompts[e["id"]]))  # similar lengths per batch
    stop = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|end|>")]
    started = time.time()
    for begin in range(0, len(todo), batch_size):
        batch = todo[begin : begin + batch_size]
        if not on_battery:
            machine.wait_for_ac_power(label)
        with gpu_lock(f"exp08 {label}", name="batch"):
            encoded = tokenizer([prompts[e["id"]] for e in batch], return_tensors="pt", padding=True,
                                add_special_tokens=False).to(model.device)  # fmt: skip
            output = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id, eos_token_id=stop)  # fmt: skip
            new_tokens = output[:, encoded["input_ids"].shape[1] :].cpu()
            lengths = [
                int(((row != tokenizer.pad_token_id) & ~torch.isin(row, torch.tensor(stop))).sum())
                for row in new_tokens
            ]
            del encoded, output
            models.release_gpu_cache()
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        with open(path, "a") as handle:
            for example, text, length in zip(batch, texts, lengths, strict=True):
                record = {k: v for k, v in example.items() if k != "chat"} | {
                    "output": text.strip(),
                    "new_tokens": length,
                }
                handle.write(json.dumps(record) + "\n")
        if (begin // batch_size) % 10 == 0:
            print(
                f"  {label}: {min(begin + batch_size, len(todo))}/{len(todo)} after {time.time() - started:.0f} s",
                flush=True,
            )


def score(task: str, rows: list[dict]) -> dict:
    """The task's score on a 0-100 scale as the paper reports it, with its parts and a standard error."""
    n = len(rows)
    if task == "medec":
        predicted = [clue_plus.parse_sentence_id(r["output"]) for r in rows]
        hit = np.array([p == r["gold"] for p, r in zip(predicted, rows, strict=True)], float)
        flag = np.array(
            [(p is not None and p >= 0) == (r["gold"] >= 0) for p, r in zip(predicted, rows, strict=True)],
            float,
        )
        with_error = np.array([r["gold"] >= 0 for r in rows])
        return {
            "n": n, "score": 100 * hit.mean(), "standard_error": 100 * hit.std(ddof=1) / np.sqrt(n),
            "correct": int(hit.sum()), "unparsed": sum(p is None for p in predicted),
            "says_no_error": sum(p == -1 for p in predicted),
            "accuracy_on_texts_with_an_error": 100 * hit[with_error].mean(), "texts_with_an_error": int(with_error.sum()),
            "accuracy_on_texts_without_error": 100 * hit[~with_error].mean(),
            "error_detected_or_absence_recognized": 100 * flag.mean(),
        }  # fmt: skip
    if task == "icd10cm":
        hit = np.array([clue_plus.parse_letter(r["output"]) == r["gold"] for r in rows], float)
        levels = {level: hit[[r["level"] == level for r in rows]] for level in clue_plus.ICD10CM_LEVELS}
        by_level = {level: 100 * values.mean() for level, values in levels.items()}
        spread = np.sqrt(sum(values.var(ddof=1) / len(values) for values in levels.values())) / len(levels)
        return {
            "n": n, "score": float(np.mean(list(by_level.values()))), "standard_error": 100 * float(spread),
            "by_level": by_level, "per_level": {level: len(values) for level, values in levels.items()},
            "unparsed": sum(clue_plus.parse_letter(r["output"]) is None for r in rows),
        }  # fmt: skip
    metrics = clue_plus.meqsum_scores([r["output"] for r in rows], [r["reference"] for r in rows])
    per_example = np.mean([metrics[k] for k in metrics], axis=0)
    return {
        "n": n, "score": 100 * float(per_example.mean()), "standard_error": 100 * float(per_example.std(ddof=1) / np.sqrt(n)),
        "metrics": {k: 100 * float(np.mean(v)) for k, v in metrics.items()},
        "mean_new_tokens": float(np.mean([r["new_tokens"] for r in rows])),
        "hit_token_limit": sum(r["new_tokens"] >= SETTINGS["meqsum"][0] for r in rows),
    }  # fmt: skip


def summarize(tag: str) -> dict:
    summary = {}
    for task in TASKS:
        for name in models.MODEL_IDS:
            path = OUT / f"{task}_{name}{tag}.jsonl"
            if rows := answered(path):
                summary.setdefault(task, {})[name] = score(task, rows) | {
                    "paper": clue_plus.PAPER[task][name]
                }
    (OUT / f"summary{tag}.json").write_text(json.dumps(summary, indent=1))
    for task, by_model in summary.items():
        for name, result in by_model.items():
            print(f"{task:<8} {name:<17} n={result['n']:<5} score {result['score']:6.2f} (SE {result['standard_error']:.2f})"
                  f"   paper {result['paper']}")  # fmt: skip
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(models.MODEL_IDS), choices=list(models.MODEL_IDS))
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    parser.add_argument("--icd-sample", type=int, default=1000, help="questions per ICD10CM difficulty level")
    parser.add_argument("--limit", type=int, default=0, help="smoke test: only the first N examples per task")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument(
        "--on-battery", action="store_true", help="do not wait for mains power (short tests only)"
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    tag = f"_limit{args.limit}" if args.limit else ""
    if not args.score_only:
        machine.require_free_disk(DISK_TO_START)
        machine.stop_when_disk_is_low(DISK_FLOOR)
        data = {task: examples_of(task, args.icd_sample) for task in args.tasks}
        if args.limit:
            # evenly spread, so an ICD10CM smoke test touches all three levels
            data = {
                task: rows[:: max(1, len(rows) // args.limit)][: args.limit] for task, rows in data.items()
            }
        tokenizer = models.load_tokenizer("phi")
        for name in args.models:
            if not args.on_battery:
                machine.wait_for_ac_power(name)
            model = models.load_model(name, eager_attention=False)
            for task in args.tasks:
                generate(model, tokenizer, data[task], task, OUT / f"{task}_{name}{tag}.jsonl", f"{task} {name}",
                         on_battery=args.on_battery)  # fmt: skip
            del model
            models.release_gpu_cache()
    summarize(tag)


if __name__ == "__main__":
    main()
