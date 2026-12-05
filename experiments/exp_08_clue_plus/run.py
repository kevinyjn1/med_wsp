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
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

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


def example_scores(task: str, rows: list[dict]) -> dict[str, list]:
    """Per example: "score" on a 0-1 scale (what the task's score averages) and what that score is made of."""
    if task == "meqsum":
        metrics = clue_plus.meqsum_scores([r["output"] for r in rows], [r["reference"] for r in rows])
        return metrics | {"score": [float(x) for x in np.mean(list(metrics.values()), axis=0)]}
    parse = clue_plus.parse_sentence_id if task == "medec" else clue_plus.parse_letter
    answer = [parse(r["output"]) for r in rows]
    return {"answer": answer, "score": [float(a == r["gold"]) for a, r in zip(answer, rows, strict=True)]}


def mean_and_error(values, strata: list | None = None) -> tuple[float, float]:
    """Mean and its standard error. With strata: the mean of the strata's means, every stratum counting equally."""
    values = np.asarray(values, float)
    if strata is None:
        return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))
    groups = [values[np.array(strata) == stratum] for stratum in dict.fromkeys(strata)]
    spread = np.sqrt(sum(group.var(ddof=1) / len(group) for group in groups)) / len(groups)
    return float(np.mean([group.mean() for group in groups])), float(spread)


def strata_of(task: str, rows: list[dict]) -> list | None:
    """ICD10CM is scored as the average over its three difficulty levels; the other tasks over their examples."""
    return [r["level"] for r in rows] if task == "icd10cm" else None


def score(task: str, rows: list[dict], values: dict[str, list]) -> dict:
    """The task's score on a 0-100 scale as the paper reports it, with its parts and a standard error."""
    mean, error = mean_and_error(values["score"], strata_of(task, rows))
    result = {"n": len(rows), "score": 100 * mean, "standard_error": 100 * error}
    hit = np.array(values["score"])
    if task == "medec":
        answer = values["answer"]
        with_error = np.array([r["gold"] >= 0 for r in rows])
        flag = [(a is not None and a >= 0) == (r["gold"] >= 0) for a, r in zip(answer, rows, strict=True)]
        return result | {
            "correct": int(hit.sum()), "unparsed": sum(a is None for a in answer),
            "says_no_error": sum(a == -1 for a in answer),
            "accuracy_on_texts_with_an_error": 100 * float(hit[with_error].mean()),
            "texts_with_an_error": int(with_error.sum()),
            "accuracy_on_texts_without_error": 100 * float(hit[~with_error].mean()),
            "error_detected_or_absence_recognized": 100 * float(np.mean(flag)),
        }  # fmt: skip
    if task == "icd10cm":
        levels = {level: hit[[r["level"] == level for r in rows]] for level in clue_plus.ICD10CM_LEVELS}
        return result | {
            "correct": int(hit.sum()), "unparsed": sum(a is None for a in values["answer"]),
            "by_level": {level: 100 * float(of_level.mean()) for level, of_level in levels.items()},
            "per_level": {level: len(of_level) for level, of_level in levels.items()},
        }  # fmt: skip
    return result | {
        "metrics": {k: 100 * float(np.mean(v)) for k, v in values.items() if k != "score"},
        "mean_new_tokens": float(np.mean([r["new_tokens"] for r in rows])),
        "hit_token_limit": sum(r["new_tokens"] >= SETTINGS["meqsum"][0] for r in rows),
    }  # fmt: skip


def against_base(task: str, rows: list[dict], base: list[float], other: list[float]) -> dict:
    """A model's score minus the base model's on the same examples, with the standard error of that difference."""
    difference = np.array(other) - np.array(base)
    mean, error = mean_and_error(difference, strata_of(task, rows))
    result = {"difference": 100 * mean, "standard_error": 100 * error}
    if task != "meqsum":  # right or wrong per example: how many examples change sides
        gained, lost = int((difference > 0).sum()), int((difference < 0).sum())
        p = float(binomtest(gained, gained + lost, 0.5).pvalue) if gained + lost else 1.0
        result |= {"right_where_base_is_wrong": gained, "wrong_where_base_is_right": lost, "sign_test_p": p}
    return result


def write_table(task: str, tag: str, rows: dict[str, list[dict]], values: dict[str, dict[str, list]]) -> None:
    """One line per example with every model's answer and score, for the models that answered all examples."""
    names = list(rows)
    first = rows[names[0]]
    given = [k for k in first[0] if k not in ("output", "new_tokens")]  # id, gold or reference, level, ...
    answer = "answer" if task != "meqsum" else None
    header = given + [f"{name}_{column}" for name in names for column in ("output", *values[name])]
    with open(OUT / f"{task}_per_example{tag}.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for i, example in enumerate(first):
            line = [example[k] for k in given]
            for name in names:
                line.append(rows[name][i]["output"])
                line += [
                    values[name][column][i] if column == answer else round(values[name][column][i], 4)
                    for column in values[name]
                ]
            writer.writerow(line)


def summarize(tag: str, base: str = "phi") -> dict:
    """Scores per task and model, each medical model against the base model, and the per-example tables."""
    summary = {}
    for task in TASKS:
        rows = {name: answered(OUT / f"{task}_{name}{tag}.jsonl") for name in models.MODEL_IDS}
        rows = {name: sorted(of_model, key=lambda r: r["id"]) for name, of_model in rows.items() if of_model}
        values = {name: example_scores(task, of_model) for name, of_model in rows.items()}
        for name, of_model in rows.items():
            summary.setdefault(task, {})[name] = score(task, of_model, values[name]) | {
                "paper": clue_plus.PAPER[task][name]
            }
        ids = {name: [r["id"] for r in of_model] for name, of_model in rows.items()}
        complete = {name: of_model for name, of_model in rows.items() if ids[name] == ids.get(base)}
        for name in complete:
            if name != base:
                summary[task][name]["against_" + base] = against_base(
                    task, complete[base], values[base]["score"], values[name]["score"]
                ) | {"paper_difference": round(clue_plus.PAPER[task][name] - clue_plus.PAPER[task][base], 1)}
        if complete:
            write_table(task, tag, complete, values)
    (OUT / f"summary{tag}.json").write_text(json.dumps(summary, indent=1))
    for task, by_model in summary.items():
        for name, result in by_model.items():
            line = (f"{task:<8} {name:<17} n={result['n']:<5} score {result['score']:6.2f} (SE {result['standard_error']:.2f})"
                    f"   paper {result['paper']}")  # fmt: skip
            if versus := result.get("against_" + base):
                line += (f"   against {base}: {versus['difference']:+.2f} (SE {versus['standard_error']:.2f}),"
                         f" paper {versus['paper_difference']:+.1f}")  # fmt: skip
            print(line)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["phi", "mediphi", "mediphi_instruct"],
                        choices=list(models.MODEL_IDS))  # fmt: skip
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
