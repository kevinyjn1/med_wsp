"""EXP-09: Astra moves a medical model's advantage on ICD-10 code questions into Phi-3.5 by copying weights.

Protocol: `.plans/icd10-weight-transfer-protocol.md`. Filippos Bellos, relayed on 2026-12-02: "give the models to
astra and especially the failed cases". The researcher on 2026-12-04: Astra copies weights to fix the failed
cases, ICD-10 questions only, and it starts without a scripted map of the layers.

Three steps, each resumable:

    python experiments/exp_09_icd10_transfer/run.py prepare --donor mediphi
        Draws the practice questions (shown to Astra) and the held-out questions (never shown), whose codes do
        not overlap, scores Phi-3.5 and the donor on the practice questions, and checks that letter scoring
        agrees with the generated answers of EXP-08.
    python experiments/exp_09_icd10_transfer/run.py astra --name mediphi1 --donor mediphi
        The Astra session (wsp/lab.py, wsp/lab_session.py), then the submitted edit against the unedited model
        on the held-out questions.
    python experiments/exp_09_icd10_transfer/run.py held-out --donor mediphi
        Phi-3.5 and the donor on the held-out questions (the donor's advantage there).

Scoring: the chat prompt of EXP-08 with three solved examples, one forward pass, the letter among A to D with the
highest next-token probability.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from wsp import icd10, machine, medqa, models
from wsp.gpu_lock import gpu_lock
from wsp.lab_session import failed_cases, final_evaluation, run_icd10_transfer_session

HERE = Path(__file__).resolve().parent
OUT = HERE / "processed"
EXP08 = REPO / "experiments" / "exp_08_clue_plus" / "processed" / "icd10cm_per_example.csv"
SEED = 0
PER_LEVEL = {"practice": 1500, "held_out": 2000}  # questions of each difficulty level
CHUNK = 512  # questions scored between two saves
DISK_FLOOR_GB = 2.5
MIN_PRACTICE_GAIN = (
    3.0  # points; with a smaller donor advantage on the practice questions the session does not start
)


def questions(side: str) -> list[dict]:
    return icd10.sample(side, PER_LEVEL[side], SEED)


def score(name: str, items: list[dict], path: Path) -> list[dict]:
    """One model's result on every item, in the order of `items`. Saved every CHUNK questions; resumes."""
    done = {r["id"]: r for r in medqa.load_jsonl(path)} if path.exists() else {}
    todo = [item for item in items if item["id"] not in done]
    if todo:
        machine.wait_for_ac_power(f"exp09 {path.stem}")
        tokenizer, model = models.load_tokenizer("phi"), models.load_model(name)
        start = time.time()
        for begin in range(0, len(todo), CHUNK):
            chunk = todo[begin : begin + CHUNK]
            machine.wait_for_ac_power(f"exp09 {path.stem}")
            with gpu_lock(f"exp09 {path.stem}", name="batch"):
                records = medqa.evaluate(model, tokenizer, chunk, 16, progress=False, style="icd10")
            with open(path, "a") as handle:
                handle.writelines(json.dumps(r) + "\n" for r in records)
            done.update({r["id"]: r for r in records})
            print(
                f"  {path.stem}: {begin + len(chunk):,}/{len(todo):,} after {time.time() - start:.0f} s",
                flush=True,
            )
        del model
        models.release_gpu_cache()
    return [done[item["id"]] for item in items]


def level_mean(items: list[dict], records: list[dict]) -> dict:
    """Accuracy per difficulty level and their mean (the benchmark's score), in percent."""
    by_level = {
        level: 100 * float(np.mean([r["correct"] for i, r in zip(items, records, strict=True) if i["level"] == level]))
        for level in icd10.LEVELS
    }  # fmt: skip
    return {"score": float(np.mean(list(by_level.values()))), "by_level": by_level, "n": len(items),
            "correct": sum(r["correct"] for r in records)}  # fmt: skip


def agreement_with_exp08(per_level: int = 200) -> dict:
    """Letter scoring against the answers Phi-3.5 generated in EXP-08, on the first questions of each level."""
    with open(EXP08, newline="") as handle:
        generated = {row["id"]: row["phi_answer"] for row in csv.DictReader(handle)}
    items = []
    for level in icd10.LEVELS:
        rows = icd10._split(level, "test")
        index = {f"icd10cm_{level}_{qid}": i for i, qid in enumerate(rows["question_id"])}
        wanted = [i for i in generated if i.startswith(f"icd10cm_{level}_")][:per_level]
        items += [icd10.as_item(rows[index[i]], level) for i in wanted]
    records = score("phi", items, OUT / "agreement_phi.jsonl")
    parsed = [(generated[r["id"]], r["pred"]) for r in records if generated[r["id"]] in medqa.LETTERS]
    return {"questions": len(items), "generated_answer_is_a_letter": len(parsed),
            "same_letter": sum(a == b for a, b in parsed)}  # fmt: skip


def prepare(donor: str) -> None:
    OUT.mkdir(exist_ok=True)
    machine.stop_when_disk_is_low(DISK_FLOOR_GB)
    practice = questions("practice")
    summary = {"seed": SEED, "per_level": PER_LEVEL, "agreement_with_exp08": agreement_with_exp08()}
    print("agreement with EXP-08:", summary["agreement_with_exp08"], flush=True)
    results = {name: score(name, practice, OUT / f"practice_{name}.jsonl") for name in ("phi", donor)}
    cases = failed_cases(results["phi"], results[donor])
    summary["practice"] = {name: level_mean(practice, rows) for name, rows in results.items()}
    summary["practice"]["failed_cases"] = len(cases["base_wrong_donor_right"])
    summary["practice"]["reverse_cases"] = len(cases["base_right_donor_wrong"])
    (OUT / f"prepare_{donor}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["practice"], indent=1), flush=True)


def held_out(donor: str) -> None:
    machine.stop_when_disk_is_low(DISK_FLOOR_GB)
    items = questions("held_out")
    results = {name: score(name, items, OUT / f"held_out_{name}.jsonl") for name in ("phi", donor)}
    cases = failed_cases(results["phi"], results[donor])
    summary = {name: level_mean(items, rows) for name, rows in results.items()}
    summary["failed_cases"] = len(cases["base_wrong_donor_right"])
    summary["reverse_cases"] = len(cases["base_right_donor_wrong"])
    (OUT / f"held_out_{donor}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


def astra(name: str, donor: str, budget: int, effort: str, eval_only: bool) -> None:
    run_dir = HERE / "raw" / name
    practice = questions("practice")
    results = {
        "original": medqa.load_jsonl(OUT / "practice_phi.jsonl"),
        "donor": medqa.load_jsonl(OUT / f"practice_{donor}.jsonl"),
    }
    for rows in results.values():  # the files are appended chunk by chunk, so bring them into question order
        by_id = {r["id"]: r for r in rows}
        rows[:] = [by_id[item["id"]] for item in practice]
    gain = (
        level_mean(practice, results["donor"])["score"] - level_mean(practice, results["original"])["score"]
    )
    if gain < MIN_PRACTICE_GAIN:  # the protocol's rule: stop and ask the researcher
        raise SystemExit(f"the donor's advantage on the practice questions is {gain:.2f} points, under "
                         f"{MIN_PRACTICE_GAIN}: not starting the session")  # fmt: skip
    if not eval_only:
        state = run_icd10_transfer_session(run_dir, donor=donor, budget=budget, effort=effort, practice=practice,
                                           results=results)  # fmt: skip
        print(f"session: done={state.done} turns={state.turn} runs={state.runs} handoffs={state.handoffs} "
              f"failures={state.failures} wall={state.wall_s:.0f}s", flush=True)  # fmt: skip
        if not state.done:
            return
    result = final_evaluation(run_dir, questions("held_out"), styles=("icd10",))
    print(json.dumps(result["by_prompt"], indent=1), flush=True)
    print("share of weights changed:", round(result["share_of_weights_changed"], 6), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("prepare", "astra", "held-out"))
    parser.add_argument("--donor", default="mediphi", choices=[m for m in models.MODEL_IDS if m != "phi"])
    parser.add_argument("--name", help="astra: name of the session folder under raw/")
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--effort", default="xhigh")
    parser.add_argument("--eval-only", action="store_true", help="astra: only score the submitted edit")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.donor)
    elif args.step == "held-out":
        held_out(args.donor)
    else:
        if not args.name:
            parser.error("astra needs --name")
        astra(args.name, args.donor, args.budget, args.effort, args.eval_only)


if __name__ == "__main__":
    main()
