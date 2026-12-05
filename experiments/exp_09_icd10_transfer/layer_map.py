"""EXP-09, the layer map: where a donor's ICD-10 advantage sits, one part of one layer at a time.

    python experiments/exp_09_icd10_transfer/layer_map.py --donor mediphi_medcode

For each of the 32 layers, its attention weights or its MLP weights (each with the norm in front of it) are copied
from the donor into Phi-3.5, and the model is scored on a fixed sample of practice questions. The sample is drawn
at random, not by outcome, so a part's gain can be read against the donor's own gain on the same questions. One
line per part is written to `processed/layer_map_<donor>.jsonl`; the run resumes from that file.

The practice questions are the ones Astra saw; the held-out questions are not touched here.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from wsp import icd10, machine, medqa, models
from wsp.checkpoints import Checkpoint
from wsp.gpu_lock import gpu_lock
from wsp.patching import layer_tensor_names, restore_weights, write_weights

OUT = HERE / "processed"
SEED, PRACTICE_PER_LEVEL = 0, 1500
SAMPLE_PER_LEVEL, SAMPLE_SEED = 128, 7
PARTS = ("attn", "mlp")
DISK_FLOOR_GB = 2.5


def sample_questions() -> list[dict]:
    """The same questions for every donor: a seeded draw from each level of the practice questions."""
    practice = icd10.sample("practice", PRACTICE_PER_LEVEL, SEED)
    picked = []
    for level in icd10.LEVELS:
        of_level = [item for item in practice if item["level"] == level]
        picked += random.Random(f"{SAMPLE_SEED}-{level}").sample(of_level, SAMPLE_PER_LEVEL)
    return picked


def compare(items: list[dict], before: list[dict], after: list[dict]) -> dict:
    """Accuracy (mean of the levels) and the margin of the correct letter, after against before, paired."""
    levels = [np.array([item["level"] == level for item in items]) for level in icd10.LEVELS]

    def level_mean(values: np.ndarray) -> float:
        return float(np.mean([values[m].mean() for m in levels]))

    def level_error(values: np.ndarray) -> float:
        return float(np.sqrt(sum(values[m].var(ddof=1) / m.sum() for m in levels)) / len(levels))

    right_before = np.array([r["correct"] for r in before])
    right_after = np.array([r["correct"] for r in after])
    accuracy = right_after.astype(float) - right_before.astype(float)
    margin = np.array([r["margin"] for r in after]) - np.array([r["margin"] for r in before])
    return {
        "accuracy": 100 * level_mean(right_after.astype(float)),
        "accuracy_change": 100 * level_mean(accuracy), "accuracy_change_se": 100 * level_error(accuracy),
        "margin_change": level_mean(margin), "margin_change_se": level_error(margin),
        "wrong_to_right": int((right_after & ~right_before).sum()),
        "right_to_wrong": int((~right_after & right_before).sum()),
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--donor", required=True, choices=[m for m in models.MODEL_IDS if m != "phi"])
    parser.add_argument(
        "--factor", type=float, default=1.0, help="base + factor * (donor - base); 1 is a copy"
    )
    args = parser.parse_args()
    machine.stop_when_disk_is_low(DISK_FLOOR_GB)
    tag = args.donor if args.factor == 1.0 else f"{args.donor}_x{args.factor:g}"
    path = OUT / f"layer_map_{tag}.jsonl"
    done = {(r["layer"], r["part"]): r for r in medqa.load_jsonl(path)} if path.exists() else {}
    items = sample_questions()
    by_id = {r["id"]: r for r in medqa.load_jsonl(OUT / f"practice_{args.donor}.jsonl")}
    donor_results = [by_id[item["id"]] for item in items]
    base, donor = Checkpoint("phi"), Checkpoint(args.donor)
    tokenizer, model = models.load_tokenizer("phi"), models.load_model("phi")

    def score(label: str) -> list[dict]:
        machine.wait_for_ac_power(f"exp09 layer map {label}")
        with gpu_lock(f"exp09 layer map {label}", name="batch"):
            return medqa.evaluate(model, tokenizer, items, 16, progress=False, style="icd10")

    unedited = score("unedited")
    whole = compare(items, unedited, donor_results)
    if ("donor", "all") not in done:
        record = {"layer": "donor", "part": "all", "factor": args.factor, "questions": len(items)} | whole
        with open(path, "a") as handle:
            handle.write(json.dumps(record) + "\n")
    print(f"donor on the {len(items)} sample questions: accuracy {whole['accuracy']:.2f} "
          f"({whole['accuracy_change']:+.2f}), margin {whole['margin_change']:+.3f}", flush=True)  # fmt: skip
    start = time.time()
    for layer in range(model.config.num_hidden_layers):
        for part in PARTS:
            if (layer, part) in done:
                continue
            names = layer_tensor_names(layer, part)
            written = write_weights(model, (
                (name, base.get(name).float() + args.factor * (donor.get(name).float() - base.get(name).float()))
                for name in names
            ))  # fmt: skip
            result = compare(items, unedited, score(f"layer {layer} {part}"))
            restore_weights(model, written, base)
            record = (
                {"layer": layer, "part": part, "factor": args.factor, "questions": len(items)}
                | result
                | {
                    "share_of_donor_accuracy_gain": result["accuracy_change"] / whole["accuracy_change"],
                    "share_of_donor_margin_gain": result["margin_change"] / whole["margin_change"],
                }
            )
            with open(path, "a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(f"layer {layer:>2} {part:<4} accuracy {result['accuracy_change']:+6.2f} "
                  f"(SE {result['accuracy_change_se']:.2f})  margin {result['margin_change']:+.3f} "
                  f"(SE {result['margin_change_se']:.3f})  after {time.time() - start:.0f} s", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
