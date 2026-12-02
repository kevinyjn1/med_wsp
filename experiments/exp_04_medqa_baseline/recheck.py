"""Score one split again and compare every record with the stored one.

A check of the whole scoring stack (model loading, libraries, prompt, batching): the stored files of EXP-04 are
the reference, and a change that is meant to leave the numbers alone must reproduce them. Nothing is written.

Usage:  python experiments/exp_04_medqa_baseline/recheck.py --model phi --split dev --style bare
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from wsp import machine, medqa, models
from wsp.gpu_lock import gpu_lock

OUT = Path(__file__).resolve().parent / "processed"


def compare(stored: list[dict], fresh: list[dict]) -> dict:
    """How far the fresh records are from the stored ones. Log-probabilities are stored with four decimals."""
    assert [r["id"] for r in stored] == [r["id"] for r in fresh]
    logprobs = np.abs(
        np.array([r["letter_logprobs"] for r in stored]) - np.array([r["letter_logprobs"] for r in fresh])
    )
    margins = np.abs(np.array([r["margin"] for r in stored]) - np.array([r["margin"] for r in fresh]))
    return {
        "n": len(stored),
        "identical_records": sum(a == b for a, b in zip(stored, fresh, strict=True)),
        "same_prediction": sum(a["pred"] == b["pred"] for a, b in zip(stored, fresh, strict=True)),
        "largest_logprob_difference": float(logprobs.max()),
        "largest_margin_difference": float(margins.max()),
        "stored_correct": sum(r["correct"] for r in stored),
        "fresh_correct": sum(r["correct"] for r in fresh),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="phi", choices=list(models.MODEL_IDS))
    parser.add_argument("--split", default="dev")
    parser.add_argument("--style", default="bare", choices=medqa.STYLES)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    stored = medqa.load_jsonl(
        OUT / f"{'bare_' if args.style == 'bare' else ''}{args.model}_{args.split}.jsonl"
    )
    items = medqa.load_medqa(args.split)[: len(stored)]
    machine.stop_when_disk_is_low(2.5)
    start = time.time()
    with gpu_lock(f"exp04 recheck {args.model} {args.split}", name="batch"):
        model = models.load_model(args.model)
        fresh = medqa.evaluate(
            model,
            models.load_tokenizer("phi"),
            items,
            batch_size=args.batch_size,
            progress=False,
            style=args.style,
        )
    result = compare(stored, fresh) | {
        "model": args.model, "split": args.split, "style": args.style, "seconds": round(time.time() - start),
    }  # fmt: skip
    print(json.dumps(result, indent=1))
    if result["identical_records"] != result["n"]:
        raise SystemExit("the fresh scores differ from the stored ones")


if __name__ == "__main__":
    main()
