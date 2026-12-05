"""EXP-09 after an Astra session: the submitted edit and its controls on the held-out questions.

    python experiments/exp_09_icd10_transfer/evaluate.py --name mediphi1 --donor mediphi

Every variant is Phi-3.5 with some of its weights changed, scored on the same held-out ICD-10 questions (codes the
session never saw) and compared with the unedited model on those questions:

  edit            the tensors Astra submitted (`work/edited`), or another folder of the session given with --edit
  control_astra   the random control Astra built during the session, if it saved one (`--astra-control`)
  control_<seed>  random controls built here: as many changed weights as the edit, drawn at random among all the
                  weights in scope where the donor differs from the base, moved by the same factor as the edit
  blend           every weight in scope moved toward the donor by one small factor, chosen so that the total
                  squared change equals the edit's (a faint copy of everything against a full copy of a part)

The unedited model and the donor on these questions come from `run.py` (the session's final evaluation and the
`held-out` step). The guardrail is the MedQA test split with the chat prompt, unedited against edit.

An edit of the form base + factor * (donor - base) on some weights is what the controls copy; the factor is
measured from the submitted tensors. Scoring resumes from its files.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from wsp import icd10, machine, medqa, models
from wsp.checkpoints import Checkpoint
from wsp.gpu_lock import gpu_lock
from wsp.lab import FROZEN

HERE = Path(__file__).resolve().parent
OUT = HERE / "processed"
SEED = 0
HELD_OUT_PER_LEVEL = 2000
CHUNK = 512
DISK_FLOOR_GB = 2.5
CONTROL_SEEDS = (1, 2)


def as_checkpoint_values(tensor: torch.Tensor) -> torch.Tensor:
    """Round like a saved checkpoint (bfloat16), as the edit lab does with every edit before it runs."""
    return tensor.to(torch.float32).to(torch.bfloat16)


def allocate(total: int, counts: dict[str, int]) -> dict[str, int]:
    """Split `total` over the names in proportion to `counts` (largest remainders), never above a count."""
    available = sum(counts.values())
    if total > available:
        raise ValueError(f"cannot place {total:,} changed weights in {available:,} eligible ones")
    exact = {name: total * count / available for name, count in counts.items()}
    quota = {name: int(value) for name, value in exact.items()}
    by_remainder = sorted(counts, key=lambda name: exact[name] - quota[name], reverse=True)
    for name in by_remainder[: total - sum(quota.values())]:
        quota[name] += 1
    return quota


def random_part(base: torch.Tensor, donor: torch.Tensor, quota: int, factor: float,
                rng: np.random.Generator) -> torch.Tensor:  # fmt: skip
    """`base` with `quota` of the entries where the donor differs moved to base + factor * (donor - base)."""
    base32, donor32 = base.to(torch.float32), donor.to(torch.float32)
    eligible = torch.nonzero((donor32 != base32).flatten(), as_tuple=False)[:, 0]
    if quota > len(eligible):
        raise ValueError(f"quota {quota:,} above the {len(eligible):,} entries that differ")
    chosen = eligible[torch.from_numpy(rng.permutation(len(eligible))[:quota])]
    new = base32.clone().flatten()
    new[chosen] = base32.flatten()[chosen] + factor * (donor32.flatten()[chosen] - base32.flatten()[chosen])
    return new.reshape(base.shape)


def describe_edit(edit: dict[str, np.ndarray], base: Checkpoint, donor: Checkpoint) -> dict:
    """Size of an edit and how well it is base + factor * (donor - base) on the weights it changes."""
    tensors, changed, squared, dot, donor_squared, off_donor = [], 0, 0.0, 0.0, 0.0, 0.0
    for name, array in edit.items():
        old, far = base.get(name).to(torch.float32), donor.get(name).to(torch.float32)
        new = as_checkpoint_values(torch.from_numpy(np.array(array))).to(torch.float32)
        moved = new != as_checkpoint_values(old).to(torch.float32)
        delta, gap = (new - old)[moved], (far - old)[moved]
        tensors.append({"name": name, "entries": old.numel(), "entries_changed": int(moved.sum()),
                        "relative_change": float((new - old).norm() / old.norm())})  # fmt: skip
        changed += int(moved.sum())
        squared += float((new - old).pow(2).sum())
        dot += float((delta * gap).sum())
        donor_squared += float(gap.pow(2).sum())
    factor = dot / donor_squared if donor_squared else 0.0
    for name, array in edit.items():  # how much of the change is not along donor - base
        old, far = base.get(name).to(torch.float32), donor.get(name).to(torch.float32)
        new = as_checkpoint_values(torch.from_numpy(np.array(array))).to(torch.float32)
        moved = new != as_checkpoint_values(old).to(torch.float32)
        off_donor += float(((new - old)[moved] - factor * (far - old)[moved]).pow(2).sum())
    return {"tensors": tensors, "entries_changed": changed, "squared_change": squared, "factor": factor,
            "share_of_change_not_along_the_donor": off_donor / squared if squared else 0.0}  # fmt: skip


def in_scope(base: Checkpoint) -> list[str]:
    return [name for name in base.names() if name.startswith("model.layers.") and name not in FROZEN]


def control_tensors(base: Checkpoint, donor: Checkpoint, changed: int, factor: float,
                    seed: int) -> Iterator[tuple[str, torch.Tensor]]:  # fmt: skip
    """A random control, one tensor at a time: `changed` weights in scope, moved by `factor` toward the donor."""
    names = in_scope(base)
    counts = {name: int((as_checkpoint_values(donor.get(name)) != as_checkpoint_values(base.get(name))).sum())
              for name in names}  # fmt: skip
    quota = allocate(changed, counts)
    rng = np.random.default_rng(seed)
    for name in names:
        if quota[name]:
            yield name, random_part(base.get(name), donor.get(name), quota[name], factor, rng)


def blend_tensors(
    base: Checkpoint, donor: Checkpoint, squared_change: float
) -> Iterator[tuple[str, torch.Tensor]]:
    """Every tensor in scope moved toward the donor by one factor that gives the edit's total squared change."""
    names = in_scope(base)
    total = sum(
        float((donor.get(n).to(torch.float32) - base.get(n).to(torch.float32)).pow(2).sum()) for n in names
    )
    strength = (squared_change / total) ** 0.5
    for name in names:
        old = base.get(name).to(torch.float32)
        yield name, old + strength * (donor.get(name).to(torch.float32) - old)


def folder_tensors(folder: Path) -> Iterator[tuple[str, torch.Tensor]]:
    for path in sorted(folder.glob("*.npy")):
        yield path.name[: -len(".npy")], torch.from_numpy(np.load(path, mmap_mode="r")[...].copy())


def put(model, tensors: Iterator[tuple[str, torch.Tensor]]) -> list[str]:
    """Write tensors into the model, rounded like a checkpoint. Returns the names written."""
    params, written = dict(model.named_parameters()), []
    with torch.no_grad():
        for name, tensor in tensors:
            params[name].copy_(as_checkpoint_values(tensor).to(params[name].device, params[name].dtype))
            written.append(name)
    return written


def restore(model, names: list[str], base: Checkpoint) -> None:
    put(model, ((name, base.get(name)) for name in names))


def score(model, tokenizer, items: list[dict], path: Path, style: str) -> list[dict]:
    """Results of the model as it is now on every item; saved every CHUNK questions, resumes from the file."""
    done = {r["id"]: r for r in medqa.load_jsonl(path)} if path.exists() else {}
    todo, start = [item for item in items if item["id"] not in done], time.time()
    for begin in range(0, len(todo), CHUNK):
        chunk = todo[begin : begin + CHUNK]
        machine.wait_for_ac_power(f"exp09 {path.stem}")
        with gpu_lock(f"exp09 {path.stem}", name="batch"):
            records = medqa.evaluate(model, tokenizer, chunk, 16, progress=False, style=style)
        with open(path, "a") as handle:
            handle.writelines(json.dumps(r) + "\n" for r in records)
        done.update({r["id"]: r for r in records})
        print(
            f"  {path.stem}: {begin + len(chunk):,}/{len(todo):,} after {time.time() - start:.0f} s",
            flush=True,
        )
    return [done[item["id"]] for item in items]


def complete(path: Path, items: list[dict]) -> bool:
    return path.exists() and {r["id"] for r in medqa.load_jsonl(path)} >= {item["id"] for item in items}


def against(items: list[dict], original: list[dict], variant: list[dict], donor: list[dict] | None) -> dict:
    """A variant against the unedited model on the same questions; levels count equally where there are levels."""
    before = np.array([r["correct"] for r in original])
    after = np.array([r["correct"] for r in variant])
    levels = sorted({item.get("level", "all") for item in items})
    of_level = {level: np.array([item.get("level", "all") == level for item in items]) for level in levels}
    change = after.astype(float) - before.astype(float)
    spread = np.sqrt(sum(change[m].var(ddof=1) / m.sum() for m in of_level.values())) / len(levels)
    result = {
        "n": len(items), "accuracy": 100 * float(np.mean([after[m].mean() for m in of_level.values()])),
        "original_accuracy": 100 * float(np.mean([before[m].mean() for m in of_level.values()])),
        "difference": 100 * float(np.mean([change[m].mean() for m in of_level.values()])),
        "standard_error": 100 * float(spread),
        "wrong_to_right": int((after & ~before).sum()), "right_to_wrong": int((~after & before).sum()),
        "by_level": {level: 100 * float(after[m].mean()) for level, m in of_level.items()},
    }  # fmt: skip
    if donor is not None:
        best = np.array([r["correct"] for r in donor])
        failed, gain = (
            ~before & best,
            float(np.mean([(best[m].mean() - before[m].mean()) for m in of_level.values()])),
        )
        result |= {
            "share_of_donor_gain": result["difference"] / (100 * gain) if gain else None,
            "failed_cases": int(failed.sum()), "failed_cases_fixed": int((failed & after).sum()),
            "donor_also_wrong": int((~before & ~best).sum()),
            "donor_also_wrong_fixed": int((~before & ~best & after).sum()),
        }  # fmt: skip
    return result


def between(items: list[dict], first: list[dict], second: list[dict]) -> dict:
    """Accuracy of `first` minus `second` on the same questions (levels count equally), with its standard error."""
    change = np.array([r["correct"] for r in first], float) - np.array([r["correct"] for r in second], float)
    levels = sorted({item.get("level", "all") for item in items})
    of_level = [np.array([item.get("level", "all") == level for item in items]) for level in levels]
    spread = np.sqrt(sum(change[m].var(ddof=1) / m.sum() for m in of_level)) / len(levels)
    return {
        "difference": 100 * float(np.mean([change[m].mean() for m in of_level])),
        "standard_error": 100 * float(spread),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="session folder under raw/")
    parser.add_argument("--donor", default="mediphi")
    parser.add_argument(
        "--edit", default="edited", help="folder under the session's work/ that holds the edit"
    )
    parser.add_argument("--astra-control", default="", help="folder under work/ with the control Astra built")
    parser.add_argument("--only", nargs="+", default=None, help="score only these variants")
    args = parser.parse_args()

    run, tag = HERE / "raw" / args.name, f"{args.name}_{args.edit}"
    edit = {
        p.name[: -len(".npy")]: np.load(p, mmap_mode="r")
        for p in sorted((run / "work" / args.edit).glob("*.npy"))
    }
    if not edit:
        raise SystemExit(f"no tensors in {run / 'work' / args.edit}: nothing to evaluate")
    machine.stop_when_disk_is_low(DISK_FLOOR_GB)
    base, donor = Checkpoint("phi"), Checkpoint(args.donor)
    described = describe_edit(edit, base, donor)
    total = sum(base.get(name).numel() for name in base.names())
    print(f"edit: {len(edit)} tensors, {described['entries_changed']:,} weights changed "
          f"({100 * described['entries_changed'] / total:.2f} % of the model), factor {described['factor']:.3f}, "
          f"{100 * described['share_of_change_not_along_the_donor']:.2f} % of the change not along the donor", flush=True)  # fmt: skip

    def edit_tensors() -> Iterator[tuple[str, torch.Tensor]]:
        return ((name, torch.from_numpy(np.array(array))) for name, array in edit.items())

    variants = {"edit": edit_tensors}
    if args.astra_control:
        variants["control_astra"] = lambda: folder_tensors(run / "work" / args.astra_control)
    for seed in CONTROL_SEEDS:
        variants[f"control_{seed}"] = lambda seed=seed: control_tensors(
            base, donor, described["entries_changed"], described["factor"], seed
        )
    variants["blend"] = lambda: blend_tensors(base, donor, described["squared_change"])
    if args.only:
        variants = {name: build for name, build in variants.items() if name in args.only}

    held_out, medqa_test = icd10.sample("held_out", HELD_OUT_PER_LEVEL, SEED), medqa.load_medqa("test")
    files = {name: OUT / f"held_out_{tag}_{name}.jsonl" for name in variants}
    guard = {who: OUT / f"medqa_test_{tag}_{who}.jsonl" for who in ("original", "edit")}
    original_path = OUT / "held_out_phi.jsonl"
    # The session's own final evaluation has already scored the submitted edit on these questions: reuse it.
    session_eval = run / "final_eval_per_question.jsonl"
    if args.edit == "edited" and "edit" in files and not files["edit"].exists() and session_eval.exists():
        rows = medqa.load_jsonl(session_eval)
        if [row["id"] for row in rows] == [item["id"] for item in held_out]:
            medqa.save_jsonl([row["icd10"]["edited"] for row in rows], files["edit"])
    pending = [name for name in variants if not complete(files[name], held_out)]
    if (
        pending
        or not all(complete(p, medqa_test) for p in guard.values())
        or not complete(original_path, held_out)
    ):
        tokenizer, model = models.load_tokenizer("phi"), models.load_model("phi")
        score(model, tokenizer, held_out, original_path, "icd10")
        score(model, tokenizer, medqa_test, guard["original"], "chat")
        for name in pending:
            written = put(model, variants[name]())
            print(f"{name}: {len(written)} tensors written", flush=True)
            score(model, tokenizer, held_out, files[name], "icd10")
            restore(model, written, base)
        if not complete(
            guard["edit"], medqa_test
        ):  # the guardrail, also when the edit's held-out file was reused
            written = put(model, edit_tensors())
            score(model, tokenizer, medqa_test, guard["edit"], "chat")
            restore(model, written, base)
        del model
        models.release_gpu_cache()
    donor_path = OUT / f"held_out_{args.donor}.jsonl"
    if not complete(donor_path, held_out):
        tokenizer, model = models.load_tokenizer("phi"), models.load_model(args.donor)
        score(model, tokenizer, held_out, donor_path, "icd10")
        del model

    def ordered(path: Path, items: list[dict]) -> list[dict]:
        by_id = {r["id"]: r for r in medqa.load_jsonl(path)}
        return [by_id[item["id"]] for item in items]

    original, best = ordered(original_path, held_out), ordered(donor_path, held_out)
    summary = {
        "session": args.name, "donor": args.donor, "edit_folder": args.edit,
        "edit": described | {"share_of_weights_changed": described["entries_changed"] / total},
        "held_out": {"donor": against(held_out, original, best, None)}
        | {name: against(held_out, original, ordered(path, held_out), best) for name, path in files.items()
           if complete(path, held_out)},
    }  # fmt: skip
    if complete(files.get("edit", Path("missing")), held_out):
        mine = ordered(files["edit"], held_out)
        others = {name: ordered(path, held_out) for name, path in files.items()
                  if name != "edit" and complete(path, held_out)}  # fmt: skip
        summary["edit_minus"] = {name: between(held_out, mine, rows) for name, rows in others.items()}
        randoms = [rows for name, rows in others.items() if name.startswith("control")]
        if randoms:  # against the average of the random controls, question by question
            average = [
                {"correct": float(np.mean([rows[i]["correct"] for rows in randoms]))}
                for i in range(len(mine))
            ]
            summary["edit_minus"]["mean_of_random_controls"] = between(held_out, mine, average)
        summary["edit_minus"]["half_of_donor_gain"] = between(
            held_out, mine,
            [{"correct": (a["correct"] + b["correct"]) / 2} for a, b in zip(original, best, strict=True)],
        )  # fmt: skip
    if all(complete(p, medqa_test) for p in guard.values()):
        summary["medqa_test_chat"] = against(
            medqa_test, ordered(guard["original"], medqa_test), ordered(guard["edit"], medqa_test), None
        )
    (OUT / f"evaluation_{tag}.json").write_text(json.dumps(summary, indent=1))
    for name, row in summary["held_out"].items():
        extra = "" if "failed_cases" not in row else (
            f" | {100 * row['share_of_donor_gain']:.0f} % of the donor's gain | failed cases fixed "
            f"{row['failed_cases_fixed']}/{row['failed_cases']}")  # fmt: skip
        print(f"{name:<14} {row['accuracy']:6.2f}  {row['difference']:+5.2f} (SE {row['standard_error']:.2f})  "
              f"fixed {row['wrong_to_right']} broken {row['right_to_wrong']}{extra}", flush=True)  # fmt: skip
    for name, row in summary.get("edit_minus", {}).items():
        print(f"edit minus {name:<26} {row['difference']:+5.2f} (SE {row['standard_error']:.2f})", flush=True)
    if "medqa_test_chat" in summary:
        row = summary["medqa_test_chat"]
        print(f"MedQA test, chat prompt: {row['original_accuracy']:.2f} -> {row['accuracy']:.2f} "
              f"({row['difference']:+.2f}, SE {row['standard_error']:.2f})", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
