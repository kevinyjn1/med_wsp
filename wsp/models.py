"""Model loading helpers shared by the experiments."""

from __future__ import annotations

import glob
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# transformers reads the weight files with four threads unless this is set. On 2026-12-04 a model load hung
# for an hour inside that threaded read: two threads deadlocked in the safetensors library (one held the
# interpreter lock while waiting for the other's one-time initialization, which needed that lock to finish).
# One thread reads the same tensors, a few seconds slower, and cannot deadlock.
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

MODEL_IDS = {
    "phi": "microsoft/Phi-3.5-mini-instruct",
    "mediphi": "microsoft/MediPhi",
    "mediphi_instruct": "microsoft/MediPhi-Instruct",
    # The medical-coding specialist (ICD-9, ICD-10, ATC code lists), one of the five experts merged into MediPhi.
    "mediphi_medcode": "microsoft/MediPhi-MedCode",
}


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def release_gpu_cache() -> None:
    """Return freed GPU buffers to the system.

    Call it after every batch of a loop whose batch shapes vary: the MPS allocator keeps a pool per buffer size, and
    with ever-changing sequence lengths that pool grew from 8.6 GB to 23 GB during one scoring run on this machine.
    """
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def snapshot_dir(repo_id: str) -> Path:
    """Local snapshot folder of an already-downloaded Hugging Face model."""
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    hits = sorted(glob.glob(str(cache / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "*")))
    if not hits:
        raise FileNotFoundError(
            f"{repo_id} is not in the local Hugging Face cache; run `hf download {repo_id}`"
        )
    return Path(hits[-1])


def load_tokenizer(name: str = "phi"):
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir(MODEL_IDS.get(name, name)))
    tokenizer.padding_side = "left"  # so position -1 is always the last real token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
    return tokenizer


def load_model(name: str, dtype: torch.dtype = torch.float16, eager_attention: bool = True):
    """Load with the transformers-native architecture (no remote code), in eval mode, on MPS when available.

    Eager attention can return attention weights and is what all single-pass scoring in this project uses.
    For generation pass `eager_attention=False`: the eager path materializes every attention matrix at every
    step, which made a batched 512-token generation grow to 21 GB on MPS.

    `device_map` sends the weights to the device one tensor at a time. Loading on the CPU and moving the whole
    model afterwards (`.to(device)`) holds the converted copy and the device copy at once: for a 7.6 GB model
    that took more than 15 GB within ten seconds on a 36 GB Mac and filled the disk with swap (2026-12-01).
    Both ways give the same weights (logits equal bit for bit on Qwen3.5-0.8B).
    """
    model = AutoModelForCausalLM.from_pretrained(
        snapshot_dir(MODEL_IDS.get(name, name)), dtype=dtype, trust_remote_code=False,
        attn_implementation="eager" if eager_attention else "sdpa", device_map={"": str(device())},
    )  # fmt: skip
    return model.eval().requires_grad_(False)
