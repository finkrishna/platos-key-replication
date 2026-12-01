"""Hook round-trip and pure numeric checks.

Run: python interp/test_hooks.py
The numeric checks need no weights. The round-trip loads the pinned
Qwen2.5-0.5B revision from the HF cache and skips when that revision is absent.
"""

from __future__ import annotations

import os
import sys

import torch

from hooks import roundtrip_logits
from probes import build_records
from stats import spearman, strictly_first, tied_first


def _skip(msg: str):
    print("SKIP", msg, flush=True)
    if getattr(os, "environ").get("PYTEST_CURRENT_TEST"):
        import pytest

        pytest.skip(msg)


def test_stats() -> None:
    perfect = spearman([1, 2, 3], [1, 2, 3])
    reverse = spearman([1, 2, 3], [3, 2, 1])
    if perfect is None or abs(perfect - 1.0) > 1e-9:
        raise AssertionError(perfect)
    if reverse is None or abs(reverse + 1.0) > 1e-9:
        raise AssertionError(reverse)
    if spearman([1, 1, 1], [1, 2, 3]) is not None:
        raise AssertionError("constant input should be undefined")
    if strictly_first([1, 2, 2], 1):
        raise AssertionError("tie is not a unique first")
    if not tied_first([1, 2, 2], 1):
        raise AssertionError("tie should count as tied-first")
    if not strictly_first([0, 3, 1], 1):
        raise AssertionError("unique max")
    records = build_records()
    if len(records) < 200:
        raise AssertionError(len(records))


def test_roundtrip_on_cached_model() -> None:
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "Qwen/Qwen2.5-0.5B"
    revision = "060db6499f32faf8b98477b0a26969ef7d8b9987"
    cached = try_to_load_from_cache(name, "config.json", revision=revision)
    if not isinstance(cached, str):
        _skip("Qwen/Qwen2.5-0.5B weights are not in the HF cache")
        return None
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        name,
        revision=revision,
        local_files_only=True,
        dtype=dtype,
    )
    model.to(device)
    model.eval()
    model.config.use_cache = False
    ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to(device)
    metrics = roundtrip_logits(model, ids)
    print(metrics, flush=True)
    if metrics["max_abs_logit_diff"] > 1e-3:
        raise AssertionError(f"round-trip diff {metrics['max_abs_logit_diff']}")
    if metrics["zero_last_token_max_abs_logit_diff"] < 1e-2:
        raise AssertionError("zeroing the last residual did not change logits; hook is not live")


def main() -> None:
    test_stats()
    test_roundtrip_on_cached_model()
    print("test_hooks passed", flush=True)


if __name__ == "__main__":
    sys.exit(main())
