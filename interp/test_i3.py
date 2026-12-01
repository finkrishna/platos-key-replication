"""I3 protocol checks. Tokenizers only; no model weights.

    python interp/test_i3.py
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

getattr(os, "environ").setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

from run_all import load_tokenizer
from run_i2 import MODELS, lex_encode

ROOT = Path(__file__).resolve().parents[1]


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _skip(msg: str):
    print("SKIP", msg)
    if getattr(os, "environ").get("PYTEST_CURRENT_TEST"):
        import pytest

        pytest.skip(msg)


def _tokenizer(short: str):
    spec = MODELS[short]
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(spec["name"], "tokenizer_config.json", revision=spec["revision"])
    except Exception:
        cached = None
    if not isinstance(cached, str):
        _skip(f"{spec['name']} tokenizer is not in the HF cache")
        return None
    return load_tokenizer(spec, local_files_only=True)


def test_lex_encode_signature_default_unchanged() -> None:
    params = inspect.signature(lex_encode).parameters
    _assert("sink_prefix" in params, "lex_encode is missing sink_prefix")
    _assert(params["sink_prefix"].default is None, "sink_prefix default must be None")


def _test_items() -> list[dict]:
    """Test-split probes. Does not need the I2b activation cache."""
    probes = []
    with (ROOT / "data" / "probes_v2.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                probes.append(json.loads(line))
    split = json.loads((ROOT / "data" / "split_v2.json").read_text(encoding="utf-8"))
    test_subjects = set(split["test_subjects"])
    rows = [
        row
        for row in probes
        if row["subject"] in test_subjects and int(row["template_index"]) == 1 and row["answer"]
    ]
    rows.sort(key=lambda row: row["id"])
    return rows[:40]


def test_sink_positions_and_none_encodings() -> None:
    items = _test_items()
    _assert(len(items) >= 30, f"too few test items: {len(items)}")
    for short in ("q05", "q15", "q15i", "smol"):
        tokenizer = _tokenizer(short)
        if tokenizer is None:
            continue
        for row in items:
            none_ids, none_pos = lex_encode(tokenizer, row["template"], row["subject"], sink_prefix="none")
            default_ids, default_pos = lex_encode(tokenizer, row["template"], row["subject"])
            omitted_ids, omitted_pos = lex_encode(tokenizer, row["template"], row["subject"], sink_prefix=None)
            _assert(none_ids == default_ids == omitted_ids, f"{short} {row['id']} none ids != I2b encoding")
            _assert(none_pos == default_pos == omitted_pos, f"{short} {row['id']} none pos != I2b encoding")
            none_bytes = np.asarray(none_ids, dtype=np.int32).tobytes()
            default_bytes = np.asarray(default_ids, dtype=np.int32).tobytes()
            _assert(none_bytes == default_bytes, f"{short} {row['id']} none encodings not byte-identical")
            nl_ids, nl_pos = lex_encode(tokenizer, row["template"], row["subject"], sink_prefix="nl")
            eot_ids, eot_pos = lex_encode(tokenizer, row["template"], row["subject"], sink_prefix="eot")
            _assert(nl_pos >= 1, f"{short} {row['id']} nl last-subject pos {nl_pos} < 1 ids={nl_ids}")
            _assert(eot_pos >= 1, f"{short} {row['id']} eot last-subject pos {eot_pos} < 1 ids={eot_ids}")
            _assert(nl_ids != none_ids, f"{short} {row['id']} nl encoding collapsed to none")
            _assert(eot_ids != none_ids, f"{short} {row['id']} eot encoding collapsed to none")


def test_japan_examples() -> None:
    tokenizer = _tokenizer("q15")
    if tokenizer is None:
        return
    ids, pos = lex_encode(tokenizer, "The capital of Japan is", "Japan")
    _assert(ids == [6323] and pos == 0, f"q15 bare Japan drifted: {ids} pos={pos}")
    nl_ids, nl_pos = lex_encode(tokenizer, "The capital of Japan is", "Japan", sink_prefix="nl")
    _assert(nl_ids[0] != 6323 and nl_pos >= 1, nl_ids)


def main() -> None:
    test_lex_encode_signature_default_unchanged()
    test_japan_examples()
    test_sink_positions_and_none_encodings()
    print("test_i3 passed")


if __name__ == "__main__":
    main()
