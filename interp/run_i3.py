"""I3: sink-safe B-lex baseline and nl-prefix robustness on I2b cells.

    python interp/run_i3.py
    python interp/run_i3.py --smoke

Reuses I2b caches, selected cells, maps, pairs and split. Does not rewrite I2b
results. Long runs are meant to be started in the foreground. One model on the
GPU at a time.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

getattr(os, "environ").setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

from hooks import ResidualPatcher
from probes import _answer_token, _subject_tokens
from procrustes import apply_map, cluster_bootstrap_rates, fit_procrustes, rate_ci, ratio_or_none, shared_key_checks
from run_all import ROOT, _release, choose_runtime, json_safe, load_tokenizer, package_versions, set_seed
from run_i2 import MODELS, lex_encode, map_payload, stratify
from run_i2b import (
    BOOTSTRAP_OFFSET,
    DIRECTIONS,
    FP16_MAX,
    NESTED_SEED_OFFSET,
    _fill_residual,
    bar_from_hits,
    control_vectors,
    eval_ids_for,
    fit_ids_for,
    hits_payload,
    load_bundle,
    load_probes,
    make_pairs,
    mapped_vectors,
    nested_prefix_ids,
    patch_hits,
)
from subject_swap import _collate_ids

SINK_PREFIXES = ("none", "nl", "eot")
NORM_SAMPLE = 64


def rel_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def load_i2b_results(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def as_bool(hits) -> list[bool]:
    return [bool(x) for x in hits]


def reconstruct_pairs(src, dst, split: dict, seed: int, max_val: int, max_test: int):
    fit_ids = nested_prefix_ids(fit_ids_for(src, dst, set(split["fit_subjects"])), seed + NESTED_SEED_OFFSET)
    val_ids = eval_ids_for(src, dst, set(split["validation_subjects"]))
    test_ids = eval_ids_for(src, dst, set(split["test_subjects"]))
    val_pairs, val_meta = make_pairs(src, dst, val_ids, max_val, seed + 10)
    test_pairs, test_meta = make_pairs(src, dst, test_ids, max_test, seed + 20)
    return fit_ids, val_pairs, val_meta, test_pairs, test_meta


def i2b_hits_block(block: dict, key: str) -> list[bool]:
    return as_bool(block["test_selected"][key]["hits"])


def pair_payload(pairs: list[dict]) -> list[dict]:
    return [
        {
            "source_id": pair["source_id"],
            "target_id": pair["target_id"],
            "source_subject": pair["source_subject"],
            "target_subject": pair["target_subject"],
            "relation": pair["relation"],
            "n_subject_tokens_src": pair["n_subject_tokens_src"],
            "n_subject_tokens_dst": pair["n_subject_tokens_dst"],
        }
        for pair in pairs
    ]


class PrefixedBundle:
    """KeyBundle-shaped holder for nl-prefixed full prompts."""

    def __init__(self, short: str, ids: list[str], keys: np.ndarray, last_pos: np.ndarray, sequences: list[list[int]], answer_id: np.ndarray, hidden: int):
        self.short = short
        self.ids = ids
        self.index = {item_id: i for i, item_id in enumerate(ids)}
        self.keys = keys
        self.lex_keys = None
        self.embed = None
        self.last_pos = last_pos
        self.sequences = sequences
        self.answer_id = answer_id
        self.hidden = int(hidden)
        self.n_layers = int(keys.shape[1])

    def view(self, item_id: str) -> dict:
        index = self.index[item_id]
        return {
            "id": item_id,
            "input_ids": self.sequences[index],
            "subject_positions": [int(self.last_pos[index])],
            "answer_id": int(self.answer_id[index]),
        }

    def stack(self, ids: list[str], layer: int, kind: str) -> np.ndarray:
        if kind != "keys":
            raise KeyError(kind)
        indexes = [self.index[item_id] for item_id in ids]
        return self.keys[indexes, layer].astype(np.float64)

    def vector(self, item_id: str, layer: int, kind: str) -> np.ndarray:
        return self.stack([item_id], layer, kind)[0]


def encode_prefixed_full(tokenizer, template: str, subject: str, answer: str, sink_prefix: str) -> dict:
    from run_i2 import resolve_sink_prefix

    prefix = resolve_sink_prefix(tokenizer, sink_prefix)
    prompt = prefix + template
    positions, _tokens = _subject_tokens(tokenizer, prompt, subject)
    ids = list(tokenizer(prompt, add_special_tokens=True).input_ids)
    answer_id, _token, aligned = _answer_token(tokenizer, prompt, answer)
    if not positions:
        raise AssertionError(f"subject {subject!r} missing from prefixed prompt")
    last = int(positions[-1])
    if sink_prefix in ("nl", "eot") and last < 1:
        raise AssertionError(f"prefixed full prompt last-subject pos is {last}")
    return {
        "input_ids": ids,
        "subject_positions": positions,
        "n_subject_tokens": len(positions),
        "answer_id": answer_id,
        "answer_aligned": aligned,
        "last_pos": last,
    }


def extract_lex_keys(model, tokenizer, records: list[dict], batch_size: int, sink_prefix: str) -> tuple[np.ndarray, list[int], dict]:
    n_layers = int(model.config.num_hidden_layers)
    hidden = int(model.config.hidden_size)
    sequences = []
    positions = []
    for row in records:
        ids, pos = lex_encode(tokenizer, row["template"], row["subject"], sink_prefix=sink_prefix)
        if sink_prefix in ("nl", "eot") and pos < 1:
            raise AssertionError(f"{row['id']} {sink_prefix} last-subject pos {pos} < 1")
        sequences.append(ids)
        positions.append(int(pos))
    out = np.empty((len(records), n_layers, hidden), dtype=np.float16)
    stats = _fill_residual(model, sequences, positions, batch_size, out, 0)
    return out, positions, stats


def extract_full_keys(model, tokenizer, records: list[dict], batch_size: int, sink_prefix: str) -> PrefixedBundle:
    n_layers = int(model.config.num_hidden_layers)
    hidden = int(model.config.hidden_size)
    sequences = []
    positions = []
    answer_ids = []
    for row in records:
        encoded = encode_prefixed_full(tokenizer, row["template"], row["subject"], row["answer"], sink_prefix)
        sequences.append(encoded["input_ids"])
        positions.append(encoded["last_pos"])
        answer_ids.append(-1 if encoded["answer_id"] is None else int(encoded["answer_id"]))
    keys = np.empty((len(records), n_layers, hidden), dtype=np.float16)
    _fill_residual(model, sequences, positions, batch_size, keys, 0)
    return PrefixedBundle(
        short="",
        ids=[row["id"] for row in records],
        keys=keys,
        last_pos=np.array(positions, dtype=np.int16),
        sequences=sequences,
        answer_id=np.array(answer_ids, dtype=np.int32),
        hidden=hidden,
    )


def residual_position_norms(model, sequences: list[list[int]], batch_size: int) -> dict:
    device = next(model.parameters()).device
    n_layers = int(model.config.num_hidden_layers)
    patcher = ResidualPatcher(model)
    pos0 = []
    pos_rest = []
    lengths_out = []
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start : start + batch_size]
        ids, mask, lengths = _collate_ids(chunk, device)
        embeds = model.model.embed_tokens(ids)
        _logits, residual = patcher.capture(embeds, mask)
        for row, length in enumerate(lengths):
            n0 = []
            nr = []
            for layer in range(n_layers):
                hidden = residual[layer][row, :length].detach().to(dtype=torch.float32, device="cpu")
                n0.append(float(torch.linalg.vector_norm(hidden[0]).item()))
                if length > 1:
                    nr.append(float(torch.linalg.vector_norm(hidden[1:], dim=-1).mean().item()))
                else:
                    nr.append(float("nan"))
            pos0.append(n0)
            pos_rest.append(nr)
            lengths_out.append(int(length))
        del residual, embeds, ids, mask
    pos0_arr = np.asarray(pos0, dtype=np.float64)
    rest_arr = np.asarray(pos_rest, dtype=np.float64)
    return {
        "n_sequences": len(sequences),
        "lengths": lengths_out,
        "mean_norm_pos0_by_layer": pos0_arr.mean(axis=0).tolist(),
        "mean_norm_pos_ge1_by_layer": np.nanmean(rest_arr, axis=0).tolist(),
        "median_norm_pos0_by_layer": np.median(pos0_arr, axis=0).tolist(),
        "median_norm_pos_ge1_by_layer": np.nanmedian(rest_arr, axis=0).tolist(),
        "ratio_mean_pos0_over_pos_ge1_by_layer": (pos0_arr.mean(axis=0) / np.nanmean(rest_arr, axis=0)).tolist(),
    }


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, **arrays)
    partial.replace(path)


def load_lex_cache(path: Path) -> dict:
    data = np.load(path, allow_pickle=False)
    payload = {
        "ids": [str(x) for x in data["ids"].tolist()],
        "keys": np.array(data["keys"]),
        "positions": np.array(data["positions"]),
    }
    data.close()
    payload["index"] = {item_id: i for i, item_id in enumerate(payload["ids"])}
    return payload


def lex_vector(cache: dict, item_id: str, layer: int) -> np.ndarray:
    return cache["keys"][cache["index"][item_id], layer].astype(np.float32)


def condition_stats(pairs, hits) -> dict:
    payload = hits_payload(pairs, hits)
    payload["by_A_token"] = payload["stratified"]["by_A_token"]
    return payload


def stratum_block(pairs, rot, self_hits, lex_by_prefix, c1, c2, c3, n_resamples, seed) -> dict:
    overall = {}
    for name, hits in [("rotation", rot), ("self_swap", self_hits), ("C1", c1), ("C2", c2), ("C3", c3)]:
        overall[name] = condition_stats(pairs, hits)
    for prefix, hits in lex_by_prefix.items():
        overall[f"b_lex_{prefix}"] = condition_stats(pairs, hits)
    boot_nl = cluster_bootstrap_rates(
        [pair["source_subject"] for pair in pairs],
        {"rotation": rot, "b_lex": lex_by_prefix["nl"]},
        n_resamples,
        seed,
    )
    overall["bootstrap_rotation_minus_b_lex_nl"] = boot_nl.get("rotation_minus_b_lex")
    overall["bar_with_b_lex_nl"] = bar_from_hits(
        pairs, rot, self_hits, lex_by_prefix["nl"], c1, c2, c3, n_resamples, seed
    )
    overall["bar_with_b_lex_none"] = bar_from_hits(
        pairs, rot, self_hits, lex_by_prefix["none"], c1, c2, c3, n_resamples, seed
    )
    mask_single = [pair["n_subject_tokens_src"] == 1 for pair in pairs]
    mask_multi = [pair["n_subject_tokens_src"] != 1 for pair in pairs]

    def _subset(mask):
        sub_pairs = [pair for pair, keep in zip(pairs, mask) if keep]
        if not sub_pairs:
            return {"n_pairs": 0}
        sub = {}
        for name, hits in [("rotation", rot), ("self_swap", self_hits)]:
            sub[name] = rate_ci([hit for hit, keep in zip(hits, mask) if keep])
        for prefix, hits in lex_by_prefix.items():
            sub[f"b_lex_{prefix}"] = rate_ci([hit for hit, keep in zip(hits, mask) if keep])
        sub_rot = [hit for hit, keep in zip(rot, mask) if keep]
        sub_nl = [hit for hit, keep in zip(lex_by_prefix["nl"], mask) if keep]
        sub["bootstrap_rotation_minus_b_lex_nl"] = cluster_bootstrap_rates(
            [pair["source_subject"] for pair in sub_pairs],
            {"rotation": sub_rot, "b_lex": sub_nl},
            n_resamples,
            seed + 1,
        ).get("rotation_minus_b_lex")
        sub["n_pairs"] = len(sub_pairs)
        sub["n_subjects"] = len({pair["source_subject"] for pair in sub_pairs})
        return sub

    overall["single_token_A"] = _subset(mask_single)
    overall["multi_token_A"] = _subset(mask_multi)
    return overall


def none_matches_i2b(rederived: list[bool], stored: list[bool]) -> dict:
    if len(rederived) != len(stored):
        return {"matches": False, "reason": f"length {len(rederived)} vs {len(stored)}"}
    n_diff = sum(int(a) != int(b) for a, b in zip(rederived, stored))
    return {
        "matches": n_diff == 0,
        "n": len(stored),
        "n_diff": n_diff,
        "rederived_k": int(sum(rederived)),
        "i2b_k": int(sum(stored)),
    }


def identity_verdict(directions: dict) -> dict:
    """Whether the I2b identity reading survives, weakens, or strengthens.

    Rule, fixed before looking at I3 test numbers in this runner's report writer:
    compare overall rotation − B-lex(nl) to rotation − B-lex(none) on each P2
    direction, and look at single-token B-lex(nl) vs B-lex(none). The identity
    reading is that transferred keys behave like B's own entity identity.
    """
    p2 = []
    details = {}
    for name, block in directions.items():
        if not name.startswith("P2_"):
            continue
        none_r = block["b_lex_none"]["rate"]
        nl_r = block["b_lex_nl"]["rate"]
        rot_r = block["rotation"]["rate"]
        gap_none = rot_r - none_r
        gap_nl = rot_r - nl_r
        single_none = (block["single_token_A"].get("b_lex_none") or {}).get("rate")
        single_nl = (block["single_token_A"].get("b_lex_nl") or {}).get("rate")
        multi_nl = (block["multi_token_A"].get("b_lex_nl") or {}).get("rate")
        details[name] = {
            "rotation": rot_r,
            "b_lex_none": none_r,
            "b_lex_nl": nl_r,
            "gap_none": gap_none,
            "gap_nl": gap_nl,
            "single_b_lex_none": single_none,
            "single_b_lex_nl": single_nl,
            "multi_b_lex_nl": multi_nl,
            "nl_closes_gap": bool(gap_nl < gap_none - 1e-12),
            "nl_raises_single_token_b_lex": (
                single_none is not None and single_nl is not None and single_nl > single_none + 1e-12
            ),
        }
        p2.append(details[name])
    if not p2:
        return {"label": "inconclusive", "reason": "no P2 directions", "by_direction": details}
    closes = all(row["nl_closes_gap"] for row in p2)
    raises = all(row["nl_raises_single_token_b_lex"] for row in p2)
    widens = all(row["gap_nl"] > row["gap_none"] + 1e-12 for row in p2)
    if closes and raises:
        label = "strengthens"
        reason = (
            "Sink-safe B-lex(nl) raises the single-token identity baseline and shrinks "
            "rotation − B-lex on both P2 directions, so I2b's overall gap over B-lex was "
            "inflated by the attention sink."
        )
    elif widens and not raises:
        label = "weakens"
        reason = (
            "Sink-safe B-lex(nl) does not raise the identity baseline, and rotation − B-lex "
            "grows, so transfer looks less like identity."
        )
    elif all(abs(row["gap_nl"] - row["gap_none"]) < 0.02 for row in p2):
        label = "survives"
        reason = (
            "Sink-safe B-lex(nl) leaves rotation − B-lex within 2 pp of the I2b (none) gap "
            "on both P2 directions."
        )
    else:
        label = "survives"
        reason = (
            "Sink-safe B-lex(nl) does not uniformly close or widen the P2 gaps enough to "
            "overturn the identity reading."
        )
    return {"label": label, "reason": reason, "by_direction": details}


def render_report(results: dict) -> str:
    reading = results["identity_reading"]
    lines = [
        f"**{results['agent_status']}**",
        "",
        "# I3: Sink-safe bare-subject baseline (B-lex)",
        "",
        f"**Owner:** Grok (producer) · **QC:** Codex (I3/I4-QC, combined) · **PM:** Claude",
        f"**Branch:** `interp/i3-identity`",
        f"**Status:** {results['agent_status']}",
        "",
        "## Reading",
        "",
        f"The I2b identity reading **{reading.get('label')}**. {reading.get('reason') or 'Run still in progress.'}",
        "",
        "The pre-registered shared-key bar is unchanged. Substituting B-lex(nl) for B-lex(none) "
        "in that bar is reported below as a counterfactual; it is not a new bar.",
        "",
        "## Protocol",
        "",
        "I2b selected cells, maps, pairs and split were reused. `sink_prefix` ∈ {none, nl, eot} "
        "was prepended to the bare-subject prompt. B-lex was scored on the same test pairs at "
        "the same selected B layer. Rotation, self-swap and C1–C3 hits for the main table are "
        "the I2b test hits. B-lex(none) was re-patched from the I2b lex-key cache as a regression.",
        "",
        "Full-prompt robustness (P2 only): prepend `\\n` to every template, re-extract last-subject "
        "keys for q15 and smol, refit the map at the I2b-selected cell on the same fit ids, and "
        "re-score rotation, self-swap and C1–C3 on the same test pairs. No layer grid.",
        "",
        f"Seed {results['seed']}. Batch {results['batch_size']}. Device MPS fp16. "
        f"Python {results['python']}.",
        "",
        f"I2b results path: `{results['i2b_results_path']}`.",
        "",
    ]
    if results.get("limitations"):
        lines.append("## Limitations")
        lines.append("")
        for item in results["limitations"]:
            lines.append(f"- {item}")
        lines.append("")
    lines.append("## Sink residual norms")
    lines.append("")
    lines.append("Mean L2 residual norm at position 0 versus the mean over positions ≥ 1, on nl-prefixed bare subjects.")
    lines.append("")
    for short, block in results.get("sink_norms", {}).items():
        if "error" in block:
            lines.append(f"- `{short}`: {block['error']}")
            continue
        r0 = block["mean_norm_pos0_by_layer"]
        r1 = block["mean_norm_pos_ge1_by_layer"]
        mid = len(r0) // 2
        lines.append(
            f"- `{short}` (n={block['n_sequences']}): layer 0 pos0={r0[0]:.1f} pos≥1={r1[0]:.1f}; "
            f"mid layer {mid} pos0={r0[mid]:.1f} pos≥1={r1[mid]:.1f}; "
            f"last layer pos0={r0[-1]:.1f} pos≥1={r1[-1]:.1f}."
        )
    lines.append("")
    lines.append("## Test results (I2b pairs and selected cell)")
    lines.append("")
    for name, block in results["directions"].items():
        if "b_lex_nl" not in block:
            lines.append(f"### {name}")
            lines.append("")
            lines.append("Not yet scored.")
            lines.append("")
            continue
        sel = block["selected"]
        lines.append(f"### {name}")
        lines.append("")
        lines.append(
            f"Selected l_A={sel['l_A']} → l_B={sel['l_B']}. Test pairs {block['n_pairs']}. "
            f"none regression matches I2b: **{block['none_regression']['matches']}** "
            f"(diff {block['none_regression']['n_diff']})."
        )
        lines.append("")
        lines.append("| condition | k/n | rate | Wilson 95% |")
        lines.append("| --- | ---: | ---: | --- |")
        for key, label in (
            ("rotation", "rotation (I2b)"),
            ("self_swap", "self-swap (I2b)"),
            ("b_lex_none", "B-lex none"),
            ("b_lex_nl", "B-lex nl"),
            ("b_lex_eot", "B-lex eot"),
            ("C1", "C1 (I2b)"),
            ("C2", "C2 (I2b)"),
            ("C3", "C3 (I2b)"),
        ):
            row = block[key]
            lines.append(
                f"| {label} | {row['k']}/{row['n']} | {row['rate']:.6f} | "
                f"[{row['wilson95_low']:.6f}, {row['wilson95_high']:.6f}] |"
            )
        boot = block["bootstrap_rotation_minus_b_lex_nl"]
        lines.append("")
        lines.append(
            f"rotation − B-lex(none) = {block['rotation']['rate'] - block['b_lex_none']['rate']:.6f}. "
            f"rotation − B-lex(nl) = {block['rotation']['rate'] - block['b_lex_nl']['rate']:.6f}. "
            f"Clustered bootstrap of rotation − B-lex(nl): low {boot.get('low')}, high {boot.get('high')}, "
            f"mean {boot.get('mean')}."
        )
        bar_nl = block["bar_with_b_lex_nl"]
        bar_none = block["bar_with_b_lex_none"]
        lines.append(
            f"I2b bar with B-lex(none): holds={bar_none.get('holds')} "
            f"holds_with_multi={bar_none.get('holds_with_multi')}. "
            f"Same bar with B-lex(nl) substituted: holds={bar_nl.get('holds')} "
            f"holds_with_multi={bar_nl.get('holds_with_multi')}."
        )
        lines.append("")
        lines.append("| stratum | n | rotation | self-swap | B-lex none | B-lex nl | B-lex eot |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for stratum, label in (("single_token_A", "single-token A"), ("multi_token_A", "multi-token A")):
            row = block[stratum]
            if row.get("n_pairs", 0) == 0:
                continue

            def _fmt(stats):
                if not stats or stats.get("rate") is None:
                    return "—"
                return f"{stats['k']}/{stats['n']}={stats['rate']:.4f}"

            lines.append(
                f"| {label} | {row['n_pairs']} | {_fmt(row['rotation'])} | {_fmt(row['self_swap'])} | "
                f"{_fmt(row['b_lex_none'])} | {_fmt(row['b_lex_nl'])} | {_fmt(row['b_lex_eot'])} |"
            )
        lines.append("")
        if block.get("robustness_nl_full"):
            rob = block["robustness_nl_full"]
            lines.append("P2 nl-prefix full-prompt robustness (selected cell only, no grid):")
            lines.append("")
            lines.append("| condition | k/n | rate | Wilson 95% |")
            lines.append("| --- | ---: | ---: | --- |")
            for key, label in (
                ("rotation", "rotation"),
                ("self_swap", "self-swap"),
                ("C1_random_orthogonal", "C1"),
                ("C2_shuffled_pairs", "C2"),
                ("C3_random_same_norm", "C3"),
            ):
                row = rob.get(key) or {}
                if not row:
                    continue
                lines.append(
                    f"| {label} | {row['k']}/{row['n']} | {row['rate']:.6f} | "
                    f"[{row['wilson95_low']:.6f}, {row['wilson95_high']:.6f}] |"
                )
            lines.append("")
            lines.append(
                f"Headline check: original rotation {block['rotation']['rate']:.6f} vs "
                f"nl-prefix rotation {rob['rotation']['rate']:.6f} "
                f"(delta {rob['rotation']['rate'] - block['rotation']['rate']:+.6f})."
            )
            lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append("- `interp/run_i3.py`, `interp/test_i3.py`")
    lines.append("- `interp/run_i2.py`: optional `sink_prefix` on `lex_encode` (default unchanged)")
    lines.append("- `results/i3/results.json`")
    lines.append("- `results/i3/summary.md`")
    lines.append("")
    lines.append("I1/I2/I2b result files were not edited. `PlatosKey/` and `docs/tasks/**` were not edited.")
    lines.append("")
    return "\n".join(lines) + "\n"


def write_results(path: Path, results: dict, report_path: Path | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(results), indent=2) + "\n", encoding="utf-8")
    (path.parent / "summary.md").write_text(render_report(results), encoding="utf-8")
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_report(results), encoding="utf-8")


def needed_records(probes_by_id: dict, item_ids: list[str]) -> list[dict]:
    return [probes_by_id[item_id] for item_id in item_ids]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-val-pairs", type=int, default=60)
    parser.add_argument("--max-test-pairs", type=int, default=100)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--i2b-dir", type=Path, default=ROOT / "results" / "i2b")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    if args.smoke:
        args.batch_size = min(args.batch_size, 8)
        args.max_test_pairs = min(args.max_test_pairs, 4)
        args.max_val_pairs = min(args.max_val_pairs, 4)
        if args.out_dir is None:
            args.out_dir = Path(tempfile.mkdtemp(prefix="i3-smoke-"))
        if args.cache_dir is None:
            args.cache_dir = args.out_dir / "cache"
        if args.only is None:
            args.only = ["P2_q15_to_smol"]
        args.skip_robustness = True
    if args.out_dir is None:
        args.out_dir = ROOT / "results" / "i3"
    if args.cache_dir is None:
        args.cache_dir = args.out_dir / "cache"

    set_seed(args.seed)
    probes = load_probes(args.data_dir / "probes_v2.jsonl")
    probes_by_id = {row["id"]: row for row in probes}
    split = json.loads((args.data_dir / "split_v2.json").read_text(encoding="utf-8"))
    i2b = load_i2b_results(args.i2b_dir / "results.json")
    i2b_cache = args.i2b_dir / "cache"
    directions = [row for row in DIRECTIONS if not args.only or row["name"] in args.only]
    shorts = []
    for row in directions:
        shorts.append(row["src"])
        shorts.append(row["dst"])
    shorts = [short for short in MODELS if short in set(shorts)]

    results = {
        "task": "I3",
        "agent_status": "RUNNING",
        "smoke": bool(args.smoke),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "i2b_results_path": rel_path(args.i2b_dir / "results.json"),
        "i2b_status": i2b.get("status"),
        "protocol": {
            "fixed_before_test_evaluation": True,
            "reused": "I2b selected cells, maps, pairs, split, rotation/self-swap/C1-C3 hits",
            "sink_prefix": {
                "none": "I2b bare subject, no added token",
                "nl": r"prepend '\n'",
                "eot": "prepend tokenizer <|endoftext|> string",
            },
            "b_lex": "Recipient residual at last subject token of the prefixed bare prompt, patched into the original I2b full target prompt at the I2b selected l_B.",
            "robustness": "P2 only. Prefix full templates with nl. Refit at I2b selected cell. No grid. Validation unused for selection.",
            "bar": "I2b shared-key thresholds unmoved. Counterfactual substitution of B-lex(nl) only.",
        },
        "limitations": [
            "P2 full-prompt robustness ran at the I2b-selected cell only (no layer grid), as allowed when a grid would dominate the MPS budget.",
            "B-lex patches still write into the original unprefixed I2b target prompt; only the donor/lex vector is sink-prefixed in the main table.",
        ],
        "models": {},
        "sink_norms": {},
        "directions": {},
        "identity_reading": {"label": "incomplete"},
        "status": "RUNNING",
    }
    report_path = None
    write_results(args.out_dir / "results.json", results, report_path)

    meta_bundles = {short: load_bundle(i2b_cache, short, load_arrays=False) for short in shorts}
    direction_pairs = {}
    lex_ids_by_dst = defaultdict(set)
    full_ids_p2 = set()
    for row in directions:
        src = meta_bundles[row["src"]]
        dst = meta_bundles[row["dst"]]
        fit_ids, val_pairs, val_meta, test_pairs, test_meta = reconstruct_pairs(
            src, dst, split, args.seed, args.max_val_pairs, args.max_test_pairs
        )
        i2b_block = i2b["directions"][row["name"]]
        if not args.smoke:
            if test_meta["n_pairs"] != i2b_block["test_pairs"]["n_pairs"]:
                raise AssertionError(f"{row['name']} reconstructed n_pairs != I2b")
            if i2b_block["selected"]["l_A"] is None:
                raise AssertionError(row["name"])
            stored_n = i2b_block["test_selected"]["rotation"]["n"]
            if stored_n != len(test_pairs):
                raise AssertionError(f"{row['name']} I2b rotation n {stored_n} != {len(test_pairs)}")
        direction_pairs[row["name"]] = {
            "fit_ids": fit_ids,
            "val_pairs": val_pairs,
            "val_meta": val_meta,
            "test_pairs": test_pairs,
            "test_meta": test_meta,
            "l_A": i2b_block["selected"]["l_A"],
            "l_B": i2b_block["selected"]["l_B"],
            "i2b": i2b_block,
        }
        for pair in test_pairs:
            lex_ids_by_dst[row["dst"]].add(pair["source_id"])
        if row["group"] == "P2":
            full_ids_p2.update(fit_ids)
            for pair in test_pairs:
                full_ids_p2.add(pair["source_id"])
                full_ids_p2.add(pair["target_id"])
        results["directions"][row["name"]] = {
            "name": row["name"],
            "group": row["group"],
            "src": row["src"],
            "dst": row["dst"],
            "selected": {
                "l_A": i2b_block["selected"]["l_A"],
                "l_B": i2b_block["selected"]["l_B"],
                "l_A_label": i2b_block["selected"].get("l_A_label"),
                "l_B_label": i2b_block["selected"].get("l_B_label"),
            },
            "n_pairs": len(test_pairs),
            "test_pairs_meta": test_meta,
            "pairs": pair_payload(test_pairs),
        }
    write_results(args.out_dir / "results.json", results, report_path)

    lex_caches: dict[tuple[str, str], dict] = {}
    prefixed_p2: dict[str, PrefixedBundle] = {}

    for short in shorts:
        print(f"extract {short}", flush=True)
        tokenizer = load_tokenizer(MODELS[short])
        model, dtype, device, hook_metrics, notes = choose_runtime(MODELS[short], tokenizer)
        results["models"][short] = {
            "name": MODELS[short]["name"],
            "revision": MODELS[short]["revision"],
            "device": device,
            "dtype": str(dtype).replace("torch.", ""),
            "hook_roundtrip": hook_metrics,
        }
        try:
            needed = sorted(lex_ids_by_dst.get(short, set()))
            records = needed_records(probes_by_id, needed)
            i2b_bundle = load_bundle(i2b_cache, short, load_arrays=True)
            if records:
                none_block = np.empty((len(records), i2b_bundle.n_layers, i2b_bundle.hidden), dtype=np.float16)
                positions_none = []
                for i, row in enumerate(records):
                    none_block[i] = i2b_bundle.lex_keys[i2b_bundle.index[row["id"]]]
                    _ids, pos = lex_encode(tokenizer, row["template"], row["subject"], sink_prefix="none")
                    positions_none.append(pos)
                save_npz(
                    args.cache_dir / f"{short}_lex_none.npz",
                    ids=np.array([row["id"] for row in records]),
                    keys=none_block,
                    positions=np.array(positions_none, dtype=np.int16),
                )
            for prefix in ("nl", "eot"):
                if not records:
                    continue
                print(f"  {short} lex {prefix} n={len(records)}", flush=True)
                keys, positions, stats = extract_lex_keys(model, tokenizer, records, args.batch_size, prefix)
                save_npz(
                    args.cache_dir / f"{short}_lex_{prefix}.npz",
                    ids=np.array([row["id"] for row in records]),
                    keys=keys,
                    positions=np.array(positions, dtype=np.int16),
                )
                results["models"][short][f"lex_{prefix}_stats"] = stats
            sample_ids = needed[:NORM_SAMPLE] if needed else list(i2b_bundle.ids[:NORM_SAMPLE])
            sample_records = needed_records(probes_by_id, sample_ids)
            sample_seq = [lex_encode(tokenizer, row["template"], row["subject"], sink_prefix="nl")[0] for row in sample_records]
            print(f"  {short} sink norms n={len(sample_seq)}", flush=True)
            results["sink_norms"][short] = residual_position_norms(model, sample_seq, args.batch_size)
            if (not args.skip_robustness) and short in {"q15", "smol"} and full_ids_p2:
                full_records = needed_records(probes_by_id, sorted(full_ids_p2))
                print(f"  {short} full nl keys n={len(full_records)}", flush=True)
                bundle = extract_full_keys(model, tokenizer, full_records, args.batch_size, "nl")
                bundle.short = short
                save_npz(
                    args.cache_dir / f"{short}_full_nl.npz",
                    ids=np.array(bundle.ids),
                    keys=bundle.keys,
                    last_pos=bundle.last_pos,
                    answer_id=bundle.answer_id,
                )
                # sequences are needed at patch time; keep them on the object and also json-side offsets
                seq_path = args.cache_dir / f"{short}_full_nl_sequences.json"
                seq_path.write_text(json.dumps(bundle.sequences), encoding="utf-8")
                prefixed_p2[short] = bundle
            del i2b_bundle
        finally:
            _release(model)
        write_results(args.out_dir / "results.json", results, report_path)

    for short in shorts:
        for prefix in SINK_PREFIXES:
            path = args.cache_dir / f"{short}_lex_{prefix}.npz"
            if path.exists():
                lex_caches[(short, prefix)] = load_lex_cache(path)
        if (not args.skip_robustness) and short in {"q15", "smol"} and short not in prefixed_p2:
            npz = np.load(args.cache_dir / f"{short}_full_nl.npz")
            sequences = json.loads((args.cache_dir / f"{short}_full_nl_sequences.json").read_text(encoding="utf-8"))
            prefixed_p2[short] = PrefixedBundle(
                short=short,
                ids=[str(x) for x in npz["ids"].tolist()],
                keys=np.array(npz["keys"]),
                last_pos=np.array(npz["last_pos"]),
                sequences=sequences,
                answer_id=np.array(npz["answer_id"]),
                hidden=int(npz["keys"].shape[-1]),
            )
            npz.close()

    by_dst: dict[str, list[dict]] = defaultdict(list)
    for row in directions:
        by_dst[row["dst"]].append(row)
    wall0 = time.perf_counter()
    n_resamples = 20 if args.smoke else 1000
    for dst_short, rows in by_dst.items():
        print(f"patch destination {dst_short}", flush=True)
        tokenizer = load_tokenizer(MODELS[dst_short])
        model, dtype, device, hook_metrics, _notes = choose_runtime(MODELS[dst_short], tokenizer)
        dst_bundle = load_bundle(i2b_cache, dst_short, load_arrays=True)
        try:
            for row in rows:
                info = direction_pairs[row["name"]]
                pairs = info["test_pairs"]
                l_b = info["l_B"]
                i2b_block = info["i2b"]
                print(f"  {row['name']} B-lex prefixes n={len(pairs)} l_B={l_b}", flush=True)
                lex_hits = {}
                for prefix in SINK_PREFIXES:
                    cache = lex_caches[(dst_short, prefix)]
                    vectors = [lex_vector(cache, pair["source_id"], l_b) for pair in pairs]
                    lex_hits[prefix] = patch_hits(model, dst_bundle, pairs, vectors, l_b, args.batch_size)
                if not args.smoke:
                    rot = i2b_hits_block(i2b_block, "rotation")
                    self_hits = i2b_hits_block(i2b_block, "self_swap")
                    c1 = i2b_hits_block(i2b_block, "C1_random_orthogonal")
                    c2 = i2b_hits_block(i2b_block, "C2_shuffled_pairs")
                    c3 = i2b_hits_block(i2b_block, "C3_random_same_norm")
                    if len(rot) != len(pairs):
                        raise AssertionError(f"{row['name']} I2b hit length != reconstructed pairs")
                else:
                    rot = patch_hits(
                        model,
                        dst_bundle,
                        pairs,
                        [dst_bundle.vector(pair["source_id"], l_b, "keys") for pair in pairs],
                        l_b,
                        args.batch_size,
                    )
                    self_hits = patch_hits(
                        model,
                        dst_bundle,
                        pairs,
                        [dst_bundle.vector(pair["source_id"], l_b, "keys") for pair in pairs],
                        l_b,
                        args.batch_size,
                    )
                    c1 = [False] * len(pairs)
                    c2 = [False] * len(pairs)
                    c3 = [False] * len(pairs)
                stored_none = i2b_hits_block(i2b_block, "b_lex") if not args.smoke else lex_hits["none"]
                regression = none_matches_i2b(lex_hits["none"], stored_none)
                stats = stratum_block(pairs, rot, self_hits, lex_hits, c1, c2, c3, n_resamples, args.seed + BOOTSTRAP_OFFSET)
                payload = results["directions"][row["name"]]
                payload.update(
                    {
                        "rotation": stats["rotation"],
                        "self_swap": stats["self_swap"],
                        "C1": stats["C1"],
                        "C2": stats["C2"],
                        "C3": stats["C3"],
                        "b_lex_none": stats["b_lex_none"],
                        "b_lex_nl": stats["b_lex_nl"],
                        "b_lex_eot": stats["b_lex_eot"],
                        "bootstrap_rotation_minus_b_lex_nl": stats["bootstrap_rotation_minus_b_lex_nl"],
                        "bar_with_b_lex_none": stats["bar_with_b_lex_none"],
                        "bar_with_b_lex_nl": stats["bar_with_b_lex_nl"],
                        "single_token_A": stats["single_token_A"],
                        "multi_token_A": stats["multi_token_A"],
                        "none_regression": regression,
                    }
                )
                if (not args.skip_robustness) and row["group"] == "P2" and row["src"] in prefixed_p2 and row["dst"] in prefixed_p2:
                    print(f"  {row['name']} nl-full robustness", flush=True)
                    src_p = prefixed_p2[row["src"]]
                    dst_p = prefixed_p2[row["dst"]]
                    # Keep I2b answer ids so the success token is unchanged.
                    dst_p.answer_id = np.array(
                        [int(dst_bundle.answer_id[dst_bundle.index[item_id]]) if item_id in dst_bundle.index else -1 for item_id in dst_p.ids],
                        dtype=np.int32,
                    )
                    l_a = info["l_A"]
                    map_ids = [item_id for item_id in info["fit_ids"] if item_id in src_p.index and item_id in dst_p.index]
                    fitted = fit_procrustes(src_p.stack(map_ids, l_a, "keys"), dst_p.stack(map_ids, l_b, "keys"))
                    rot_v = mapped_vectors(src_p, pairs, l_a, fitted)
                    rot_h = patch_hits(model, dst_p, pairs, rot_v, l_b, args.batch_size)
                    self_h = patch_hits(
                        model,
                        dst_p,
                        pairs,
                        [dst_p.vector(pair["source_id"], l_b, "keys") for pair in pairs],
                        l_b,
                        args.batch_size,
                    )
                    c1_v, _ = control_vectors(src_p, pairs, l_a, fitted, "C1", args.seed, map_ids, dst_p)
                    c2_v, c2_meta = control_vectors(src_p, pairs, l_a, fitted, "C2", args.seed, map_ids, dst_p)
                    c3_v, _ = control_vectors(src_p, pairs, l_a, fitted, "C3", args.seed, map_ids, dst_p)
                    c1_h = patch_hits(model, dst_p, pairs, c1_v, l_b, args.batch_size)
                    c2_h = patch_hits(model, dst_p, pairs, c2_v, l_b, args.batch_size)
                    c3_h = patch_hits(model, dst_p, pairs, c3_v, l_b, args.batch_size)
                    payload["robustness_nl_full"] = {
                        "selected_cell_only": True,
                        "n_fit": len(map_ids),
                        "map": map_payload(fitted),
                        "rotation": hits_payload(pairs, rot_h),
                        "self_swap": hits_payload(pairs, self_h),
                        "C1_random_orthogonal": hits_payload(pairs, c1_h),
                        "C2_shuffled_pairs": {**hits_payload(pairs, c2_h), "map": c2_meta},
                        "C3_random_same_norm": hits_payload(pairs, c3_h),
                    }
                print(
                    f"  {row['name']} none={payload['b_lex_none']['rate']:.4f} "
                    f"nl={payload['b_lex_nl']['rate']:.4f} eot={payload['b_lex_eot']['rate']:.4f} "
                    f"reg={regression['matches']}",
                    flush=True,
                )
                write_results(args.out_dir / "results.json", results, report_path)
        finally:
            _release(model)
            del dst_bundle

    results["timing"] = {"wall_sec": time.perf_counter() - wall0}
    results["identity_reading"] = identity_verdict(results["directions"])
    regressions = [block.get("none_regression", {}) for block in results["directions"].values()]
    all_ok = all(block.get("n_pairs") for block in results["directions"].values()) and all(
        row.get("matches") for row in regressions
    )
    missing_rob = [
        name
        for name, block in results["directions"].items()
        if (not args.skip_robustness) and name.startswith("P2_") and not block.get("robustness_nl_full")
    ]
    if args.smoke:
        results["agent_status"] = "SMOKE_OK" if all_ok else "SMOKE_FAILED"
    elif all_ok and not missing_rob:
        results["agent_status"] = "AGENT_COMPLETE"
    elif all_ok:
        results["agent_status"] = "PARTIAL"
        results["partial_reason"] = f"missing P2 robustness: {missing_rob}"
    else:
        results["agent_status"] = "PARTIAL"
        results["partial_reason"] = "none regression mismatch or incomplete directions"
    results["status"] = results["agent_status"]
    write_results(args.out_dir / "results.json", results, report_path)
    print(
        f"wrote {args.out_dir / 'results.json'} status {results['agent_status']} "
        f"reading {results['identity_reading']['label']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
