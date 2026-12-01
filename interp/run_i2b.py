"""I2b: scaled-fit cross-model key transfer and a learning curve.

    python interp/run_i2b.py
    python interp/run_i2b.py --smoke

Reuses the I2 Procrustes map. Fit keys are every tokenized (fit subject x template x
relation) item, including blank answers and incorrect items. Layer choice uses the
validation set only. The test set is scored once, at the selected cell and the full
fit size. Depth curves are validation only.

Loads pinned Hugging Face revisions through the standard HF cache.
Long runs are meant to be started in the foreground.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

getattr(os, "environ").setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from hooks import ResidualPatcher
from probes import _answer_token, _subject_tokens
from procrustes import (
    apply_map,
    build_relation_pairs,
    cluster_bootstrap_rates,
    curve_ns,
    fit_procrustes,
    layer_grid,
    layer_label,
    nested_prefix_ids,
    random_orthogonal,
    random_same_norm,
    rate_ci,
    ratio_or_none,
    saturation_label,
    select_layer_cell,
    shared_key_checks,
    transfer_rise,
)
from run_all import (
    ROOT,
    _release,
    choose_runtime,
    filter_correct,
    json_safe,
    load_tokenizer,
    package_versions,
    set_seed,
)
from run_i2 import (
    MODELS,
    describe_training,
    eval_vectors,
    lex_encode,
    map_payload,
    plot_heatmap,
    stratify,
)
from subject_swap import _collate_ids

DIRECTIONS = [
    {"name": "P1_q05_to_q15", "group": "P1", "src": "q05", "dst": "q15", "b_emb": True},
    {"name": "P1_q15_to_q05", "group": "P1", "src": "q15", "dst": "q05", "b_emb": True},
    {"name": "P2_q15_to_smol", "group": "P2", "src": "q15", "dst": "smol", "b_emb": False},
    {"name": "P2_smol_to_q15", "group": "P2", "src": "smol", "dst": "q15", "b_emb": False},
    {"name": "Popt_q15_to_q15i", "group": "Popt", "src": "q15", "dst": "q15i", "b_emb": False},
]

CURVE_GRID = (15, 30, 45, 100, 250, 500, 1000)
COMPARE_N = 90
NESTED_SEED_OFFSET = 7
BOOTSTRAP_OFFSET = 70
FP16_MAX = float(np.finfo(np.float16).max)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_probes(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append(
                {
                    "id": row["id"],
                    "relation": row["relation"],
                    "template": row["template"],
                    "subject": row["subject"],
                    "answer": row["answer"],
                    "answer_confidence": row["answer_confidence"],
                    "template_index": int(row["template_index"]),
                    "i1_item": bool(row["i1_item"]),
                }
            )
    return rows


def annotate_v2(tokenizer, records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep an item when the subject span tokenizes. Blank answers need no answer token."""
    kept = []
    dropped = []
    for record in records:
        positions, tokens = _subject_tokens(tokenizer, record["template"], record["subject"])
        blank = record["answer_confidence"] == "blank" or record["answer"] == ""
        if blank:
            answer_id, answer_token, aligned = None, None, True
        else:
            answer_id, answer_token, aligned = _answer_token(tokenizer, record["template"], record["answer"])
        encoded = tokenizer(record["template"], add_special_tokens=True)
        input_ids = list(encoded["input_ids"])
        annotated = dict(record)
        annotated["input_ids"] = input_ids
        annotated["subject_positions"] = positions
        annotated["subject_tokens"] = tokens
        annotated["n_subject_tokens"] = len(positions)
        annotated["answer_first_token_id"] = answer_id
        annotated["answer_first_token"] = answer_token
        if len(positions) < 1:
            annotated["drop_reason"] = "subject_not_found"
            dropped.append(annotated)
            continue
        if not aligned:
            annotated["drop_reason"] = "answer_alignment"
            dropped.append(annotated)
            continue
        if positions[-1] >= len(input_ids):
            annotated["drop_reason"] = "position_out_of_range"
            dropped.append(annotated)
            continue
        kept.append(annotated)
    return kept, dropped


def _fill_residual(model, sequences, positions, batch_size: int, out: np.ndarray, row_offset: int) -> dict:
    device = next(model.parameters()).device
    n_layers = int(model.config.num_hidden_layers)
    patcher = ResidualPatcher(model)
    stats = {"overflow": 0, "max_abs": 0.0}
    cursor = row_offset
    for start in range(0, len(sequences), batch_size):
        chunk_seq = sequences[start : start + batch_size]
        chunk_pos = positions[start : start + batch_size]
        ids, mask, _lengths = _collate_ids(chunk_seq, device)
        embeds = model.model.embed_tokens(ids)
        _logits, residual = patcher.capture(embeds, mask)
        for row, position in enumerate(chunk_pos):
            stacked = []
            for layer in range(n_layers):
                vector = residual[layer][row, position].detach().to(dtype=torch.float32, device="cpu").numpy()
                stacked.append(vector)
            block = np.stack(stacked, axis=0)
            if not np.isfinite(block).all():
                raise FloatingPointError("nonfinite residual while caching keys")
            peak = float(np.max(np.abs(block)))
            stats["max_abs"] = max(stats["max_abs"], peak)
            overflow = np.abs(block) > FP16_MAX
            stats["overflow"] += int(np.sum(overflow))
            if np.any(overflow):
                block = np.clip(block, -FP16_MAX, FP16_MAX)
            out[cursor] = block.astype(np.float16)
            cursor += 1
        del residual, embeds, ids, mask
    return stats


def extract_model(spec: dict, probes: list[dict], args, cache_dir: Path, probes_sha: str) -> dict:
    started = time.perf_counter()
    print(f"extract {spec['short']} {spec['name']}", flush=True)
    tokenizer = load_tokenizer(spec)
    kept, dropped = annotate_v2(tokenizer, probes)
    model, dtype, device, hook_metrics, runtime_notes = choose_runtime(spec, tokenizer)
    training = describe_training(spec, tokenizer, model)
    n_layers = int(training["num_hidden_layers"])
    hidden = int(training["hidden_size"])
    try:
        scored = []
        for record in kept:
            if record["answer_first_token_id"] is None:
                continue
            scored.append(
                {
                    "id": record["id"],
                    "relation": record["relation"],
                    "subject": record["subject"],
                    "answer": record["answer"],
                    "template": record["template"],
                    "input_ids": record["input_ids"],
                    "subject_positions": record["subject_positions"],
                    "answer_id": int(record["answer_first_token_id"]),
                }
            )
        correct = filter_correct(model, scored, args.batch_size)
        correct_ids = {row["id"] for row in correct}
        print(f"  {spec['short']} correct {len(correct_ids)} / {len(scored)} scored, kept {len(kept)}", flush=True)
        keys = np.empty((len(kept), n_layers, hidden), dtype=np.float16)
        lex_keys = np.empty((len(kept), n_layers, hidden), dtype=np.float16)
        sequences = [row["input_ids"] for row in kept]
        positions = [row["subject_positions"][-1] for row in kept]
        key_stats = _fill_residual(model, sequences, positions, args.batch_size, keys, 0)
        print(f"  {spec['short']} relation keys cached", flush=True)
        lex_sequences = []
        lex_positions = []
        for row in kept:
            lex_ids, lex_pos = lex_encode(tokenizer, row["template"], row["subject"])
            lex_sequences.append(lex_ids)
            lex_positions.append(lex_pos)
        lex_stats = _fill_residual(model, lex_sequences, lex_positions, args.batch_size, lex_keys, 0)
        print(f"  {spec['short']} B-lex keys cached", flush=True)
        weight = model.model.embed_tokens.weight.detach().to(dtype=torch.float32, device="cpu")
        embed = np.empty((len(kept), hidden), dtype=np.float16)
        for index, row in enumerate(kept):
            token_id = int(row["input_ids"][row["subject_positions"][-1]])
            vector = weight[token_id].numpy()
            if not np.isfinite(vector).all():
                raise FloatingPointError("nonfinite embedding")
            embed[index] = vector.astype(np.float16)
        del weight
    finally:
        _release(model)

    offsets = np.zeros(len(kept) + 1, dtype=np.int64)
    flat: list[int] = []
    for index, row in enumerate(kept):
        flat.extend(int(token) for token in row["input_ids"])
        offsets[index + 1] = len(flat)
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"{spec['short']}.npz"
    partial = cache_dir / f"{spec['short']}.partial.npz"
    np.savez(
        partial,
        ids=np.array([row["id"] for row in kept]),
        keys=keys,
        lex_keys=lex_keys,
        embed_last=embed,
        correct=np.array([row["id"] in correct_ids for row in kept]),
        answer_id=np.array([(-1 if row["answer_first_token_id"] is None else int(row["answer_first_token_id"])) for row in kept], dtype=np.int32),
        n_subject_tokens=np.array([row["n_subject_tokens"] for row in kept], dtype=np.int16),
        last_subject_pos=np.array([row["subject_positions"][-1] for row in kept], dtype=np.int16),
        template_index=np.array([row["template_index"] for row in kept], dtype=np.int8),
        input_offsets=offsets,
        input_ids=np.array(flat, dtype=np.int32),
        subject=np.array([row["subject"] for row in kept]),
        relation=np.array([row["relation"] for row in kept]),
        answer=np.array([row["answer"] for row in kept]),
        answer_confidence=np.array([row["answer_confidence"] for row in kept]),
        template=np.array([row["template"] for row in kept]),
    )
    partial.replace(npz_path)
    correct_rows = [row for row in kept if row["id"] in correct_ids]
    meta = {
        "short": spec["short"],
        "name": spec["name"],
        "revision": spec["revision"],
        "family": spec["family"],
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "hook_roundtrip": hook_metrics,
        "runtime_attempts": runtime_notes,
        "training": training,
        "n_probe_items": len(probes),
        "n_annotated": len(kept),
        "n_dropped_tokenization": len(dropped),
        "dropped_tokenization": [
            {"id": row["id"], "reason": row["drop_reason"], "n_subject_tokens": row["n_subject_tokens"]}
            for row in dropped
        ],
        "n_correct": len(correct_ids),
        "correct_by_relation": dict(sorted(Counter(row["relation"] for row in correct_rows).items())),
        "correct_by_subject_token_count": {
            str(k): v for k, v in sorted(Counter(row["n_subject_tokens"] for row in correct_rows).items())
        },
        "n_layers": n_layers,
        "hidden_size": hidden,
        "key_max_abs": key_stats["max_abs"],
        "key_fp16_overflow_values": key_stats["overflow"],
        "lex_max_abs": lex_stats["max_abs"],
        "lex_fp16_overflow_values": lex_stats["overflow"],
        "probes_sha256": probes_sha,
        "extract_runtime_sec": time.perf_counter() - started,
        "cache_npz": str(npz_path.relative_to(ROOT)) if npz_path.is_relative_to(ROOT) else str(npz_path),
    }
    (cache_dir / f"{spec['short']}.json").write_text(json.dumps(json_safe(meta), indent=2) + "\n", encoding="utf-8")
    print(
        f"  {spec['short']} cache {npz_path.name} max_abs {key_stats['max_abs']:.4g} "
        f"overflow {key_stats['overflow']}",
        flush=True,
    )
    return meta


class KeyBundle:
    def __init__(self, npz_path: Path, meta: dict, load_arrays: bool):
        data = np.load(npz_path)
        self.ids = [str(x) for x in data["ids"].tolist()]
        self.correct = np.array(data["correct"]).astype(bool)
        self.answer_id = np.array(data["answer_id"]).astype(np.int32)
        self.n_tokens = np.array(data["n_subject_tokens"]).astype(np.int16)
        self.last_pos = np.array(data["last_subject_pos"]).astype(np.int16)
        self.template_index = np.array(data["template_index"]).astype(np.int8)
        self.subjects = [str(x) for x in data["subject"].tolist()]
        self.relations = [str(x) for x in data["relation"].tolist()]
        self.answers = [str(x) for x in data["answer"].tolist()]
        self.confidence = [str(x) for x in data["answer_confidence"].tolist()]
        self.offsets = np.array(data["input_offsets"]).astype(np.int64)
        self.flat_ids = np.array(data["input_ids"]).astype(np.int32)
        self.index = {item_id: index for index, item_id in enumerate(self.ids)}
        self.meta = meta
        self.hidden = int(meta["hidden_size"])
        self.n_layers = int(meta["n_layers"])
        self.short = meta["short"]
        self.keys = None
        self.lex_keys = None
        self.embed = None
        if load_arrays:
            self.keys = np.array(data["keys"])
            self.lex_keys = np.array(data["lex_keys"])
            self.embed = np.array(data["embed_last"])
        data.close()

    def input_ids(self, index: int) -> list[int]:
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        return self.flat_ids[start:end].tolist()

    def view(self, item_id: str) -> dict:
        index = self.index[item_id]
        return {
            "id": item_id,
            "relation": self.relations[index],
            "subject": self.subjects[index],
            "answer": self.answers[index],
            "input_ids": self.input_ids(index),
            "subject_positions": [int(self.last_pos[index])],
            "answer_id": int(self.answer_id[index]),
            "n_subject_tokens": int(self.n_tokens[index]),
        }

    def stack(self, ids: list[str], layer: int, kind: str) -> np.ndarray:
        table = {"keys": self.keys, "lex": self.lex_keys, "embed": self.embed}[kind]
        if table is None:
            raise RuntimeError("key arrays are not loaded")
        indexes = [self.index[item_id] for item_id in ids]
        if kind == "embed":
            return table[indexes].astype(np.float64)
        return table[indexes, layer].astype(np.float64)

    def vector(self, item_id: str, layer: int, kind: str) -> np.ndarray:
        return self.stack([item_id], layer, kind)[0]


def load_bundle(cache_dir: Path, short: str, load_arrays: bool) -> KeyBundle:
    meta = json.loads((cache_dir / f"{short}.json").read_text(encoding="utf-8"))
    return KeyBundle(cache_dir / f"{short}.npz", meta, load_arrays=load_arrays)


def intersect_ids(src: KeyBundle, dst: KeyBundle, subjects: set[str] | None, predicate) -> list[str]:
    found = []
    for item_id in src.ids:
        if item_id not in dst.index:
            continue
        left = src.index[item_id]
        right = dst.index[item_id]
        if src.subjects[left] != dst.subjects[right] or src.relations[left] != dst.relations[right]:
            raise AssertionError(f"probe id {item_id} disagrees across models")
        if subjects is not None and src.subjects[left] not in subjects:
            continue
        if predicate(left, right):
            found.append(item_id)
    return sorted(found)


def fit_ids_for(src: KeyBundle, dst: KeyBundle, subjects: set[str]) -> list[str]:
    return intersect_ids(src, dst, subjects, lambda _left, _right: True)


def eval_ids_for(src: KeyBundle, dst: KeyBundle, subjects: set[str]) -> list[str]:
    def _ok(left: int, right: int) -> bool:
        return (
            int(src.template_index[left]) == 1
            and src.confidence[left] == "high"
            and dst.confidence[right] == "high"
            and bool(src.correct[left])
            and bool(dst.correct[right])
        )

    return intersect_ids(src, dst, subjects, _ok)


def correct_fit_ids(src: KeyBundle, dst: KeyBundle, fit_ids: list[str]) -> list[str]:
    kept = []
    for item_id in fit_ids:
        left = src.index[item_id]
        right = dst.index[item_id]
        if src.confidence[left] != "high" or dst.confidence[right] != "high":
            continue
        if bool(src.correct[left]) and bool(dst.correct[right]):
            kept.append(item_id)
    return kept


def make_pairs(src: KeyBundle, dst: KeyBundle, ids: list[str], max_pairs: int, seed: int) -> tuple[list[dict], dict]:
    items = []
    for item_id in ids:
        left = src.index[item_id]
        right = dst.index[item_id]
        items.append(
            {
                "id": item_id,
                "relation": dst.relations[right],
                "subject": dst.subjects[right],
                "answer": dst.answers[right],
                "answer_id": int(dst.answer_id[right]),
                "n_subject_tokens_src": int(src.n_tokens[left]),
                "n_subject_tokens_dst": int(dst.n_tokens[right]),
            }
        )
    built = build_relation_pairs(items, max_pairs=max_pairs, seed=seed)
    pairs = []
    for pair in built["pairs"]:
        source = items[pair["a"]]
        target = items[pair["b"]]
        pairs.append(
            {
                "source_id": source["id"],
                "target_id": target["id"],
                "source_subject": source["subject"],
                "target_subject": target["subject"],
                "relation": pair["relation"],
                "n_subject_tokens_src": source["n_subject_tokens_src"],
                "n_subject_tokens_dst": target["n_subject_tokens_dst"],
            }
        )
    meta = {key: value for key, value in built.items() if key != "pairs"}
    meta["n_pairs"] = len(pairs)
    meta["n_items"] = len(items)
    return pairs, meta


def patch_hits(model, dst: KeyBundle, pairs: list[dict], vectors: list[np.ndarray], layer: int, batch_size: int) -> list[bool]:
    dst_items = []
    for pair in pairs:
        target = dst.view(pair["target_id"])
        target["_target_answer_id"] = int(dst.answer_id[dst.index[pair["source_id"]]])
        dst_items.append(target)
        if vectors[0].shape[-1] != dst.hidden:
            raise ValueError(f"vector dim {vectors[0].shape} != hidden {dst.hidden}")
    return eval_vectors(model, dst_items, [np.asarray(vector, dtype=np.float32) for vector in vectors], layer, batch_size)


def mapped_vectors(src: KeyBundle, pairs: list[dict], layer: int, fitted: dict) -> list[np.ndarray]:
    return [apply_map(src.vector(pair["source_id"], layer, "keys"), fitted) for pair in pairs]


def control_vectors(src: KeyBundle, pairs: list[dict], layer: int, fitted: dict, kind: str, seed: int, map_ids: list[str], dst: KeyBundle):
    if kind == "C1":
        rng = np.random.default_rng(seed + 30)
        c1 = {
            "R": random_orthogonal(fitted["d_B"], fitted["d_A"], rng),
            "s": fitted["s"],
            "mu_A": fitted["mu_A"],
            "mu_B": fitted["mu_B"],
        }
        return mapped_vectors(src, pairs, layer, c1), map_payload(fitted) | {"control": "C1", "note": "random orthogonal, fitted scale and means"}
    if kind == "C2":
        rng = np.random.default_rng(seed + 40)
        z_a = src.stack(map_ids, layer, "keys")
        z_b = dst.stack(map_ids, layer, "keys")
        shuffled = z_b[rng.permutation(len(map_ids))]
        c2 = fit_procrustes(z_a, shuffled)
        return mapped_vectors(src, pairs, layer, c2), map_payload(c2)
    if kind == "C3":
        base = mapped_vectors(src, pairs, layer, fitted)
        return [random_same_norm(base[index], seed + 50, index, layer) for index in range(len(pairs))], None
    raise KeyError(kind)


def unique_subject_embed_ids(src: KeyBundle, dst: KeyBundle, fit_ids: list[str]) -> list[str]:
    """One embedding row per fit subject, preferring template 1."""
    chosen = {}
    for item_id in fit_ids:
        subject = src.subjects[src.index[item_id]]
        previous = chosen.get(subject)
        if previous is None:
            chosen[subject] = item_id
            continue
        if int(src.template_index[src.index[item_id]]) == 1 and int(src.template_index[src.index[previous]]) != 1:
            chosen[subject] = item_id
    return [chosen[subject] for subject in sorted(chosen)]


def hits_payload(pairs: list[dict], hits: list[bool]) -> dict:
    payload = rate_ci(hits)
    payload["stratified"] = stratify(pairs, hits)
    payload["hits"] = [int(bool(hit)) for hit in hits]
    return payload


def bootstrap_block(pairs: list[dict], hit_map: dict[str, list[bool]], n_resamples: int, seed: int) -> dict:
    subjects = [pair["source_subject"] for pair in pairs]
    return cluster_bootstrap_rates(subjects, hit_map, n_resamples, seed)


def multi_mask(pairs: list[dict]) -> list[bool]:
    return [pair["n_subject_tokens_src"] != 1 for pair in pairs]


def subset_hits(hits: list[bool], mask: list[bool]) -> list[bool]:
    return [hit for hit, keep in zip(hits, mask) if keep]


def bar_from_hits(pairs, rot, self_hits, lex, c1, c2, c3, n_resamples: int, seed: int) -> dict:
    hit_map = {"rotation": rot, "self_swap": self_hits, "b_lex": lex, "C1": c1, "C2": c2, "C3": c3}
    boot = bootstrap_block(pairs, hit_map, n_resamples, seed)
    overall = shared_key_checks(
        rate_ci(rot)["rate"],
        rate_ci(self_hits)["rate"],
        rate_ci(lex)["rate"],
        [rate_ci(c1)["rate"], rate_ci(c2)["rate"], rate_ci(c3)["rate"]],
        (boot.get("rotation_minus_b_lex") or {}).get("low"),
    )
    mask = multi_mask(pairs)
    multi_pairs = [pair for pair, keep in zip(pairs, mask) if keep]
    multi_n = len(multi_pairs)
    multi = {"applies": multi_n >= 30, "n_pairs": multi_n, "n_subjects": len({pair["source_subject"] for pair in multi_pairs})}
    if multi_n >= 30:
        multi_hits = {name: subset_hits(vals, mask) for name, vals in hit_map.items()}
        multi_boot = bootstrap_block(multi_pairs, multi_hits, n_resamples, seed + 1)
        multi["bootstrap"] = multi_boot
        multi["checks"] = shared_key_checks(
            rate_ci(multi_hits["rotation"])["rate"],
            rate_ci(multi_hits["self_swap"])["rate"],
            rate_ci(multi_hits["b_lex"])["rate"],
            [rate_ci(multi_hits["C1"])["rate"], rate_ci(multi_hits["C2"])["rate"], rate_ci(multi_hits["C3"])["rate"]],
            (multi_boot.get("rotation_minus_b_lex") or {}).get("low"),
        )
        multi["holds"] = bool(multi["checks"]["holds"])
    else:
        multi["checks"] = None
        multi["holds"] = None
    overall["multi_token_A"] = multi
    overall["holds_with_multi"] = bool(overall["holds"] and (multi["holds"] is not False))
    overall["bootstrap"] = boot
    return overall


def plot_depth(path: Path, rows: list[dict], title: str) -> None:
    fig, axis = plt.subplots(figsize=(8.0, 4.6))
    xs = [row["l_B"] for row in rows]
    for key, label in (
        ("rotation", "rotation (best l_A on val)"),
        ("self_swap", "self-swap"),
        ("b_lex", "B-lex"),
    ):
        axis.plot(xs, [row[key]["rate"] for row in rows], marker="o", label=label)
    axis.set_xlabel("l_B (target layer index)")
    axis.set_ylabel("validation transfer")
    axis.set_ylim(-0.02, 1.02)
    axis.legend(loc="best")
    axis.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_curve(path: Path, points: list[dict], title: str) -> None:
    fig, axis = plt.subplots(figsize=(8.0, 4.6))
    xs = [row["n"] for row in points]
    ys = [row["rate"] if row["rate"] is not None else np.nan for row in points]
    axis.plot(xs, ys, marker="o")
    axis.set_xlabel("fit keys n")
    axis.set_ylabel("validation transfer")
    axis.set_ylim(-0.02, 1.02)
    axis.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def rel_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def run_direction(direction, src: KeyBundle, dst: KeyBundle, model, args, split: dict, out_dir: Path) -> dict:
    started = time.perf_counter()
    print(f"direction {direction['name']}", flush=True)
    grid_a = layer_grid(src.n_layers, args.n_grid)
    grid_b = layer_grid(dst.n_layers, args.n_grid)
    fit_subjects = set(split["fit_subjects"])
    val_subjects = set(split["validation_subjects"])
    test_subjects = set(split["test_subjects"])
    map_ids = fit_ids_for(src, dst, fit_subjects)
    nested = nested_prefix_ids(map_ids, args.seed + NESTED_SEED_OFFSET)
    if nested and set(nested) != set(map_ids):
        raise AssertionError("nested order is not the fit set")
    # The full fit uses this order so the max-n curve is the same map as cell selection.
    map_ids = nested
    val_item_ids = eval_ids_for(src, dst, val_subjects)
    test_item_ids = eval_ids_for(src, dst, test_subjects)
    val_pairs, val_meta = make_pairs(src, dst, val_item_ids, args.max_val_pairs, args.seed + 10)
    test_pairs, test_meta = make_pairs(src, dst, test_item_ids, args.max_test_pairs, args.seed + 20)
    points = curve_ns(len(nested), CURVE_GRID, COMPARE_N) if not args.smoke else []
    if args.smoke and len(nested) >= 1:
        half = max(1, len(nested) // 2)
        points = sorted({half, len(nested)})
    payload = {
        "name": direction["name"],
        "group": direction["group"],
        "src": src.short,
        "dst": dst.short,
        "b_emb_applicable": bool(direction["b_emb"]),
        "grid_A": grid_a,
        "grid_B": grid_b,
        "layer_labels_A": [layer_label(i, src.n_layers) for i in grid_a],
        "layer_labels_B": [layer_label(i, dst.n_layers) for i in grid_b],
        "n_map_fit": len(map_ids),
        "n_val_items": len(val_item_ids),
        "n_test_items": len(test_item_ids),
        "val_pairs": val_meta,
        "test_pairs": test_meta,
        "map_fit_id_order": nested,
        "curve_ns": points,
    }
    if len(map_ids) < 2 or not val_pairs:
        payload["status"] = "skipped"
        payload["skip_reason"] = {"n_map_fit": len(map_ids), "n_val_pairs": len(val_pairs)}
        payload["runtime_sec"] = time.perf_counter() - started
        return payload

    heatmap = np.full((len(grid_a), len(grid_b)), np.nan, dtype=np.float64)
    heatmap_k = np.zeros_like(heatmap, dtype=np.int32)
    for i, l_a in enumerate(grid_a):
        z_a = src.stack(map_ids, l_a, "keys")
        for j, l_b in enumerate(grid_b):
            fitted = fit_procrustes(z_a, dst.stack(map_ids, l_b, "keys"))
            vectors = mapped_vectors(src, val_pairs, l_a, fitted)
            hits = patch_hits(model, dst, val_pairs, vectors, l_b, args.batch_size)
            stats = rate_ci(hits)
            heatmap[i, j] = np.nan if stats["rate"] is None else stats["rate"]
            heatmap_k[i, j] = stats["k"]
        print(f"  val heatmap source layer {l_a} ({i + 1}/{len(grid_a)})", flush=True)
    selected = select_layer_cell(heatmap, grid_a, grid_b)
    l_a = selected["l_A"]
    l_b = selected["l_B"]
    payload["val_heatmap"] = {"rate": heatmap.tolist(), "k": heatmap_k.tolist(), "n": len(val_pairs)}
    payload["selected"] = {
        **selected,
        "l_A_label": None if l_a is None else layer_label(l_a, src.n_layers),
        "l_B_label": None if l_b is None else layer_label(l_b, dst.n_layers),
        "map": None,
        "fit": "default_all_tokenized_fit_keys",
    }
    if l_a is None or l_b is None:
        payload["status"] = "skipped"
        payload["skip_reason"] = {"selected": selected}
        payload["runtime_sec"] = time.perf_counter() - started
        return payload
    fitted = fit_procrustes(src.stack(map_ids, l_a, "keys"), dst.stack(map_ids, l_b, "keys"))
    payload["selected"]["map"] = map_payload(fitted)

    curve = []
    for n_fit in points:
        subset = nested[:n_fit]
        fitted = fit_procrustes(src.stack(subset, l_a, "keys"), dst.stack(subset, l_b, "keys"))
        vectors = mapped_vectors(src, val_pairs, l_a, fitted)
        hits = patch_hits(model, dst, val_pairs, vectors, l_b, args.batch_size)
        stats = rate_ci(hits)
        curve.append(
            {
                "n": int(n_fit),
                "n_pairs": stats["n"],
                "k": stats["k"],
                "rate": stats["rate"],
                "wilson95_low": stats["wilson95_low"],
                "wilson95_high": stats["wilson95_high"],
                "map": map_payload(fitted),
                "split": "validation",
            }
        )
        print(f"  val curve n={n_fit} rate={curve[-1]['rate']}", flush=True)
    payload["learning_curve_validation"] = curve
    payload["transfer_rises_with_n"] = transfer_rise(curve, COMPARE_N, 0.10)
    payload["saturation"] = saturation_label(curve, 0.01)

    best_la = {}
    for j, lb in enumerate(grid_b):
        column = heatmap[:, j]
        if not np.isfinite(column).any():
            continue
        best_la[int(lb)] = int(grid_a[int(np.nanargmax(column))])
    depth_rows = []
    for lb in grid_b:
        la_star = best_la[int(lb)]
        self_hits = patch_hits(
            model, dst, val_pairs, [dst.vector(pair["source_id"], lb, "keys") for pair in val_pairs], lb, args.batch_size
        )
        lex_hits = patch_hits(
            model, dst, val_pairs, [dst.vector(pair["source_id"], lb, "lex") for pair in val_pairs], lb, args.batch_size
        )
        # The heatmap already scored rotation on these validation pairs. Wilson needs only k and n.
        rot_k = int(heatmap_k[grid_a.index(la_star), grid_b.index(lb)])
        rot_stats = rate_ci([True] * rot_k + [False] * (len(val_pairs) - rot_k))
        depth_rows.append(
            {
                "l_B": int(lb),
                "l_B_label": layer_label(lb, dst.n_layers),
                "best_l_A_on_val": int(la_star),
                "best_l_A_label": layer_label(la_star, src.n_layers),
                "rotation": {key: rot_stats[key] for key in ("n", "k", "rate", "wilson95_low", "wilson95_high")},
                "self_swap": {key: rate_ci(self_hits)[key] for key in ("n", "k", "rate", "wilson95_low", "wilson95_high")},
                "b_lex": {key: rate_ci(lex_hits)[key] for key in ("n", "k", "rate", "wilson95_low", "wilson95_high")},
                "split": "validation",
            }
        )
        print(f"  val depth l_B={lb}", flush=True)
    payload["validation_depth"] = depth_rows

    if not test_pairs:
        payload["status"] = "no_test_pairs"
        payload["runtime_sec"] = time.perf_counter() - started
        payload["plots"] = _write_plots(out_dir, direction, grid_a, grid_b, heatmap, depth_rows, curve, src.short, dst.short)
        return payload

    rot = patch_hits(model, dst, test_pairs, mapped_vectors(src, test_pairs, l_a, fitted), l_b, args.batch_size)
    self_hits = patch_hits(
        model, dst, test_pairs, [dst.vector(pair["source_id"], l_b, "keys") for pair in test_pairs], l_b, args.batch_size
    )
    lex_hits = patch_hits(
        model, dst, test_pairs, [dst.vector(pair["source_id"], l_b, "lex") for pair in test_pairs], l_b, args.batch_size
    )
    c1_vecs, _c1_meta = control_vectors(src, test_pairs, l_a, fitted, "C1", args.seed, map_ids, dst)
    c2_vecs, c2_meta = control_vectors(src, test_pairs, l_a, fitted, "C2", args.seed, map_ids, dst)
    c3_vecs, _c3_meta = control_vectors(src, test_pairs, l_a, fitted, "C3", args.seed, map_ids, dst)
    c1 = patch_hits(model, dst, test_pairs, c1_vecs, l_b, args.batch_size)
    c2 = patch_hits(model, dst, test_pairs, c2_vecs, l_b, args.batch_size)
    c3 = patch_hits(model, dst, test_pairs, c3_vecs, l_b, args.batch_size)
    test_block = {
        "evaluated_once": True,
        "fit": "default_all_tokenized_fit_keys",
        "n_fit": len(map_ids),
        "rotation": hits_payload(test_pairs, rot),
        "self_swap": hits_payload(test_pairs, self_hits),
        "b_lex": hits_payload(test_pairs, lex_hits),
        "C1_random_orthogonal": hits_payload(test_pairs, c1),
        "C2_shuffled_pairs": {**hits_payload(test_pairs, c2), "map": c2_meta},
        "C3_random_same_norm": hits_payload(test_pairs, c3),
        "b_emb": None,
    }
    test_block["rotation_over_self_swap"] = ratio_or_none(test_block["rotation"]["rate"], test_block["self_swap"]["rate"])
    if direction["b_emb"]:
        emb_ids = unique_subject_embed_ids(src, dst, map_ids)
        emb_fit = fit_procrustes(src.stack(emb_ids, 0, "embed"), dst.stack(emb_ids, 0, "embed"))
        emb_vecs = mapped_vectors(src, test_pairs, l_a, emb_fit)
        emb_hits = patch_hits(model, dst, test_pairs, emb_vecs, l_b, args.batch_size)
        test_block["b_emb"] = {**hits_payload(test_pairs, emb_hits), "map": map_payload(emb_fit), "n_embed_subjects": len(emb_ids)}
    boot_n = 20 if args.smoke else 1000
    test_block["shared_key_checks"] = bar_from_hits(test_pairs, rot, self_hits, lex_hits, c1, c2, c3, boot_n, args.seed + BOOTSTRAP_OFFSET)
    multi_from_hits = sum(1 for hit, keep in zip(rot, multi_mask(test_pairs)) if keep and hit)
    multi_row = test_block["rotation"]["stratified"]["by_A_token"].get("multi")
    if multi_row is not None and multi_row["k"] != multi_from_hits:
        raise AssertionError("multi-token rotation count disagrees with the pair hits")
    payload["test_selected"] = test_block

    correct_set = set(correct_fit_ids(src, dst, map_ids))
    ablation_ids = [item_id for item_id in map_ids if item_id in correct_set]
    ablation = {
        "label": "secondary",
        "fit": "both_models_correct_only",
        "n_fit": len(ablation_ids),
        "same_test_pairs": True,
        "same_selected_cell": True,
    }
    if len(ablation_ids) >= 2:
        abl_fit = fit_procrustes(src.stack(ablation_ids, l_a, "keys"), dst.stack(ablation_ids, l_b, "keys"))
        abl_rot = patch_hits(model, dst, test_pairs, mapped_vectors(src, test_pairs, l_a, abl_fit), l_b, args.batch_size)
        abl_c1, _ = control_vectors(src, test_pairs, l_a, abl_fit, "C1", args.seed + 3, ablation_ids, dst)
        abl_c2, abl_c2_meta = control_vectors(src, test_pairs, l_a, abl_fit, "C2", args.seed + 3, ablation_ids, dst)
        abl_c3, _ = control_vectors(src, test_pairs, l_a, abl_fit, "C3", args.seed + 3, ablation_ids, dst)
        ablation["map"] = map_payload(abl_fit)
        ablation["rotation"] = hits_payload(test_pairs, abl_rot)
        ablation["self_swap"] = {"reused_from_primary": True, **{k: test_block["self_swap"][k] for k in ("n", "k", "rate", "wilson95_low", "wilson95_high")}}
        ablation["b_lex"] = {"reused_from_primary": True, **{k: test_block["b_lex"][k] for k in ("n", "k", "rate", "wilson95_low", "wilson95_high")}}
        ablation["C1_random_orthogonal"] = hits_payload(test_pairs, patch_hits(model, dst, test_pairs, abl_c1, l_b, args.batch_size))
        ablation["C2_shuffled_pairs"] = {**hits_payload(test_pairs, patch_hits(model, dst, test_pairs, abl_c2, l_b, args.batch_size)), "map": abl_c2_meta}
        ablation["C3_random_same_norm"] = hits_payload(test_pairs, patch_hits(model, dst, test_pairs, abl_c3, l_b, args.batch_size))
        ablation["rotation_over_self_swap"] = ratio_or_none(ablation["rotation"]["rate"], test_block["self_swap"]["rate"])
        if direction["b_emb"]:
            emb_ids = unique_subject_embed_ids(src, dst, ablation_ids)
            emb_fit = fit_procrustes(src.stack(emb_ids, 0, "embed"), dst.stack(emb_ids, 0, "embed"))
            emb_hits = patch_hits(model, dst, test_pairs, mapped_vectors(src, test_pairs, l_a, emb_fit), l_b, args.batch_size)
            ablation["b_emb"] = {**hits_payload(test_pairs, emb_hits), "map": map_payload(emb_fit), "n_embed_subjects": len(emb_ids)}
    else:
        ablation["status"] = "skipped"
        ablation["skip_reason"] = "fewer than 2 correct-only fit keys"
    payload["secondary_correct_only"] = ablation
    payload["status"] = "ok"
    payload["runtime_sec"] = time.perf_counter() - started
    payload["plots"] = _write_plots(out_dir, direction, grid_a, grid_b, heatmap, depth_rows, curve, src.short, dst.short)
    print(
        f"  selected {payload['selected']['l_A_label']} → {payload['selected']['l_B_label']} "
        f"val={selected['val_rate']} test rot={test_block['rotation']['rate']} "
        f"self={test_block['self_swap']['rate']} n_fit={len(map_ids)}",
        flush=True,
    )
    return payload


def _write_plots(out_dir, direction, grid_a, grid_b, heatmap, depth_rows, curve, src_short, dst_short) -> dict:
    heatmap_path = out_dir / f"heatmap_{direction['name']}.png"
    depth_path = out_dir / f"depth_{direction['name']}.png"
    curve_path = out_dir / f"curve_{direction['name']}.png"
    plot_heatmap(heatmap_path, grid_a, grid_b, heatmap, f"Val transfer {src_short} → {dst_short}")
    plot_depth(depth_path, depth_rows, f"Validation depth {src_short} → {dst_short}")
    plot_curve(curve_path, curve, f"Validation learning curve {src_short} → {dst_short}")
    return {"heatmap": rel_path(heatmap_path), "depth": rel_path(depth_path), "curve": rel_path(curve_path)}


def reading_from(directions: dict) -> dict:
    p2 = {}
    rises = {}
    unsaturated = {}
    for name, block in directions.items():
        if block.get("status") != "ok":
            continue
        rises[name] = block.get("transfer_rises_with_n")
        unsaturated[name] = block.get("saturation")
        if block.get("group") == "P2":
            checks = (block.get("test_selected") or {}).get("shared_key_checks") or {}
            p2[name] = {
                "holds": checks.get("holds_with_multi"),
                "point_holds_without_multi_clause": checks.get("holds"),
                "rotation_over_self_swap": checks.get("rotation_over_self_swap"),
                "rotation_minus_b_lex": checks.get("rotation_minus_b_lex"),
                "bootstrap_low": ((checks.get("bootstrap") or {}).get("rotation_minus_b_lex") or {}).get("low"),
                "controls_all_le_5pct": checks.get("controls_all_le_5pct"),
                "multi_token_A": checks.get("multi_token_A"),
            }
    bar = any(row.get("holds") for row in p2.values()) if p2 else False
    p2_rises = [rises[name]["holds"] for name in p2 if rises.get(name)]
    return {
        "label": "shared_key" if bar else "not_shared_key",
        "shared_key_bar": bar,
        "shared_key_rule": (
            "Either P2 direction, on the single primary test evaluation: rotation >= 40% of that "
            "evaluation's self-swap, rotation - B-lex >= 10 percentage points, clustered-bootstrap "
            "2.5 percentile of rotation - B-lex > 0, and C1-C3 <= 5%. The A-multi stratum must "
            "meet the same inequalities on its own rates when it has at least 30 pairs. "
            "B-emb is not one of C1-C3. The correct-only refit is secondary and is not this bar."
        ),
        "P2": p2,
        "transfer_rises_with_n": {
            "by_direction": rises,
            "any_completed_P2": any(p2_rises) if p2_rises else False,
            "all_completed_P2": all(p2_rises) if p2_rises else False,
            "rule": "Validation transfer at max n exceeds the n=90 point by at least 10 percentage points.",
        },
        "unsaturated": {
            "by_direction": unsaturated,
            "rule": "Unsaturated when validation transfer rises by at least 1 percentage point on the last curve step.",
        },
        "thresholds_unmoved": {
            "shared_key_rotation_over_self_swap": 0.40,
            "shared_key_rotation_minus_b_lex": 0.10,
            "shared_key_bootstrap_diff_low_gt": 0.0,
            "shared_key_controls_max": 0.05,
            "multi_token_min_n": 30,
            "transfer_rise_margin": 0.10,
            "transfer_rise_compare_n": 90,
            "unsaturated_last_step": 0.01,
        },
    }


def render_summary(results: dict) -> str:
    lines = [
        "# I2b scaled-fit summary",
        "",
        "Numbers in this file are copied from `results.json` by `interp/run_i2b.py`.",
        "Runtimes are run-log observations.",
        "",
        f"Status: {results.get('status')}. Reading: **{results['reading'].get('label')}**.",
        f"Shared-key bar: {results['reading'].get('shared_key_bar')}.",
        f"Seed {results['seed']}. n_grid {results['n_grid']}. "
        f"val cap {results['max_val_pairs']}. test cap {results['max_test_pairs']}.",
        "",
    ]
    if results.get("protocol_cuts"):
        lines.append("Protocol cuts: " + json.dumps(results["protocol_cuts"]))
        lines.append("")
    for short, block in results["models"].items():
        training = block["training"]
        lines.append(f"## Model {short}")
        lines.append("")
        lines.append(
            f"`{block['name']}` @ `{block['revision']}` on {block['device']} {block['dtype']}. "
            f"kind={training['kind']}. layers={training['num_hidden_layers']} hidden={training['hidden_size']}. "
            f"correct {block['n_correct']} / {block['n_annotated']} kept "
            f"(dropped {block['n_dropped_tokenization']})."
        )
        lines.append("")
    for name, block in results["directions"].items():
        lines.append(f"## {name}")
        lines.append("")
        if block.get("status") != "ok":
            lines.append(f"Status {block.get('status')}: {json.dumps(block.get('skip_reason'))}")
            lines.append("")
            continue
        selected = block["selected"]
        test = block["test_selected"]
        lines.append(
            f"Selected {selected['l_A_label']} → {selected['l_B_label']}. "
            f"Val rate {selected['val_rate']}. n_map_fit {block['n_map_fit']}. "
            f"Val pairs {block['val_pairs']['n_pairs']}. Test pairs {block['test_pairs']['n_pairs']}."
        )
        lines.append("")
        lines.append("| condition | k | n | rate | Wilson 95% |")
        lines.append("| --- | ---: | ---: | ---: | --- |")
        for key, label in (
            ("rotation", "rotation"),
            ("self_swap", "self-swap"),
            ("b_lex", "B-lex"),
            ("b_emb", "B-emb"),
            ("C1_random_orthogonal", "C1"),
            ("C2_shuffled_pairs", "C2"),
            ("C3_random_same_norm", "C3"),
        ):
            row = test.get(key)
            if not row:
                lines.append(f"| {label} | — | — | — | — |")
                continue
            lines.append(
                f"| {label} | {row['k']} | {row['n']} | {row['rate']:.6f} | "
                f"[{row['wilson95_low']:.6f}, {row['wilson95_high']:.6f}] |"
            )
        checks = test["shared_key_checks"]
        lines.append("")
        lines.append(
            f"rotation / self-swap = {test.get('rotation_over_self_swap')}. "
            f"rotation - B-lex = {checks.get('rotation_minus_b_lex')}. "
            f"bootstrap low = {((checks.get('bootstrap') or {}).get('rotation_minus_b_lex') or {}).get('low')}. "
            f"bar holds_with_multi = {checks.get('holds_with_multi')}."
        )
        rise = block["transfer_rises_with_n"]
        lines.append(
            f"Transfer rises with n: {rise.get('holds')} (delta {rise.get('delta')}). "
            f"Unsaturated: {block['saturation'].get('unsaturated')} "
            f"(last step {block['saturation'].get('last_step')})."
        )
        lines.append("")
        lines.append("Validation curve: " + json.dumps([{"n": row["n"], "k": row["k"], "rate": row["rate"]} for row in block["learning_curve_validation"]]))
        secondary = block["secondary_correct_only"]
        if secondary.get("rotation"):
            lines.append(
                f"Secondary correct-only n_fit {secondary['n_fit']}: rotation {secondary['rotation']['k']}/"
                f"{secondary['rotation']['n']} = {secondary['rotation']['rate']:.6f}."
            )
        else:
            lines.append("Secondary correct-only: " + json.dumps(secondary.get("skip_reason")))
        lines.append("")
        lines.append("Rotation by A/B token count: " + json.dumps(test["rotation"]["stratified"]["by_A_B_token"]))
        lines.append("")
    lines.append("## Reading")
    lines.append("")
    public = {key: value for key, value in results["reading"].items() if key != "P2"}
    lines.append(json.dumps(public, indent=2))
    lines.append("")
    return "\n".join(lines) + "\n"


def write_results(path: Path, results: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(results), indent=2) + "\n", encoding="utf-8")
    (path.parent / "summary.md").write_text(render_summary(results), encoding="utf-8")


def needed_shorts(only: list[str] | None) -> list[str]:
    shorts = []
    for row in DIRECTIONS:
        if only and row["name"] not in only:
            continue
        shorts.append(row["src"])
        shorts.append(row["dst"])
    return [short for short in MODELS if short in set(shorts)]


def smoke_probes(probes: list[dict], split: dict) -> list[dict]:
    capitals = {
        row["subject"]
        for row in probes
        if row["relation"] == "country_capital" and row["template_index"] == 1 and row["answer_confidence"] == "high"
    }
    val = [subject for subject in split["validation_subjects"] if subject in capitals][:8]
    keep = set(split["fit_subjects"][:10]) | set(split["test_subjects"][:8]) | set(val)
    return [row for row in probes if row["subject"] in keep]


def time_patch(model, bundle: KeyBundle, batch_size: int) -> float:
    ids = bundle.ids[: min(batch_size, len(bundle.ids))]
    if not ids:
        return float("nan")
    sequences = [bundle.view(item_id)["input_ids"] for item_id in ids]
    positions = [bundle.view(item_id)["subject_positions"][-1] for item_id in ids]
    values = [bundle.vector(item_id, 0, "keys") for item_id in ids]
    started = time.perf_counter()
    from run_i2 import greedy_with_patch

    greedy_with_patch(model, sequences, positions, values, 0, batch_size)
    return (time.perf_counter() - started) / len(ids)


def estimate_item_forwards(directions, bundles, split, args) -> int:
    total = 0
    for direction in directions:
        src = bundles[direction["src"]]
        dst = bundles[direction["dst"]]
        fit_n = len(fit_ids_for(src, dst, set(split["fit_subjects"])))
        val_ids = eval_ids_for(src, dst, set(split["validation_subjects"]))
        test_ids = eval_ids_for(src, dst, set(split["test_subjects"]))
        _val_pairs, val_meta = make_pairs(src, dst, val_ids, args.max_val_pairs, args.seed + 10)
        _test_pairs, test_meta = make_pairs(src, dst, test_ids, args.max_test_pairs, args.seed + 20)
        n_val = val_meta["n_pairs"]
        n_test = test_meta["n_pairs"]
        n_curve = len(curve_ns(fit_n, CURVE_GRID, COMPARE_N))
        cells = args.n_grid * args.n_grid
        total += cells * n_val
        total += n_curve * n_val
        total += args.n_grid * n_val * 2
        test_conds = 6 + (1 if direction["b_emb"] else 0)
        ablation_conds = 4 + (1 if direction["b_emb"] else 0)
        total += (test_conds + ablation_conds) * n_test
    return int(total)


def maybe_cut_protocol(args, bundles, split, directions, sec_per: float) -> dict | None:
    budget = 2.7 * 3600
    estimate = estimate_item_forwards(directions, bundles, split, args) * sec_per
    original = {"n_grid": args.n_grid, "max_val_pairs": args.max_val_pairs, "estimated_patch_sec": estimate}
    if not np.isfinite(estimate) or estimate <= budget:
        return {"applied": False, **original, "sec_per_patched_item": sec_per}
    while estimate > budget and (args.max_val_pairs > 10 or args.n_grid > 4):
        if args.max_val_pairs > 10:
            args.max_val_pairs = max(10, args.max_val_pairs // 2)
        elif args.n_grid > 4:
            args.n_grid -= 2
        estimate = estimate_item_forwards(directions, bundles, split, args) * sec_per
    return {
        "applied": True,
        "reason": "estimated patch time would exceed about 2.7h; validation cap and then the layer grid were reduced; the test cap was not",
        "before": original,
        "after": {"n_grid": args.n_grid, "max_val_pairs": args.max_val_pairs, "estimated_patch_sec": estimate},
        "sec_per_patched_item": sec_per,
        "budget_sec": budget,
    }


def finish_status(results: dict) -> str:
    blocks = list(results["directions"].values())
    if len(blocks) != len([row for row in DIRECTIONS if not results.get("only") or row["name"] in results["only"]]):
        return "PARTIAL"
    if any(block.get("status") != "ok" for block in blocks):
        return "PARTIAL"
    if any(block.get("n_map_fit", 0) < 1000 for block in blocks):
        return "PARTIAL"
    return "COMPLETE"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-grid", type=int, default=8)
    parser.add_argument("--max-val-pairs", type=int, default=60)
    parser.add_argument("--max-test-pairs", type=int, default=100)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.smoke:
        args.n_grid = min(args.n_grid, 2)
        args.max_val_pairs = min(args.max_val_pairs, 4)
        args.max_test_pairs = min(args.max_test_pairs, 4)
        args.batch_size = min(args.batch_size, 8)
        if args.out_dir is None:
            args.out_dir = Path(tempfile.mkdtemp(prefix="i2b-smoke-"))
        if args.cache_dir is None:
            args.cache_dir = args.out_dir / "cache"
        if args.only is None:
            args.only = ["P1_q05_to_q15"]
    if args.out_dir is None:
        args.out_dir = ROOT / "results" / "i2b"
    if args.cache_dir is None:
        args.cache_dir = ROOT / "results" / "i2b" / "cache"

    set_seed(args.seed)
    probes = load_probes(args.data_dir / "probes_v2.jsonl")
    split = json.loads((args.data_dir / "split_v2.json").read_text(encoding="utf-8"))
    if args.smoke:
        probes = smoke_probes(probes, split)
    probes_sha = file_sha256(args.data_dir / "probes_v2.jsonl")
    directions = [row for row in DIRECTIONS if not args.only or row["name"] in args.only]
    shorts = needed_shorts(args.only)
    results = {
        "task": "I2b",
        "smoke": bool(args.smoke),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "n_grid": args.n_grid,
        "max_val_pairs": args.max_val_pairs,
        "max_test_pairs": args.max_test_pairs,
        "only": args.only,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "probes_sha256": probes_sha,
        "n_probe_rows": len(probes),
        "split_counts": split.get("counts"),
        "protocol": {
            "fixed_before_test_evaluation": True,
            "fit": "Every item whose subject is in the fit split and whose subject span tokenizes in both models, any template, any correctness, including blank answers.",
            "validation_pairs": "Template 1, non-blank, both models greedy-correct, up to max_val_pairs per relation, seed+10.",
            "test_pairs": "Same eligibility as validation, up to max_test_pairs per relation, seed+20. I2's per-relation cap, not a post-hoc shrink.",
            "cell_selection": "Argmax of full-n default-map validation transfer. Ties: smaller l_B, then smaller l_A.",
            "learning_curve": "Nested prefixes of a Generator(seed+7) permutation of the sorted fit ids. Sizes 15, 30, 45, 90, 100, 250, 500, 1000, and max. Validation only, at the selected cell. Test only at max n.",
            "depth": "Validation only. best l_A is the validation heatmap column argmax.",
            "bootstrap": "1000 resamples of source subjects, percentile 2.5/97.5, seed+70. Multi-token bootstrap uses seed+71.",
            "b_emb": "P1 only. One embedding row per fit subject, preferring template 1.",
            "correct_only": "Secondary refit at the selected cell. Self-swap and B-lex are reused because they do not depend on the map.",
            "models": {short: {"name": MODELS[short]["name"], "revision": MODELS[short]["revision"]} for short in shorts},
            "skipped_pairs": "P1b skipped. Popt is q15 to q15i only.",
        },
        "runtime_fields_are_run_log_observations": [
            "extract_runtime_sec",
            "runtime_sec",
            "timing",
            "wall_sec",
        ],
        "models": {},
        "directions": {},
        "protocol_cuts": None,
        "timing": {"run_log_observation": True},
        "reading": {"label": "incomplete"},
        "status": "RUNNING",
    }
    write_results(args.out_dir / "results.json", results)

    for short in shorts:
        meta_path = args.cache_dir / f"{short}.json"
        npz_path = args.cache_dir / f"{short}.npz"
        reuse = args.reuse_cache and meta_path.exists() and npz_path.exists()
        if reuse:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            reuse = meta.get("probes_sha256") == probes_sha and meta.get("n_probe_items") == len(probes)
        if reuse:
            print(f"reuse cache {short}", flush=True)
            results["models"][short] = meta
        else:
            results["models"][short] = extract_model(MODELS[short], probes, args, args.cache_dir, probes_sha)
        write_results(args.out_dir / "results.json", results)

    meta_bundles = {short: load_bundle(args.cache_dir, short, load_arrays=False) for short in shorts}
    if not args.smoke:
        first_dst = directions[0]["dst"]
        print(f"timing probe on {first_dst}", flush=True)
        tokenizer = load_tokenizer(MODELS[first_dst])
        model, dtype, device, _metrics, _notes = choose_runtime(MODELS[first_dst], tokenizer)
        timed = load_bundle(args.cache_dir, first_dst, load_arrays=True)
        try:
            sec_per = time_patch(model, timed, args.batch_size)
        finally:
            _release(model)
            del timed
        results["timing"]["sec_per_patched_item"] = sec_per
        results["timing"]["timed_model"] = first_dst
        results["timing"]["timed_device"] = device
        results["timing"]["timed_dtype"] = str(dtype).replace("torch.", "")
        cuts = maybe_cut_protocol(args, meta_bundles, split, directions, sec_per)
        results["protocol_cuts"] = cuts
        results["n_grid"] = args.n_grid
        results["max_val_pairs"] = args.max_val_pairs
        print(json.dumps(json_safe(cuts)), flush=True)
        write_results(args.out_dir / "results.json", results)

    by_dst: dict[str, list[dict]] = defaultdict(list)
    for row in directions:
        by_dst[row["dst"]].append(row)
    wall0 = time.perf_counter()
    for dst_short, rows in by_dst.items():
        print(f"load destination {dst_short} for patching", flush=True)
        tokenizer = load_tokenizer(MODELS[dst_short])
        model, dtype, device, hook_metrics, _notes = choose_runtime(MODELS[dst_short], tokenizer)
        results["models"][dst_short]["patch_device"] = device
        results["models"][dst_short]["patch_dtype"] = str(dtype).replace("torch.", "")
        results["models"][dst_short]["patch_hook_roundtrip"] = hook_metrics
        dst_bundle = load_bundle(args.cache_dir, dst_short, load_arrays=True)
        src_cache: dict[str, KeyBundle] = {}
        try:
            for row in rows:
                if row["src"] not in src_cache:
                    src_cache[row["src"]] = load_bundle(args.cache_dir, row["src"], load_arrays=True)
                block = run_direction(row, src_cache[row["src"]], dst_bundle, model, args, split, args.out_dir)
                results["directions"][row["name"]] = block
                results["reading"] = reading_from(results["directions"])
                write_results(args.out_dir / "results.json", results)
        finally:
            _release(model)
            del dst_bundle, src_cache
    results["timing"]["wall_sec"] = time.perf_counter() - wall0
    results["reading"] = reading_from(results["directions"])
    results["status"] = "SMOKE_OK" if args.smoke and all(block.get("status") == "ok" for block in results["directions"].values()) else finish_status(results)
    if args.smoke and results["status"] != "SMOKE_OK":
        results["status"] = "SMOKE_FAILED"
    write_results(args.out_dir / "results.json", results)
    print(f"wrote {args.out_dir / 'results.json'} status {results['status']} reading {results['reading']['label']}", flush=True)


if __name__ == "__main__":
    main()
