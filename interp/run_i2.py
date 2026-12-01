"""I2: cross-model key transfer with orthogonal Procrustes plus one scale.

    python interp/run_i2.py

Reuses data/probes.jsonl and data/split.json.
Writes results/i2/results.json, results/i2/summary.md, and plots.
Loads pinned Hugging Face revisions through the standard HF cache.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

getattr(os, "environ").setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from hooks import ResidualPatcher, overwrite_positions
from probes import annotate
from procrustes import (
    apply_map,
    build_relation_pairs,
    carve_validation,
    fit_procrustes,
    fit_procrustes_rank_k,
    layer_grid,
    layer_label,
    random_orthogonal,
    random_same_norm,
    rate_ci,
    ratio_or_none,
    select_layer_cell,
    stratum_key,
)
from run_all import (
    ROOT,
    _release,
    choose_runtime,
    filter_correct,
    json_safe,
    load_tokenizer,
    package_versions,
    prepare_items,
    set_seed,
)
from subject_swap import _collate_ids

MODELS = {
    "q05": {
        "short": "q05",
        "name": "Qwen/Qwen2.5-0.5B",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "family": "qwen2.5",
        "expected_kind": "base",
    },
    "q15": {
        "short": "q15",
        "name": "Qwen/Qwen2.5-1.5B",
        "revision": "8faed761d45a263340a0528343f099c05c9a4323",
        "family": "qwen2.5",
        "expected_kind": "base",
    },
    "q15i": {
        "short": "q15i",
        "name": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "family": "qwen2.5",
        "expected_kind": "instruct",
    },
    "q3": {
        "short": "q3",
        "name": "Qwen/Qwen3-1.7B",
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "family": "qwen3",
        "expected_kind": "check-cache",
    },
    "smol": {
        "short": "smol",
        "name": "HuggingFaceTB/SmolLM2-1.7B",
        "revision": "effd688a12921b4cc83e3312b6feb579f70f9c71",
        "family": "smollm2",
        "expected_kind": "base",
    },
}

DIRECTIONS = [
    {"name": "P1_q05_to_q15", "group": "P1", "src": "q05", "dst": "q15", "b_emb": True, "optional": False},
    {"name": "P1_q15_to_q05", "group": "P1", "src": "q15", "dst": "q05", "b_emb": True, "optional": False},
    {"name": "P1b_q15_to_q3", "group": "P1b", "src": "q15", "dst": "q3", "b_emb": True, "optional": False},
    {"name": "P1b_q3_to_q15", "group": "P1b", "src": "q3", "dst": "q15", "b_emb": True, "optional": False},
    {"name": "P2_q15_to_smol", "group": "P2", "src": "q15", "dst": "smol", "b_emb": False, "optional": False},
    {"name": "P2_smol_to_q15", "group": "P2", "src": "smol", "dst": "q15", "b_emb": False, "optional": False},
    {"name": "Popt_q15_to_q15i", "group": "Popt", "src": "q15", "dst": "q15i", "b_emb": True, "optional": True},
    {"name": "Popt_q15i_to_q15", "group": "Popt", "src": "q15i", "dst": "q15", "b_emb": True, "optional": True},
]

RANK_KS = [16, 64, 256, "full"]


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
                }
            )
    return rows


def bare_subject_prompt(template: str, subject: str) -> str:
    idx = template.index(subject)
    if idx > 0 and template[idx - 1].isspace():
        return template[idx - 1] + subject
    return subject


def resolve_sink_prefix(tokenizer, sink_prefix: str | None) -> str:
    """Map a sink-prefix name to the string prepended to a bare subject prompt.

    `none` (or None) is the I2/I2b encoding. `nl` is a newline. `eot` is the
    tokenizer's `<|endoftext|>` string (eos, else bos, else the literal).
    """
    if sink_prefix in (None, "", "none"):
        return ""
    if sink_prefix == "nl":
        return "\n"
    if sink_prefix == "eot":
        for candidate in (tokenizer.eos_token, tokenizer.bos_token, "<|endoftext|>"):
            if candidate and "endoftext" in candidate:
                return candidate
        return tokenizer.eos_token or tokenizer.bos_token or "<|endoftext|>"
    raise ValueError(f"unknown sink_prefix {sink_prefix!r}")


def lex_encode(
    tokenizer,
    template: str,
    subject: str,
    sink_prefix: str | None = None,
) -> tuple[list[int], int]:
    prompt = resolve_sink_prefix(tokenizer, sink_prefix) + bare_subject_prompt(template, subject)
    try:
        encoded = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True)
    except Exception:
        ids = list(tokenizer(prompt, add_special_tokens=True).input_ids)
        return ids, len(ids) - 1
    ids = list(encoded["input_ids"])
    start = prompt.index(subject)
    end = start + len(subject)
    positions = []
    mapping = encoded.get("offset_mapping")
    if mapping is None:
        return ids, len(ids) - 1
    for index, (left, right) in enumerate(mapping):
        if left == right:
            continue
        if right <= start or left >= end:
            continue
        positions.append(index)
    if not positions:
        positions = [len(ids) - 1]
    return ids, int(positions[-1])


def _stack_layer(residual: dict, row: int, position: int, n_layers: int) -> np.ndarray:
    rows = []
    for layer in range(n_layers):
        rows.append(residual[layer][row, position].detach().to(dtype=torch.float32, device="cpu").numpy())
    return np.stack(rows, axis=0)


def cache_keys(model, items: list[dict], batch_size: int) -> dict[str, np.ndarray]:
    device = next(model.parameters()).device
    n_layers = model.config.num_hidden_layers
    patcher = ResidualPatcher(model)
    out: dict[str, np.ndarray] = {}
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        ids, mask, _lengths = _collate_ids([item["input_ids"] for item in chunk], device)
        embeds = model.model.embed_tokens(ids)
        _logits, residual = patcher.capture(embeds, mask)
        for row, item in enumerate(chunk):
            position = item["subject_positions"][-1]
            out[item["id"]] = _stack_layer(residual, row, position, n_layers)
    return out


def cache_lex_keys(
    model,
    tokenizer,
    items: list[dict],
    batch_size: int,
    sink_prefix: str | None = None,
) -> dict[str, np.ndarray]:
    device = next(model.parameters()).device
    n_layers = model.config.num_hidden_layers
    patcher = ResidualPatcher(model)
    encoded = []
    for item in items:
        ids, position = lex_encode(tokenizer, item["template"], item["subject"], sink_prefix=sink_prefix)
        encoded.append((item["id"], ids, position))
    out: dict[str, np.ndarray] = {}
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        ids, mask, _lengths = _collate_ids([row[1] for row in chunk], device)
        embeds = model.model.embed_tokens(ids)
        _logits, residual = patcher.capture(embeds, mask)
        for row, (item_id, _ids, position) in enumerate(chunk):
            out[item_id] = _stack_layer(residual, row, position, n_layers)
    return out


def last_subject_embeddings(model, items: list[dict]) -> dict[str, np.ndarray]:
    weight = model.model.embed_tokens.weight.detach().to(dtype=torch.float32, device="cpu")
    out = {}
    for item in items:
        token_id = int(item["input_ids"][item["subject_positions"][-1]])
        out[item["id"]] = weight[token_id].numpy().copy()
    return out


def describe_training(spec: dict, tokenizer, model) -> dict:
    gen = getattr(model, "generation_config", None)
    gen_dict = gen.to_dict() if gen is not None else {}
    chat = bool(getattr(tokenizer, "chat_template", None))
    eos = gen_dict.get("eos_token_id")
    do_sample = gen_dict.get("do_sample")
    temperature = gen_dict.get("temperature")
    name = spec["name"]
    if spec["expected_kind"] == "instruct" or name.endswith("-Instruct"):
        kind = "post-trained/instruct"
        evidence = "model id has Instruct"
    elif spec["short"] == "q3":
        # Qwen3-1.7B (no -Base) ships with instruct-style generation defaults.
        instructish = bool(chat) and (do_sample is True or eos == 151645 or (isinstance(eos, list) and 151645 in eos))
        kind = "post-trained/instruct" if instructish else "base"
        evidence = (
            f"model id {name} (no -Base suffix); chat_template={chat}; "
            f"do_sample={do_sample}; temperature={temperature}; eos_token_id={eos}"
        )
    else:
        kind = "base"
        evidence = f"model id {name}; chat_template={chat}; do_sample={do_sample}; eos_token_id={eos}"
    return {
        "kind": kind,
        "evidence": evidence,
        "chat_template": chat,
        "generation_eos_token_id": eos,
        "generation_do_sample": do_sample,
        "generation_temperature": temperature,
        "hidden_size": int(model.config.hidden_size),
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "vocab_size": int(model.config.vocab_size),
        "model_type": str(model.config.model_type),
        "architectures": list(getattr(model.config, "architectures", []) or []),
    }


def extract_bundle(spec: dict, probes: list[dict], args) -> dict:
    started = time.perf_counter()
    print(f"extract {spec['short']} {spec['name']}", flush=True)
    tokenizer = load_tokenizer(spec)
    kept, dropped = annotate(tokenizer, probes)
    model, dtype, device, hook_metrics, runtime_notes = choose_runtime(spec, tokenizer)
    training = describe_training(spec, tokenizer, model)
    items = prepare_items(tokenizer, kept)
    for item, record in zip(items, kept):
        item["n_subject_tokens"] = int(record["n_subject_tokens"])
        item["template"] = record["template"]
    try:
        correct = filter_correct(model, items, args.batch_size)
        correct_ids = {row["id"] for row in correct}
        print(f"  {spec['short']} correct {len(correct_ids)} / {len(items)} annotated, dropped {len(dropped)}", flush=True)
        keys = cache_keys(model, items, args.batch_size)
        print(f"  {spec['short']} relation keys cached", flush=True)
        lex = cache_lex_keys(model, tokenizer, items, args.batch_size)
        print(f"  {spec['short']} B-lex keys cached", flush=True)
        embeds = last_subject_embeddings(model, items)
    finally:
        _release(model)

    by_id = {}
    for item in items:
        by_id[item["id"]] = {
            "id": item["id"],
            "relation": item["relation"],
            "subject": item["subject"],
            "answer": item["answer"],
            "template": item["template"],
            "input_ids": item["input_ids"],
            "subject_positions": item["subject_positions"],
            "answer_id": int(item["answer_id"]),
            "n_subject_tokens": int(item["n_subject_tokens"]),
            "correct": item["id"] in correct_ids,
            "keys": keys[item["id"]],
            "lex_keys": lex[item["id"]],
            "embed_last": embeds[item["id"]],
        }
    correct_items = [by_id[i] for i in sorted(correct_ids)]
    payload = {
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
        "n_annotated": len(items),
        "n_dropped_tokenization": len(dropped),
        "dropped_tokenization": [
            {"id": row["id"], "reason": row["drop_reason"], "n_subject_tokens": row["n_subject_tokens"]}
            for row in dropped
        ],
        "n_correct": len(correct_ids),
        "correct_ids": sorted(correct_ids),
        "correct_by_relation": dict(sorted(Counter(row["relation"] for row in correct_items).items())),
        "correct_by_subject_token_count": {
            str(k): v for k, v in sorted(Counter(row["n_subject_tokens"] for row in correct_items).items())
        },
        "items": by_id,
        "n_layers": training["num_hidden_layers"],
        "hidden_size": training["hidden_size"],
        "extract_runtime_sec": time.perf_counter() - started,
    }
    return payload


def greedy_with_patch(model, sequences, positions, values, layer: int, batch_size: int) -> list[int]:
    device = next(model.parameters()).device
    patcher = ResidualPatcher(model)
    preds: list[int | None] = [None] * len(sequences)
    for start in range(0, len(sequences), batch_size):
        chunk_seq = sequences[start : start + batch_size]
        chunk_pos = positions[start : start + batch_size]
        chunk_val = values[start : start + batch_size]
        ids, mask, lengths = _collate_ids(chunk_seq, device)
        embeds = model.model.embed_tokens(ids)
        pos = torch.tensor(chunk_pos, dtype=torch.long, device=device)
        vals = torch.stack(
            [torch.as_tensor(np.asarray(v), device=device, dtype=embeds.dtype) for v in chunk_val],
            dim=0,
        )
        valid = torch.ones(len(chunk_seq), dtype=torch.bool, device=device)

        def _patch(index, hidden, layer=layer, pos=pos, vals=vals, valid=valid):
            if index != layer:
                return None
            return overwrite_positions(hidden, pos, vals, valid)

        logits = patcher.logits(embeds, mask, _patch)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite logits during I2 patch")
        last = torch.tensor([n - 1 for n in lengths], device=device)
        pred = logits[torch.arange(len(chunk_seq), device=device), last].argmax(dim=-1).tolist()
        for row, token in enumerate(pred):
            preds[start + row] = int(token)
    if any(p is None for p in preds):
        raise RuntimeError("missing patched prediction")
    return preds  # type: ignore[return-value]


def eval_vectors(model, dst_items: list[dict], vectors: list[np.ndarray], layer: int, batch_size: int) -> list[bool]:
    sequences = [item["input_ids"] for item in dst_items]
    positions = [item["subject_positions"][-1] for item in dst_items]
    targets = [int(item["_target_answer_id"]) for item in dst_items]
    pred = greedy_with_patch(model, sequences, positions, vectors, layer, batch_size)
    return [int(p) == t for p, t in zip(pred, targets)]


def pair_records(src_bundle, dst_bundle, ids: list[str], max_pairs: int, seed: int) -> tuple[list[dict], dict]:
    items = []
    for item_id in ids:
        dst = dst_bundle["items"][item_id]
        src = src_bundle["items"][item_id]
        items.append(
            {
                "id": item_id,
                "relation": dst["relation"],
                "subject": dst["subject"],
                "answer": dst["answer"],
                "answer_id": dst["answer_id"],
                "n_subject_tokens_src": src["n_subject_tokens"],
                "n_subject_tokens_dst": dst["n_subject_tokens"],
            }
        )
    built = build_relation_pairs(items, max_pairs=max_pairs, seed=seed)
    pairs = []
    for pair in built["pairs"]:
        src_item = items[pair["a"]]
        dst_item = items[pair["b"]]
        pairs.append(
            {
                "source_id": src_item["id"],
                "target_id": dst_item["id"],
                "relation": pair["relation"],
                "n_subject_tokens_src": src_item["n_subject_tokens_src"],
                "n_subject_tokens_dst": dst_item["n_subject_tokens_dst"],
            }
        )
    meta = {k: v for k, v in built.items() if k != "pairs"}
    meta["n_pairs"] = len(pairs)
    meta["n_items"] = len(items)
    return pairs, meta


def stack_keys(bundle, ids: list[str], layer: int) -> np.ndarray:
    return np.stack([bundle["items"][i]["keys"][layer] for i in ids], axis=0).astype(np.float64)


def map_payload(fitted: dict) -> dict:
    return {
        "s": fitted["s"],
        "n": fitted["n"],
        "d_A": fitted["d_A"],
        "d_B": fitted["d_B"],
        "orthogonality_error": fitted["orthogonality_error"],
        "norm_A": fitted["norm_A"],
        "norm_B": fitted["norm_B"],
        "k_requested": fitted.get("k_requested"),
        "k_used": fitted.get("k_used"),
        "singular_values_head": [float(x) for x in np.asarray(fitted["singular_values"][:8]).tolist()],
    }


def condition_hits(model, src_bundle, dst_bundle, pairs, vectors, layer, batch_size) -> list[bool]:
    dst_items = []
    for pair, vector in zip(pairs, vectors):
        target = dict(dst_bundle["items"][pair["target_id"]])
        target["_target_answer_id"] = int(dst_bundle["items"][pair["source_id"]]["answer_id"])
        dst_items.append(target)
        if vector.shape[-1] != dst_bundle["hidden_size"]:
            raise ValueError(f"vector dim {vector.shape} != hidden {dst_bundle['hidden_size']}")
    return eval_vectors(model, dst_items, [np.asarray(v, dtype=np.float32) for v in vectors], layer, batch_size)


def stratify(pairs, hits) -> dict:
    by_rel = defaultdict(list)
    by_stratum = defaultdict(list)
    by_src = defaultdict(list)
    by_dst = defaultdict(list)
    for pair, hit in zip(pairs, hits):
        by_rel[pair["relation"]].append(hit)
        by_stratum[stratum_key(pair["n_subject_tokens_src"], pair["n_subject_tokens_dst"])].append(hit)
        src = "single" if pair["n_subject_tokens_src"] == 1 else "multi"
        dst = "single" if pair["n_subject_tokens_dst"] == 1 else "multi"
        by_src[src].append(hit)
        by_dst[dst].append(hit)
        if src == "multi" or dst == "multi":
            by_stratum["either_multi"].append(hit)
        else:
            by_stratum["both_single"].append(hit)
    return {
        "by_relation": {key: rate_ci(val) for key, val in sorted(by_rel.items())},
        "by_A_B_token": {key: rate_ci(val) for key, val in sorted(by_stratum.items())},
        "by_A_token": {key: rate_ci(val) for key, val in sorted(by_src.items())},
        "by_B_token": {key: rate_ci(val) for key, val in sorted(by_dst.items())},
    }


def plot_heatmap(path: Path, grid_a, grid_b, matrix, title: str) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 6.0))
    image = axis.imshow(matrix, origin="lower", vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    axis.set_xticks(range(len(grid_b)))
    axis.set_xticklabels([str(i) for i in grid_b])
    axis.set_yticks(range(len(grid_a)))
    axis.set_yticklabels([str(i) for i in grid_a])
    axis.set_xlabel("l_B (target layer index)")
    axis.set_ylabel("l_A (source layer index)")
    axis.set_title(title)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="val transfer")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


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
    axis.set_ylabel("test transfer")
    axis.set_ylim(-0.02, 1.02)
    axis.legend(loc="best")
    axis.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def both_correct_ids(src, dst) -> list[str]:
    return sorted(set(src["correct_ids"]) & set(dst["correct_ids"]))


def ids_for_subjects(bundle, ids: list[str], subjects: set[str]) -> list[str]:
    return [i for i in ids if bundle["items"][i]["subject"] in subjects]


def retained_tables(src, dst, ids: list[str]) -> dict:
    rows = []
    for item_id in ids:
        rows.append(
            {
                "id": item_id,
                "relation": dst["items"][item_id]["relation"],
                "n_A": src["items"][item_id]["n_subject_tokens"],
                "n_B": dst["items"][item_id]["n_subject_tokens"],
            }
        )
    return {
        "n": len(rows),
        "by_relation": dict(sorted(Counter(r["relation"] for r in rows).items())),
        "by_A_subject_token_count": {str(k): v for k, v in sorted(Counter(r["n_A"] for r in rows).items())},
        "by_B_subject_token_count": {str(k): v for k, v in sorted(Counter(r["n_B"] for r in rows).items())},
    }


def run_direction(direction, src, dst, model, args, split_info, out_dir: Path) -> dict:
    started = time.perf_counter()
    print(f"direction {direction['name']}", flush=True)
    grid_a = layer_grid(src["n_layers"], args.n_grid)
    grid_b = layer_grid(dst["n_layers"], args.n_grid)
    shared = both_correct_ids(src, dst)
    map_ids = ids_for_subjects(src, shared, set(split_info["map_fit_subjects"]))
    val_ids = ids_for_subjects(src, shared, set(split_info["validation_subjects"]))
    test_ids = ids_for_subjects(src, shared, set(split_info["test_subjects"]))
    val_pairs, val_meta = pair_records(src, dst, val_ids, args.max_pairs, args.seed + 10)
    test_pairs, test_meta = pair_records(src, dst, test_ids, args.max_pairs, args.seed + 20)
    payload = {
        "name": direction["name"],
        "group": direction["group"],
        "src": src["short"],
        "dst": dst["short"],
        "b_emb_applicable": bool(direction["b_emb"]),
        "optional": bool(direction["optional"]),
        "grid_A": grid_a,
        "grid_B": grid_b,
        "layer_labels_A": [layer_label(i, src["n_layers"]) for i in grid_a],
        "layer_labels_B": [layer_label(i, dst["n_layers"]) for i in grid_b],
        "n_both_correct": len(shared),
        "both_correct": retained_tables(src, dst, shared),
        "n_map_fit": len(map_ids),
        "n_val_items": len(val_ids),
        "n_test_items": len(test_ids),
        "val_pairs": val_meta,
        "test_pairs": test_meta,
        "map_fit_ids": map_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "val_pair_ids": [[p["source_id"], p["target_id"]] for p in val_pairs],
        "test_pair_ids": [[p["source_id"], p["target_id"]] for p in test_pairs],
    }
    if len(map_ids) < 2 or not val_pairs or not test_pairs:
        payload["status"] = "skipped"
        payload["skip_reason"] = {
            "n_map_fit": len(map_ids),
            "n_val_pairs": len(val_pairs),
            "n_test_pairs": len(test_pairs),
        }
        payload["runtime_sec"] = time.perf_counter() - started
        return payload

    heatmap = np.full((len(grid_a), len(grid_b)), np.nan, dtype=np.float64)
    heatmap_k = np.zeros_like(heatmap, dtype=np.int32)
    maps_meta = {}
    for i, l_a in enumerate(grid_a):
        Z_A = stack_keys(src, map_ids, l_a)
        for j, l_b in enumerate(grid_b):
            Z_B = stack_keys(dst, map_ids, l_b)
            fitted = fit_procrustes(Z_A, Z_B)
            maps_meta[f"{l_a}:{l_b}"] = map_payload(fitted)
            mapped = [
                apply_map(src["items"][pair["source_id"]]["keys"][l_a], fitted) for pair in val_pairs
            ]
            hits = condition_hits(model, src, dst, val_pairs, mapped, l_b, args.batch_size)
            stats = rate_ci(hits)
            heatmap[i, j] = np.nan if stats["rate"] is None else stats["rate"]
            heatmap_k[i, j] = stats["k"]
        print(f"  val heatmap source layer {l_a} ({i + 1}/{len(grid_a)})", flush=True)

    selected = select_layer_cell(heatmap, grid_a, grid_b)
    payload["val_heatmap"] = {
        "rate": heatmap.tolist(),
        "k": heatmap_k.tolist(),
        "n": int(len(val_pairs)),
    }
    payload["selected"] = {
        **selected,
        "l_A_label": None if selected["l_A"] is None else layer_label(selected["l_A"], src["n_layers"]),
        "l_B_label": None if selected["l_B"] is None else layer_label(selected["l_B"], dst["n_layers"]),
        "map": maps_meta.get(f"{selected['l_A']}:{selected['l_B']}"),
    }
    l_a = selected["l_A"]
    l_b = selected["l_B"]
    Z_A = stack_keys(src, map_ids, l_a)
    Z_B = stack_keys(dst, map_ids, l_b)
    fitted = fit_procrustes(Z_A, Z_B)
    mapped_test = [apply_map(src["items"][p["source_id"]]["keys"][l_a], fitted) for p in test_pairs]
    rot_hits = condition_hits(model, src, dst, test_pairs, mapped_test, l_b, args.batch_size)
    self_vecs = [dst["items"][p["source_id"]]["keys"][l_b] for p in test_pairs]
    self_hits = condition_hits(model, src, dst, test_pairs, self_vecs, l_b, args.batch_size)
    lex_vecs = [dst["items"][p["source_id"]]["lex_keys"][l_b] for p in test_pairs]
    lex_hits = condition_hits(model, src, dst, test_pairs, lex_vecs, l_b, args.batch_size)

    rng_c1 = np.random.default_rng(args.seed + 30)
    c1_fit = {
        "R": random_orthogonal(fitted["d_B"], fitted["d_A"], rng_c1),
        "s": fitted["s"],
        "mu_A": fitted["mu_A"],
        "mu_B": fitted["mu_B"],
    }
    c1_vecs = [apply_map(src["items"][p["source_id"]]["keys"][l_a], c1_fit) for p in test_pairs]
    c1_hits = condition_hits(model, src, dst, test_pairs, c1_vecs, l_b, args.batch_size)

    rng_c2 = np.random.default_rng(args.seed + 40)
    perm = rng_c2.permutation(len(map_ids))
    shuffled_B = Z_B[perm]
    c2_fit = fit_procrustes(Z_A, shuffled_B)
    c2_vecs = [apply_map(src["items"][p["source_id"]]["keys"][l_a], c2_fit) for p in test_pairs]
    c2_hits = condition_hits(model, src, dst, test_pairs, c2_vecs, l_b, args.batch_size)

    c3_vecs = [random_same_norm(mapped_test[i], args.seed + 50, i, l_b) for i in range(len(test_pairs))]
    c3_hits = condition_hits(model, src, dst, test_pairs, c3_vecs, l_b, args.batch_size)

    test_block = {
        "rotation": {**rate_ci(rot_hits), "stratified": stratify(test_pairs, rot_hits)},
        "self_swap": {**rate_ci(self_hits), "stratified": stratify(test_pairs, self_hits)},
        "b_lex": {**rate_ci(lex_hits), "stratified": stratify(test_pairs, lex_hits)},
        "C1_random_orthogonal": {**rate_ci(c1_hits), "stratified": stratify(test_pairs, c1_hits)},
        "C2_shuffled_pairs": {
            **rate_ci(c2_hits),
            "stratified": stratify(test_pairs, c2_hits),
            "map": map_payload(c2_fit),
        },
        "C3_random_same_norm": {**rate_ci(c3_hits), "stratified": stratify(test_pairs, c3_hits)},
    }
    rot_rate = test_block["rotation"]["rate"]
    self_rate = test_block["self_swap"]["rate"]
    test_block["rotation_over_self_swap"] = ratio_or_none(rot_rate, self_rate)
    if direction["b_emb"]:
        E_A = np.stack([src["items"][i]["embed_last"] for i in map_ids], axis=0)
        E_B = np.stack([dst["items"][i]["embed_last"] for i in map_ids], axis=0)
        emb_fit = fit_procrustes(E_A, E_B)
        emb_vecs = [apply_map(src["items"][p["source_id"]]["keys"][l_a], emb_fit) for p in test_pairs]
        emb_hits = condition_hits(model, src, dst, test_pairs, emb_vecs, l_b, args.batch_size)
        test_block["b_emb"] = {
            **rate_ci(emb_hits),
            "stratified": stratify(test_pairs, emb_hits),
            "map": map_payload(emb_fit),
        }
    else:
        test_block["b_emb"] = None

    rank_block = {}
    for k in RANK_KS:
        k_arg = None if k == "full" else int(k)
        k_fit = fit_procrustes_rank_k(Z_A, Z_B, k_arg)
        k_vecs = [apply_map(src["items"][p["source_id"]]["keys"][l_a], k_fit) for p in test_pairs]
        k_hits = condition_hits(model, src, dst, test_pairs, k_vecs, l_b, args.batch_size)
        rank_block[str(k)] = {**rate_ci(k_hits), "map": map_payload(k_fit)}
    test_block["rank"] = rank_block
    payload["test_selected"] = test_block

    best_la = {}
    for j, lb in enumerate(grid_b):
        col = heatmap[:, j]
        if not np.isfinite(col).any():
            continue
        best_la[int(lb)] = int(grid_a[int(np.nanargmax(col))])

    depth_rows = []
    for lb in grid_b:
        la_star = best_la[int(lb)]
        if la_star == l_a and lb == l_b:
            rot_stats = test_block["rotation"]
            self_stats = test_block["self_swap"]
            lex_stats = test_block["b_lex"]
        else:
            fit_d = fit_procrustes(stack_keys(src, map_ids, la_star), stack_keys(dst, map_ids, lb))
            rot_vecs = [apply_map(src["items"][p["source_id"]]["keys"][la_star], fit_d) for p in test_pairs]
            rot_d = condition_hits(model, src, dst, test_pairs, rot_vecs, lb, args.batch_size)
            self_d = condition_hits(
                model, src, dst, test_pairs, [dst["items"][p["source_id"]]["keys"][lb] for p in test_pairs], lb, args.batch_size
            )
            lex_d = condition_hits(
                model,
                src,
                dst,
                test_pairs,
                [dst["items"][p["source_id"]]["lex_keys"][lb] for p in test_pairs],
                lb,
                args.batch_size,
            )
            rot_stats = rate_ci(rot_d)
            self_stats = rate_ci(self_d)
            lex_stats = rate_ci(lex_d)
        depth_rows.append(
            {
                "l_B": int(lb),
                "l_B_label": layer_label(lb, dst["n_layers"]),
                "best_l_A_on_val": int(la_star),
                "best_l_A_label": layer_label(la_star, src["n_layers"]),
                "rotation": {k: rot_stats[k] for k in ("n", "k", "rate", "wilson95_low", "wilson95_high")},
                "self_swap": {k: self_stats[k] for k in ("n", "k", "rate", "wilson95_low", "wilson95_high")},
                "b_lex": {k: lex_stats[k] for k in ("n", "k", "rate", "wilson95_low", "wilson95_high")},
            }
        )
        print(f"  test depth l_B={lb}", flush=True)
    payload["test_depth"] = depth_rows

    dark_ids = []
    for item_id, src_item in src["items"].items():
        if src_item["subject"] not in set(split_info["test_subjects"]):
            continue
        if item_id not in dst["items"]:
            continue
        dst_item = dst["items"][item_id]
        if src_item["correct"] and not dst_item["correct"]:
            dark_ids.append(item_id)
    dark_ids.sort()
    dark = {"n_eligible": len(dark_ids), "eligible_ids": dark_ids}
    if dark_ids:
        fake_pairs = [
            {
                "source_id": item_id,
                "target_id": item_id,
                "relation": dst["items"][item_id]["relation"],
                "n_subject_tokens_src": src["items"][item_id]["n_subject_tokens"],
                "n_subject_tokens_dst": dst["items"][item_id]["n_subject_tokens"],
            }
            for item_id in dark_ids
        ]
        dark_mapped = [apply_map(src["items"][i]["keys"][l_a], fitted) for i in dark_ids]
        dark_rot = condition_hits(model, src, dst, fake_pairs, dark_mapped, l_b, args.batch_size)
        dark_lex = condition_hits(
            model, src, dst, fake_pairs, [dst["items"][i]["lex_keys"][l_b] for i in dark_ids], l_b, args.batch_size
        )
        dark_c3 = condition_hits(
            model,
            src,
            dst,
            fake_pairs,
            [random_same_norm(dark_mapped[i], args.seed + 60, i, l_b) for i in range(len(dark_ids))],
            l_b,
            args.batch_size,
        )
        dark["rotation"] = rate_ci(dark_rot)
        dark["b_lex"] = rate_ci(dark_lex)
        dark["C3_random_same_norm"] = rate_ci(dark_c3)
        dark["recovered_ids_rotation"] = [item_id for item_id, hit in zip(dark_ids, dark_rot) if hit]
    payload["dark_memories"] = dark
    payload["status"] = "ok"
    payload["runtime_sec"] = time.perf_counter() - started
    heatmap_path = out_dir / f"heatmap_{direction['name']}.png"
    depth_path = out_dir / f"depth_{direction['name']}.png"
    plot_heatmap(
        heatmap_path,
        grid_a,
        grid_b,
        heatmap,
        f"Val transfer {src['short']} → {dst['short']}",
    )
    plot_depth(depth_path, depth_rows, f"Test depth {src['short']} → {dst['short']}")
    def _rel(path: Path) -> str:
        resolved = path.resolve()
        try:
            return str(resolved.relative_to(ROOT))
        except ValueError:
            return str(resolved)

    payload["plots"] = {"heatmap": _rel(heatmap_path), "depth": _rel(depth_path)}
    print(
        f"  selected {payload['selected']['l_A_label']} → {payload['selected']['l_B_label']} "
        f"val={selected['val_rate']:.4f} test rot={rot_rate} self={self_rate}",
        flush=True,
    )
    return payload


def direction_shared_key(block: dict) -> dict:
    test = block.get("test_selected") or {}
    rot = test.get("rotation") or {}
    self_swap = test.get("self_swap") or {}
    b_lex = test.get("b_lex") or {}
    controls = [
        test.get("C1_random_orthogonal") or {},
        test.get("C2_shuffled_pairs") or {},
        test.get("C3_random_same_norm") or {},
    ]
    rot_r = rot.get("rate")
    self_r = self_swap.get("rate")
    lex_r = b_lex.get("rate")
    control_rates = [c.get("rate") for c in controls]
    ratio = ratio_or_none(rot_r, self_r)
    vs_lex = None if rot_r is None or lex_r is None else rot_r - lex_r
    controls_le_5 = all(r is not None and r <= 0.05 for r in control_rates)
    multi = (rot.get("stratified") or {}).get("by_A_token", {}).get("multi")
    multi_n = None if not multi else multi.get("n")
    multi_ok = None
    multi_notes = None
    if multi_n is not None and multi_n >= 30:
        # Compare multi-token rotation against overall self-swap / B-lex / controls
        # using the multi stratum's own rotation rate, as specified.
        multi_ratio = ratio_or_none(multi.get("rate"), self_r)
        multi_vs_lex = None if multi.get("rate") is None or lex_r is None else multi.get("rate") - lex_r
        multi_ok = (
            multi_ratio is not None
            and multi_ratio >= 0.40
            and multi_vs_lex is not None
            and multi_vs_lex >= 0.10
            and controls_le_5
        )
        multi_notes = {
            "n": multi_n,
            "rotation": multi.get("rate"),
            "rotation_over_self_swap": multi_ratio,
            "rotation_minus_b_lex": multi_vs_lex,
        }
    holds = (
        ratio is not None
        and ratio >= 0.40
        and vs_lex is not None
        and vs_lex >= 0.10
        and controls_le_5
        and (multi_ok is not False)
    )
    return {
        "holds": holds,
        "rotation": rot_r,
        "self_swap": self_r,
        "b_lex": lex_r,
        "rotation_over_self_swap": ratio,
        "rotation_minus_b_lex": vs_lex,
        "controls": {
            "C1": control_rates[0],
            "C2": control_rates[1],
            "C3": control_rates[2],
        },
        "controls_all_le_5pct": controls_le_5,
        "multi_token_A": multi_notes,
        "multi_token_constraint_applies": multi_n is not None and multi_n >= 30,
        "multi_token_holds": multi_ok,
    }


def pre_registered_reading(directions: dict) -> dict:
    p2 = {name: direction_shared_key(block) for name, block in directions.items() if block.get("group") == "P2" and block.get("status") == "ok"}
    p1 = [block for block in directions.values() if block.get("group") in {"P1", "P1b"} and block.get("status") == "ok"]
    shared_any = any(row["holds"] for row in p2.values()) if p2 else False

    def _beats_controls(block, margin=0.10):
        test = block.get("test_selected") or {}
        rot = (test.get("rotation") or {}).get("rate")
        if rot is None:
            return False
        for key in ("C1_random_orthogonal", "C2_shuffled_pairs", "C3_random_same_norm"):
            cr = (test.get(key) or {}).get("rate")
            if cr is None or rot - cr < margin:
                return False
        return True

    p1_pass = bool(p1) and all(_beats_controls(b) for b in p1)

    def _identity_p2(row):
        rot = row["rotation"]
        lex = row["b_lex"]
        controls = [v for v in row["controls"].values() if v is not None]
        if rot is None:
            return False
        best_c = max(controls) if controls else None
        le_2x = best_c is not None and rot <= 2.0 * best_c
        near_lex = lex is not None and abs(rot - lex) <= 0.10
        return bool(le_2x or near_lex)

    identity = p1_pass and bool(p2) and all(_identity_p2(row) for row in p2.values()) and not shared_any

    def _null_block(block):
        test = block.get("test_selected") or {}
        rot = (test.get("rotation") or {}).get("rate")
        if rot is None:
            return True
        for key in ("C1_random_orthogonal", "C2_shuffled_pairs", "C3_random_same_norm", "b_lex"):
            cr = (test.get(key) or {}).get("rate")
            if cr is not None and rot - cr >= 0.10:
                return False
        return True

    ok_blocks = [b for b in directions.values() if b.get("status") == "ok"]
    null = bool(ok_blocks) and all(_null_block(b) for b in ok_blocks)
    if shared_any:
        label = "shared_key"
    elif identity:
        label = "identity_or_vocabulary_only"
    elif null:
        label = "null"
    else:
        label = "mixed"
    return {
        "label": label,
        "thresholds_unmoved": {
            "shared_key_rotation_over_self_swap": 0.40,
            "shared_key_rotation_minus_b_lex": 0.10,
            "shared_key_controls_max": 0.05,
            "multi_token_min_n": 30,
            "identity_p2_max_over_best_control": 2.0,
            "identity_rotation_within_b_lex_pp": 0.10,
            "null_margin_over_controls": 0.10,
        },
        "P2": p2,
        "P1_P1b_beat_controls_by_10pp": p1_pass,
        "notes": (
            "Shared key holds if either P2 direction meets the pre-registered inequalities, "
            "including the A-multi stratum when n>=30. Identity holds if P1 and P1b beat "
            "controls by 10pp and every P2 direction is <=2x its best control or within 10pp of B-lex. "
            "Null holds if no completed direction beats controls or B-lex by 10pp. Otherwise mixed."
        ),
    }


def public_model_block(bundle: dict) -> dict:
    skip = {"items"}
    return {k: v for k, v in bundle.items() if k not in skip}


def render_summary(results: dict) -> str:
    lines = [
        "# I2 Procrustes swap summary",
        "",
        "Numbers in this file are copied from `results.json` by `interp/run_i2.py`.",
        "",
        f"Seed: {results['seed']}. n_grid: {results['n_grid']}. Python {results['python']}.",
        f"Validation carve: seed {results['validation']['seed']}, fraction {results['validation']['fraction']}.",
        f"Pre-registered reading: **{results['reading']['label']}**.",
        "",
    ]
    for short, block in results["models"].items():
        t = block["training"]
        lines.append(f"## Model {short}")
        lines.append("")
        lines.append(
            f"`{block['name']}` @ `{block['revision']}` on {block['device']} {block['dtype']}. "
            f"kind={t['kind']}. layers={t['num_hidden_layers']} hidden={t['hidden_size']}. "
            f"correct {block['n_correct']} / {block['n_annotated']} annotated "
            f"(dropped {block['n_dropped_tokenization']})."
        )
        lines.append("")
        lines.append(f"Evidence: {t['evidence']}")
        lines.append("")
        lines.append("Correct by relation: " + json.dumps(block["correct_by_relation"]))
        lines.append("Correct by subject token count: " + json.dumps(block["correct_by_subject_token_count"]))
        lines.append("")
    for name, block in results["directions"].items():
        lines.append(f"## {name}")
        lines.append("")
        if block.get("status") != "ok":
            lines.append(f"Status {block.get('status')}: {json.dumps(block.get('skip_reason'))}")
            lines.append("")
            continue
        sel = block["selected"]
        test = block["test_selected"]
        lines.append(
            f"Selected {sel['l_A_label']} → {sel['l_B_label']}. Val rate {sel['val_rate']}. "
            f"Both-correct {block['n_both_correct']}; map-fit {block['n_map_fit']}; "
            f"val pairs {block['val_pairs']['n_pairs']}; test pairs {block['test_pairs']['n_pairs']}."
        )
        lines.append("")
        lines.append("| condition | k | n | rate | Wilson 95% |")
        lines.append("| --- | ---: | ---: | ---: | --- |")
        for key, label in (
            ("rotation", "rotation"),
            ("self_swap", "self-swap"),
            ("b_lex", "B-lex"),
            ("b_emb", "B-emb"),
            ("C1_random_orthogonal", "C1 random orthogonal"),
            ("C2_shuffled_pairs", "C2 shuffled pairs"),
            ("C3_random_same_norm", "C3 random same-norm"),
        ):
            row = test.get(key)
            if not row:
                lines.append(f"| {label} | — | — | — | — |")
                continue
            lines.append(
                f"| {label} | {row['k']} | {row['n']} | {row['rate']:.6f} | "
                f"[{row['wilson95_low']:.6f}, {row['wilson95_high']:.6f}] |"
            )
        lines.append("")
        lines.append(f"rotation / self-swap = {test.get('rotation_over_self_swap')}")
        dark = block["dark_memories"]
        if dark["n_eligible"]:
            rot = dark["rotation"]
            lines.append(
                f"Dark memories: recovered {rot['k']} / {rot['n']} by rotation "
                f"(B-lex {dark['b_lex']['k']}/{dark['b_lex']['n']}, "
                f"C3 {dark['C3_random_same_norm']['k']}/{dark['C3_random_same_norm']['n']})."
            )
        else:
            lines.append("Dark memories: 0 eligible.")
        lines.append("")
        lines.append("Rank (test, selected cell): " + json.dumps({k: v["rate"] for k, v in test["rank"].items()}))
        lines.append("")
        token = test["rotation"]["stratified"]["by_A_B_token"]
        lines.append("Rotation by A/B token count: " + json.dumps(token))
        lines.append("")
    lines.append("## Pre-registered reading")
    lines.append("")
    lines.append(json.dumps(results["reading"], indent=2))
    lines.append("")
    return "\n".join(lines) + "\n"


def needed_shorts(include_optional: bool, only: list[str] | None) -> list[str]:
    shorts = []
    for row in DIRECTIONS:
        if row["optional"] and not include_optional:
            continue
        if only and row["name"] not in only:
            continue
        shorts.append(row["src"])
        shorts.append(row["dst"])
    # preserve MODELS order
    order = list(MODELS)
    return [s for s in order if s in set(shorts)]


def time_patch_probe(model, dst_bundle, n: int, batch_size: int) -> float:
    items = [dst_bundle["items"][i] for i in dst_bundle["correct_ids"][:n]]
    if not items:
        return float("nan")
    layer = layer_grid(dst_bundle["n_layers"], 10)[1 if dst_bundle["n_layers"] > 1 else 0]
    sequences = [it["input_ids"] for it in items]
    positions = [it["subject_positions"][-1] for it in items]
    values = [it["keys"][layer] for it in items]
    t0 = time.perf_counter()
    greedy_with_patch(model, sequences, positions, values, layer, batch_size)
    return (time.perf_counter() - t0) / max(len(items), 1)


def estimate_forwards(n_grid_a, n_grid_b, n_val, n_test, n_dark, b_emb: bool) -> int:
    val = n_grid_a * n_grid_b * n_val
    selected = n_test * (6 + (1 if b_emb else 0) + 3)  # rot,self,lex,c1,c2,c3 + optional emb + 3 rank extras
    depth = (n_grid_b - 1) * n_test * 3
    dark = n_dark * 3
    return int(val + selected + depth + dark)


def write_results(path: Path, results: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(results), indent=2) + "\n", encoding="utf-8")
    (path.parent / "summary.md").write_text(render_summary(results), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=100)
    parser.add_argument("--n-grid", type=int, default=10)
    parser.add_argument("--include-instruct", action="store_true")
    parser.add_argument("--only", nargs="*", default=None, help="Optional direction names to run.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "i2")
    args = parser.parse_args()

    set_seed(args.seed)
    probes = load_probes(args.data_dir / "probes.jsonl")
    split = json.loads((args.data_dir / "split.json").read_text(encoding="utf-8"))
    validation = carve_validation(split["fit_subjects"], seed=args.seed + 1, fraction=0.2)
    validation["test_subjects"] = list(split["test_subjects"])
    validation["i1_fit_subjects"] = list(split["fit_subjects"])

    include_optional = bool(args.include_instruct)
    shorts = needed_shorts(include_optional, args.only)
    directions = [
        row
        for row in DIRECTIONS
        if (not row["optional"] or include_optional) and (not args.only or row["name"] in args.only)
    ]

    results = {
        "seed": args.seed,
        "batch_size": args.batch_size,
        "max_pairs_per_relation": args.max_pairs,
        "n_grid": args.n_grid,
        "include_instruct": include_optional,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "prompt_protocol": (
            "Plain completion prompts, no chat template. Success is B's greedy next token "
            "equaling B's first token of source X's answer. Pairs that share that answer token "
            "or the same answer text ignoring case are excluded."
        ),
        "map_definition": (
            "Center fit keys. R = U V^T from the thin SVD of Z_B^T Z_A in float64. "
            "s = ||Z̃_B||_F / ||Z̃_A||_F. mapped = s * R @ (z_A - mu_A) + mu_B."
        ),
        "b_lex_definition": (
            "Bare-subject prompt is the subject string, prefixed by the whitespace character "
            "that immediately precedes it in the relation template when one exists. Residual at "
            "the last subject token of that prompt, no relation context."
        ),
        "validation": validation,
        "n_probes": len(probes),
        "models": {},
        "directions": {},
        "timing": {"run_log_observation": True},
        "runtime_fields_are_run_log_observations": [
            "extract_runtime_sec",
            "runtime_sec",
            "timing",
            "wall_sec",
        ],
        "grid_shrink": None,
    }

    bundles = {}
    for short in shorts:
        bundles[short] = extract_bundle(MODELS[short], probes, args)
        results["models"][short] = public_model_block(bundles[short])
        write_results(args.out_dir / "results.json", {**results, "reading": {"label": "incomplete"}})

    # Time one patched batch on the first destination, then maybe shrink the grid.
    first_dst = directions[0]["dst"] if directions else None
    if first_dst:
        print(f"timing probe on {first_dst}", flush=True)
        spec = MODELS[first_dst]
        tokenizer = load_tokenizer(spec)
        model, dtype, device, hook_metrics, notes = choose_runtime(spec, tokenizer)
        try:
            sec_per = time_patch_probe(model, bundles[first_dst], n=min(16, args.batch_size * 2), batch_size=args.batch_size)
        finally:
            _release(model)
        results["timing"]["sec_per_patched_item"] = sec_per
        results["timing"]["timed_model"] = first_dst
        results["timing"]["timed_device"] = device
        results["timing"]["timed_dtype"] = str(dtype).replace("torch.", "")
        # Estimate using P1-sized pair counts as a stand-in; actual n is known after pair build.
        # Use 120 val pairs and 500 test pairs as a conservative stand-in if needed.
        n_val_est = 120
        n_test_est = 500
        n_dir = len(directions)
        n_fwd = n_dir * estimate_forwards(args.n_grid, args.n_grid, n_val_est, n_test_est, 20, True)
        est_sec = n_fwd * sec_per
        results["timing"]["estimated_patched_forwards"] = n_fwd
        results["timing"]["estimated_patch_sec"] = est_sec
        results["timing"]["estimate_rule"] = (
            f"{n_dir} directions * forwards(n_grid={args.n_grid}, n_val={n_val_est}, "
            f"n_test={n_test_est}) * {sec_per:.6f} s/item on {first_dst}"
        )
        print(results["timing"]["estimate_rule"], f"≈ {est_sec / 3600:.2f} h patch time", flush=True)
        if est_sec > 2.7 * 3600 and args.n_grid > 6:
            new_grid = 6
            results["grid_shrink"] = {
                "from": args.n_grid,
                "to": new_grid,
                "reason": "estimated patch time would exceed ~3h; shrunk the layer grid, not the test set",
                "estimated_patch_sec_before": est_sec,
            }
            args.n_grid = new_grid
            results["n_grid"] = new_grid
            print(f"shrinking n_grid to {new_grid}", flush=True)

    by_dst: dict[str, list[dict]] = defaultdict(list)
    for row in directions:
        by_dst[row["dst"]].append(row)

    wall0 = time.perf_counter()
    for dst_short, rows in by_dst.items():
        spec = MODELS[dst_short]
        print(f"load destination {dst_short} for patching", flush=True)
        tokenizer = load_tokenizer(spec)
        model, dtype, device, hook_metrics, notes = choose_runtime(spec, tokenizer)
        results["models"][dst_short]["patch_device"] = device
        results["models"][dst_short]["patch_dtype"] = str(dtype).replace("torch.", "")
        results["models"][dst_short]["patch_hook_roundtrip"] = hook_metrics
        try:
            for row in rows:
                block = run_direction(row, bundles[row["src"]], bundles[dst_short], model, args, validation, args.out_dir)
                results["directions"][row["name"]] = block
                results["reading"] = pre_registered_reading(results["directions"])
                write_results(args.out_dir / "results.json", results)
        finally:
            _release(model)

    results["timing"]["wall_sec"] = time.perf_counter() - wall0
    results["reading"] = pre_registered_reading(results["directions"])
    write_results(args.out_dir / "results.json", results)
    print(f"wrote {args.out_dir / 'results.json'}", flush=True)
    print(f"reading {results['reading']['label']}", flush=True)


if __name__ == "__main__":
    main()
