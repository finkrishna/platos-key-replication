"""I6: relation-swap test. Identity should not be enough if the key carries relation.

    .venv-interp/bin/python interp/run_i6.py --self-test
    .venv-interp/bin/python interp/run_i6.py --phase extract --model q15
    .venv-interp/bin/python interp/run_i6.py --phase pairs
    .venv-interp/bin/python interp/run_i6.py --phase eval --direction within_q15
    .venv-interp/bin/python interp/run_i6.py --phase part-b
    .venv-interp/bin/python interp/run_i6.py --phase report

One model on the GPU at a time. MPS memory is capped at 8 GiB. VAL chooses the
layer; TEST is scored once, at the I2b cell and at the VAL argmax.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from hooks import ResidualPatcher, overwrite_positions
from procrustes import apply_map, fit_procrustes, layer_grid, random_same_norm
from probes import _answer_token, _subject_tokens
from run_all import ROOT, _release, choose_runtime, json_safe, load_tokenizer, package_versions
from run_i2 import MODELS, lex_encode
from run_i2b import _fill_residual
from subject_swap import _collate_ids

RELATIONS = (
    "country_capital",
    "country_currency",
    "country_central_bank",
    "country_exchange_city",
    "company_hq_country",
    "company_sector",
)
MAX_TARGETS = 40
SEED_VAL = 0
SEED_TEST = 1
N_GRID = 8
BOOT_N = 1000
BOOT_SEED = 70
# I2b selected cells (results/i2b/results.json). Within-model uses the P2
# recipient layer: q15 is l_B of smol→q15, smol is l_B of q15→smol.
I2B_CROSS = {
    "q15_to_smol": {"l_A": 23, "l_B": 10},
    "smol_to_q15": {"l_A": 13, "l_B": 12},
}
I2B_WITHIN = {"q15": 12, "smol": 10}
DIRECTIONS = (
    {"name": "within_q15", "kind": "within", "src": "q15", "dst": "q15"},
    {"name": "within_smol", "kind": "within", "src": "smol", "dst": "smol"},
    {"name": "q15_to_smol", "kind": "cross", "src": "q15", "dst": "smol"},
    {"name": "smol_to_q15", "kind": "cross", "src": "smol", "dst": "q15"},
)


def cache_dir() -> Path:
    path = ROOT / "results" / "i6" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_path() -> Path:
    path = ROOT / "results" / "i6"
    path.mkdir(parents=True, exist_ok=True)
    return path / "results.json"


def cap_memory() -> None:
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(0.5)


def load_primary(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row["template_index"]) != 1:
                continue
            if row["relation"] not in RELATIONS:
                continue
            rows.append(row)
    return rows


def load_split() -> dict:
    return json.loads((ROOT / "interp" / "data" / "split_v2.json").read_text(encoding="utf-8"))


def spec_for(short: str) -> dict:
    return MODELS[short]


def encode_row(tokenizer, row: dict) -> dict | None:
    from run_i2 import resolve_sink_prefix

    prompt = resolve_sink_prefix(tokenizer, "nl") + row["template"]
    positions, _tokens = _subject_tokens(tokenizer, prompt, row["subject"])
    if not positions:
        return None
    last = int(positions[-1])
    if last < 1:
        return None
    answer_id, _token, aligned = _answer_token(tokenizer, prompt, row["answer"])
    if not aligned or answer_id is None:
        return None
    ids = list(tokenizer(prompt, add_special_tokens=True).input_ids)
    return {
        "id": row["id"],
        "relation": row["relation"],
        "subject": row["subject"],
        "answer": row["answer"],
        "input_ids": ids,
        "last_pos": last,
        "answer_id": int(answer_id),
    }


def meta_path(short: str) -> Path:
    return cache_dir() / f"{short}_meta.json"


def keys_path(short: str) -> Path:
    return cache_dir() / f"{short}_keys.npz"


def load_meta(short: str) -> dict:
    return json.loads(meta_path(short).read_text(encoding="utf-8"))


def load_keys(short: str) -> np.ndarray:
    return np.load(keys_path(short))["keys"]


def predict_tokens(model, sequences, positions, vectors, layer: int, batch_size: int) -> list[int]:
    device = next(model.parameters()).device
    patcher = ResidualPatcher(model)
    preds: list[int] = []
    for start in range(0, len(sequences), batch_size):
        chunk_seq = sequences[start : start + batch_size]
        chunk_pos = positions[start : start + batch_size]
        chunk_val = vectors[start : start + batch_size]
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
            raise FloatingPointError("nonfinite logits during I6 patch")
        last = torch.tensor([n - 1 for n in lengths], device=device)
        pred = logits[torch.arange(len(chunk_seq), device=device), last].argmax(dim=-1).tolist()
        preds.extend(int(token) for token in pred)
        del logits, embeds, ids, mask
    return preds


def greedy_correct(model, items: list[dict], batch_size: int) -> list[bool]:
    device = next(model.parameters()).device
    flags = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        ids, mask, lengths = _collate_ids([item["input_ids"] for item in chunk], device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite logits during I6 recall")
        last = torch.tensor([n - 1 for n in lengths], device=device)
        pred = logits[torch.arange(len(chunk), device=device), last].argmax(dim=-1).tolist()
        for row, item in enumerate(chunk):
            flags.append(int(pred[row]) == int(item["answer_id"]))
        del logits
    return flags


def phase_extract_fixed(short: str, batch_size: int) -> None:
    if meta_path(short).exists() and keys_path(short).exists():
        meta = load_meta(short)
        print(f"extract {short} cached n={len(meta['items'])} correct={sum(i['correct'] for i in meta['items'])}", flush=True)
        return
    cap_memory()
    probes = load_primary(ROOT / "interp" / "data" / "probes_v2.jsonl")
    spec = spec_for(short)
    tokenizer = load_tokenizer(spec)
    items = []
    dropped = 0
    for row in probes:
        encoded = encode_row(tokenizer, row)
        if encoded is None:
            dropped += 1
            continue
        items.append(encoded)
    print(f"extract {short} items={len(items)} dropped={dropped}", flush=True)
    model, dtype, device, metrics, notes = choose_runtime(spec, tokenizer)
    print(f"extract {short} device={device} dtype={dtype}", flush=True)
    try:
        correct = greedy_correct(model, items, batch_size)
        n_layers = int(model.config.num_hidden_layers)
        hidden = int(model.config.hidden_size)
        keys = np.empty((len(items), n_layers, hidden), dtype=np.float16)
        _fill_residual(
            model,
            [item["input_ids"] for item in items],
            [item["last_pos"] for item in items],
            batch_size,
            keys,
            0,
        )
        # One nl bare-subject key per subject. The template only has to contain
        # the subject; lex_encode strips it to the sink-safe bare prompt.
        subjects = sorted({item["subject"] for item in items})
        bare_seq, bare_pos = [], []
        for subject in subjects:
            ids, pos = lex_encode(tokenizer, f"X {subject} X", subject, sink_prefix="nl")
            if pos < 1:
                raise AssertionError(f"{short} bare {subject!r} position {pos}")
            bare_seq.append(ids)
            bare_pos.append(int(pos))
        bare = np.empty((len(subjects), n_layers, hidden), dtype=np.float16)
        _fill_residual(model, bare_seq, bare_pos, batch_size, bare, 0)
    finally:
        _release(model)
    stored = []
    for item, flag in zip(items, correct):
        stored.append(
            {
                "id": item["id"],
                "relation": item["relation"],
                "subject": item["subject"],
                "answer_id": int(item["answer_id"]),
                "correct": bool(flag),
                "input_ids": item["input_ids"],
                "last_pos": int(item["last_pos"]),
            }
        )
    payload = {
        "short": short,
        "revision": spec["revision"],
        "n_layers": n_layers,
        "hidden": hidden,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "hook_roundtrip": metrics,
        "runtime_attempts": notes,
        "n_dropped": dropped,
        "grid": layer_grid(n_layers, N_GRID),
        "subjects_bare": subjects,
        "items": stored,
    }
    meta_path(short).write_text(json.dumps(json_safe(payload)), encoding="utf-8")
    np.savez_compressed(keys_path(short), keys=keys, bare=bare)
    print(f"extract {short} correct={sum(correct)}/{len(correct)}", flush=True)


def index_items(meta: dict) -> dict:
    by_subject: dict[str, dict[str, dict]] = {}
    index = {}
    for row_i, item in enumerate(meta["items"]):
        by_subject.setdefault(item["subject"], {})[item["relation"]] = item
        index[item["id"]] = row_i
    return {"by_subject": by_subject, "index": index, "bare_index": {s: i for i, s in enumerate(meta["subjects_bare"])}}


def known_relations(table: dict, subject: str, require_both: list[dict] | None = None) -> dict[str, dict]:
    rows = table["by_subject"].get(subject, {})
    if require_both is None:
        return {rel: row for rel, row in rows.items() if row["correct"]}
    out = {}
    for rel, row in rows.items():
        if not row["correct"]:
            continue
        ok = True
        for other in require_both:
            other_row = other["by_subject"].get(subject, {}).get(rel)
            if other_row is None or not other_row["correct"]:
                ok = False
                break
        if ok:
            out[rel] = row
    return out


def build_trials(table: dict, other_tables: list[dict], split_subjects: list[str], max_targets: int, seed: int) -> list[dict]:
    """One X per (Y, r_s). Token collisions that would mix HIT, LEAK and STAY are dropped.

    `table` is the recipient. `other_tables` are extra models that must also be
    correct on the relations the trial uses (both models, for a cross pair).
    """
    rng = np.random.default_rng(seed)
    eligible = []
    for subject in sorted(split_subjects):
        known = known_relations(table, subject, other_tables or None)
        if len(known) >= 2:
            eligible.append(subject)
    eligible_set = set(eligible)
    trials = []
    for relation_t in RELATIONS:
        targets = []
        for subject in eligible:
            row = known_relations(table, subject, other_tables or None).get(relation_t)
            if row is not None:
                targets.append(subject)
        if not targets:
            continue
        order = rng.permutation(len(targets))
        targets = [targets[int(i)] for i in order[:max_targets]]
        for target in targets:
            stay = table["by_subject"][target][relation_t]
            for relation_s in RELATIONS:
                if relation_s == relation_t:
                    continue
                sources = []
                for source in eligible:
                    if source == target:
                        continue
                    src_known = known_relations(table, source, other_tables or None)
                    row_s = src_known.get(relation_s)
                    row_t = src_known.get(relation_t)
                    if row_s is None or row_t is None:
                        continue
                    hit = int(row_t["answer_id"])
                    leak = int(row_s["answer_id"])
                    stay_id = int(stay["answer_id"])
                    if len({hit, leak, stay_id}) < 3:
                        continue
                    sources.append(source)
                if not sources:
                    continue
                source = sources[int(rng.permutation(len(sources))[0])]
                leak = int(table["by_subject"][source][relation_s]["answer_id"])
                donors = []
                for donor in eligible:
                    if donor in (source, target):
                        continue
                    donor_row = known_relations(table, donor, other_tables or None).get(relation_s)
                    if donor_row is None:
                        continue
                    if int(donor_row["answer_id"]) == leak:
                        continue
                    donors.append(donor)
                if not donors:
                    continue
                donor = donors[int(rng.permutation(len(donors))[0])]
                src_t = table["by_subject"][source][relation_t]
                src_s = table["by_subject"][source][relation_s]
                don_s = table["by_subject"][donor][relation_s]
                trials.append(
                    {
                        "source": source,
                        "target": target,
                        "donor": donor,
                        "relation_s": relation_s,
                        "relation_t": relation_t,
                        "hit_id": int(src_t["answer_id"]),
                        "leak_id": int(src_s["answer_id"]),
                        "stay_id": int(stay["answer_id"]),
                        "matched_row": table["index"][src_t["id"]],
                        "mismatched_row": table["index"][src_s["id"]],
                        "bare_row": table["bare_index"][source],
                        "other_row": table["index"][don_s["id"]],
                        "target_input_ids": stay["input_ids"],
                        "target_pos": int(stay["last_pos"]),
                        "in_split": True,
                        "source_in_eligible": source in eligible_set,
                    }
                )
    return trials


def outcome_counts(preds: list[int], trials: list[dict]) -> dict:
    hit, leak, stay = [], [], []
    for pred, trial in zip(preds, trials):
        hit.append(int(pred) == trial["hit_id"])
        leak.append(int(pred) == trial["leak_id"])
        stay.append(int(pred) == trial["stay_id"])
    def pack(flags):
        k = int(sum(flags))
        n = len(flags)
        return {"k": k, "n": n, "rate": (k / n) if n else None, "hits": [int(x) for x in flags]}
    return {"HIT": pack(hit), "LEAK": pack(leak), "STAY": pack(stay)}


def _cluster_means(subjects: list[str], flags: dict[str, list[bool]], n_resamples: int, seed: int) -> dict:
    clusters: dict[str, list[int]] = {}
    for index, subject in enumerate(subjects):
        clusters.setdefault(subject, []).append(index)
    names = sorted(clusters)
    rng = np.random.default_rng(seed)
    stored = {key: [] for key in flags}
    ratios = []
    for _ in range(n_resamples):
        draw = rng.choice(len(names), size=len(names), replace=True)
        indexes: list[int] = []
        for slot in draw:
            indexes.extend(clusters[names[int(slot)]])
        if not indexes:
            continue
        means = {}
        for key, vals in flags.items():
            means[key] = float(sum(vals[i] for i in indexes)) / float(len(indexes))
            stored[key].append(means[key])
        if means["matched"] > 0:
            ratios.append(means["mismatched"] / means["matched"])
    def pct(values):
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            return {"n": 0, "low": None, "high": None, "mean": None}
        return {"n": int(arr.size), "low": float(np.percentile(arr, 2.5)), "high": float(np.percentile(arr, 97.5)), "mean": float(arr.mean())}
    return {"rates": {key: pct(vals) for key, vals in stored.items()}, "ratio_mismatched_over_matched": pct(ratios)}


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    import math

    if k <= 0:
        return 1.0
    if k > n or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    logs = []
    for i in range(k, n + 1):
        logs.append(
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log(1.0 - p)
        )
    peak = max(logs)
    total = math.exp(peak) * sum(math.exp(item - peak) for item in logs)
    return float(min(1.0, total))


def clopper_pearson_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided 95% Clopper-Pearson lower bound. Zero when k is 0."""
    if n <= 0 or k <= 0:
        return 0.0
    if k > n:
        raise ValueError("k > n")
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if binom_sf(k, n, mid) > alpha:
            hi = mid
        else:
            lo = mid
    return float(lo)


def reading_for(matched: list[bool], mismatched: list[bool], leak: list[bool], control_leak: list[bool], subjects: list[str]) -> dict:
    n = len(matched)
    if n == 0 or n != len(mismatched):
        return {"label": "inconclusive", "reason": "empty", "n": n}
    k_m = int(sum(matched))
    k_u = int(sum(mismatched))
    k_leak = int(sum(leak))
    k_ctrl = int(sum(control_leak))
    ratio = None if k_m == 0 else k_u / k_m
    boot = _cluster_means(
        subjects,
        {"matched": matched, "mismatched": mismatched},
        BOOT_N,
        BOOT_SEED,
    )
    ratio_ci = boot["ratio_mismatched_over_matched"]
    leak_rate = k_leak / n
    ctrl_rate = k_ctrl / n
    lower = clopper_pearson_lower(k_leak, n)
    identity = (
        ratio is not None
        and ratio >= 0.9
        and ratio_ci["low"] is not None
        and ratio_ci["low"] >= 0.8
        and leak_rate <= 0.05
    )
    relation_ratio = (
        ratio is not None
        and ratio <= 0.8
        and ratio_ci["high"] is not None
        and ratio_ci["high"] < 0.9
    )
    relation_leak = leak_rate >= 0.10 and lower > ctrl_rate
    if identity:
        label = "identity_sufficient"
    elif relation_ratio or relation_leak:
        label = "relation_carried"
    else:
        label = "inconclusive"
    return {
        "label": label,
        "n": n,
        "matched_k": k_m,
        "mismatched_k": k_u,
        "ratio": ratio,
        "ratio_bootstrap": ratio_ci,
        "leak_k": k_leak,
        "leak_rate": leak_rate,
        "leak_cp_lower": lower,
        "control_leak_k": k_ctrl,
        "control_leak_rate": ctrl_rate,
        "identity_clause": bool(identity),
        "relation_ratio_clause": bool(relation_ratio),
        "relation_leak_clause": bool(relation_leak),
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_n": BOOT_N,
        "cluster": "source_subject",
        "cp": "one-sided 95% Clopper-Pearson",
    }


def vectors_for(arm: str, trials: list[dict], src_keys: np.ndarray, src_bare: np.ndarray, dst_keys: np.ndarray, layer_a: int, layer_b: int, fitted: dict | None, direction: str) -> list[np.ndarray]:
    if arm == "RAND":
        matched = vectors_for("MATCHED", trials, src_keys, src_bare, dst_keys, layer_a, layer_b, fitted, direction)
        return [random_same_norm(vec, 20261130, i, layer_b) for i, vec in enumerate(matched)]
    out = []
    for trial in trials:
        if arm == "MATCHED":
            raw = src_keys[trial["matched_row"], layer_a]
        elif arm == "MISMATCHED":
            raw = src_keys[trial["mismatched_row"], layer_a]
        elif arm == "BARE":
            raw = src_bare[trial["bare_row"], layer_a]
        elif arm == "OTHER":
            raw = src_keys[trial["other_row"], layer_a]
        else:
            raise KeyError(arm)
        if fitted is None:
            vec = np.asarray(raw, dtype=np.float64)
        else:
            vec = apply_map(np.asarray(raw, dtype=np.float64), fitted)
        out.append(vec)
    return out


def score_arm(model, arm, trials, src_keys, src_bare, dst_keys, layer_a, layer_b, fitted, batch_size, direction) -> dict:
    if arm == "RAND":
        vecs = vectors_for("RAND", trials, src_keys, src_bare, dst_keys, layer_a, layer_b, fitted, direction)
    else:
        vecs = vectors_for(arm, trials, src_keys, src_bare, dst_keys, layer_a, layer_b, fitted, direction)
    preds = predict_tokens(
        model,
        [trial["target_input_ids"] for trial in trials],
        [trial["target_pos"] for trial in trials],
        vecs,
        layer_b,
        batch_size,
    )
    packed = outcome_counts(preds, trials)
    packed["preds"] = preds
    return packed


def grid_for(direction: dict, src_layers: int, dst_layers: int) -> list[dict]:
    src_grid = layer_grid(src_layers, N_GRID)
    dst_grid = layer_grid(dst_layers, N_GRID)
    cells = []
    if direction["kind"] == "within":
        layer = I2B_WITHIN[direction["dst"]]
        for index in dst_grid:
            cells.append({"l_A": index, "l_B": index, "on_grid": True, "i2b": index == layer})
        if layer not in dst_grid:
            cells.append({"l_A": layer, "l_B": layer, "on_grid": False, "i2b": True})
    else:
        pinned = I2B_CROSS[direction["name"]]
        for la in src_grid:
            for lb in dst_grid:
                cells.append({"l_A": la, "l_B": lb, "on_grid": True, "i2b": la == pinned["l_A"] and lb == pinned["l_B"]})
        if not any(cell["i2b"] for cell in cells):
            cells.append({"l_A": pinned["l_A"], "l_B": pinned["l_B"], "on_grid": False, "i2b": True})
    return cells


def fit_cell(src_keys, dst_keys, fit_rows_src, fit_rows_dst, layer_a, layer_b):
    return fit_procrustes(src_keys[fit_rows_src, layer_a].astype(np.float64), dst_keys[fit_rows_dst, layer_b].astype(np.float64))


def argmax_cell(val_cells: list[dict]) -> dict:
    """Largest MATCHED − MISMATCHED on the grid. Ties break to smaller l_B, then l_A."""
    ranked = []
    for cell in val_cells:
        if not cell.get("on_grid"):
            continue
        matched = cell["arms"]["MATCHED"]["HIT"]["rate"]
        mismatched = cell["arms"]["MISMATCHED"]["HIT"]["rate"]
        if matched is None or mismatched is None:
            continue
        ranked.append((matched - mismatched, -cell["l_B"], -cell["l_A"], cell))
    if not ranked:
        raise RuntimeError("no grid cell to select")
    ranked.sort(reverse=True)
    best = ranked[0][3]
    return {"l_A": best["l_A"], "l_B": best["l_B"], "gap": ranked[0][0]}


def trials_path(direction: str, split: str) -> Path:
    return cache_dir() / f"trials_{direction}_{split}.json"


def phase_pairs() -> None:
    split = load_split()
    q15 = index_items(load_meta("q15"))
    smol = index_items(load_meta("smol"))
    tables = {"q15": q15, "smol": smol}
    for direction in DIRECTIONS:
        recipient = tables[direction["dst"]]
        others = [] if direction["kind"] == "within" else [tables[direction["src"]]]
        for split_name, subjects, seed in (
            ("val", split["validation_subjects"], SEED_VAL),
            ("test", split["test_subjects"], SEED_TEST),
        ):
            trials = build_trials(recipient, others, subjects, MAX_TARGETS, seed)
            path = trials_path(direction["name"], split_name)
            path.write_text(json.dumps({"direction": direction["name"], "split": split_name, "seed": seed, "n": len(trials), "trials": trials}))
            print(f"pairs {direction['name']} {split_name} n={len(trials)}", flush=True)


def slim_arm(packed: dict) -> dict:
    return {key: {k: v for k, v in block.items() if k != "hits"} | {"hits": block["hits"]} for key, block in packed.items() if key != "preds"}


def phase_eval(direction_name: str, batch_size: int) -> None:
    direction = next(row for row in DIRECTIONS if row["name"] == direction_name)
    out_path = cache_dir() / f"eval_{direction_name}.json"
    if out_path.exists():
        print(f"eval {direction_name} cached", flush=True)
        return
    cap_memory()
    src_meta = load_meta(direction["src"])
    dst_meta = load_meta(direction["dst"])
    src_npz = np.load(keys_path(direction["src"]))
    dst_npz = np.load(keys_path(direction["dst"]))
    src_keys = src_npz["keys"]
    src_bare = src_npz["bare"]
    dst_keys = dst_npz["keys"]
    val_trials = json.loads(trials_path(direction_name, "val").read_text())["trials"]
    test_trials = json.loads(trials_path(direction_name, "test").read_text())["trials"]
    if direction["kind"] == "cross":
        src_index = {item["id"]: i for i, item in enumerate(src_meta["items"])}
        dst_index = {item["id"]: i for i, item in enumerate(dst_meta["items"])}
        split = load_split()
        fit_ids = [
            item["id"]
            for item in dst_meta["items"]
            if item["subject"] in set(split["fit_subjects"]) and item["id"] in src_index
        ]
        fit_rows_src = np.array([src_index[item_id] for item_id in fit_ids], dtype=np.int64)
        fit_rows_dst = np.array([dst_index[item_id] for item_id in fit_ids], dtype=np.int64)
        print(f"eval {direction_name} map fit n={len(fit_ids)}", flush=True)
    else:
        fit_rows_src = fit_rows_dst = None
    cells = grid_for(direction, src_meta["n_layers"], dst_meta["n_layers"])
    spec = spec_for(direction["dst"])
    tokenizer = load_tokenizer(spec)
    model, dtype, device, metrics, notes = choose_runtime(spec, tokenizer)
    print(f"eval {direction_name} on {device} cells={len(cells)} val={len(val_trials)} test={len(test_trials)}", flush=True)
    val_scored = []
    try:
        for n_cell, cell in enumerate(cells):
            fitted = None
            if direction["kind"] == "cross":
                fitted = fit_cell(src_keys, dst_keys, fit_rows_src, fit_rows_dst, cell["l_A"], cell["l_B"])
            arms = {}
            for arm in ("MATCHED", "MISMATCHED", "BARE"):
                arms[arm] = score_arm(
                    model, arm, val_trials, src_keys, src_bare, dst_keys, cell["l_A"], cell["l_B"], fitted, batch_size, direction_name
                )
                arms[arm].pop("preds", None)
            val_scored.append({**cell, "arms": arms, "map_n": None if fitted is None else fitted["n"]})
            gap = arms["MATCHED"]["HIT"]["rate"] - arms["MISMATCHED"]["HIT"]["rate"]
            print(
                f"  val {n_cell + 1}/{len(cells)} L{cell['l_A']}→{cell['l_B']} "
                f"M={arms['MATCHED']['HIT']['k']}/{arms['MATCHED']['HIT']['n']} "
                f"U={arms['MISMATCHED']['HIT']['k']} gap={gap:.3f}",
                flush=True,
            )
        chosen = argmax_cell(val_scored)
        i2b = next(cell for cell in cells if cell["i2b"])
        test_cells = []
        seen = set()
        for label, spec_cell in (
            ("i2b", {"l_A": i2b["l_A"], "l_B": i2b["l_B"]}),
            ("val_argmax", {"l_A": chosen["l_A"], "l_B": chosen["l_B"]}),
        ):
            key = (spec_cell["l_A"], spec_cell["l_B"])
            if key in seen:
                test_cells.append({"label": label, "same_as": "i2b", "l_A": key[0], "l_B": key[1]})
                continue
            seen.add(key)
            fitted = None
            if direction["kind"] == "cross":
                fitted = fit_cell(src_keys, dst_keys, fit_rows_src, fit_rows_dst, key[0], key[1])
            arms = {}
            for arm in ("MATCHED", "MISMATCHED", "BARE", "OTHER", "RAND"):
                print(f"  test {label} {arm} L{key[0]}→{key[1]}", flush=True)
                arms[arm] = score_arm(
                    model, arm, test_trials, src_keys, src_bare, dst_keys, key[0], key[1], fitted, batch_size, direction_name
                )
            test_cells.append({"label": label, "l_A": key[0], "l_B": key[1], "arms": arms})
    finally:
        _release(model)
    # Readings use TEST cross-model only, but within-model numbers are stored the same way.
    readings = []
    for cell in test_cells:
        if "arms" not in cell:
            continue
        subjects = [trial["source"] for trial in test_trials]
        readings.append(
            {
                "label_cell": cell["label"],
                "l_A": cell["l_A"],
                "l_B": cell["l_B"],
                **reading_for(
                    cell["arms"]["MATCHED"]["HIT"]["hits"],
                    cell["arms"]["MISMATCHED"]["HIT"]["hits"],
                    cell["arms"]["MISMATCHED"]["LEAK"]["hits"],
                    cell["arms"]["OTHER"]["LEAK"]["hits"],
                    subjects,
                ),
            }
        )
    payload = {
        "direction": direction_name,
        "kind": direction["kind"],
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "hook_roundtrip": metrics,
        "runtime_attempts": notes,
        "n_val": len(val_trials),
        "n_test": len(test_trials),
        "val_cells": [
            {
                "l_A": cell["l_A"],
                "l_B": cell["l_B"],
                "on_grid": cell["on_grid"],
                "i2b": cell["i2b"],
                "arms": {
                    arm: {name: {k: v for k, v in block.items() if k != "hits"} for name, block in packed.items() if name != "preds"}
                    for arm, packed in cell["arms"].items()
                },
            }
            for cell in val_scored
        ],
        "val_argmax": chosen,
        "i2b_cell": {"l_A": i2b["l_A"], "l_B": i2b["l_B"]},
        "test_cells": test_cells,
        "readings": readings,
        "pre_registered_reading_applies": direction["kind"] == "cross",
    }
    out_path.write_text(json.dumps(json_safe(payload)), encoding="utf-8")
    print(f"eval {direction_name} wrote {out_path}", flush=True)


def self_test() -> None:
    # Clopper-Pearson: 30/100 one-sided lower is well above 0.2 and below 0.3.
    lower = clopper_pearson_lower(30, 100)
    if not (0.20 < lower < 0.30):
        raise AssertionError(f"cp lower {lower}")
    if clopper_pearson_lower(0, 50) != 0.0:
        raise AssertionError("zero successes")
    # Synthetic recipient table. Two relations, four subjects, distinct tokens.
    def item(subject, relation, answer, correct=True):
        return {
            "id": f"{relation}:{subject}",
            "subject": subject,
            "relation": relation,
            "answer_id": answer,
            "correct": correct,
            "input_ids": [1, 2, 3],
            "last_pos": 2,
        }
    items = []
    subjects = ["A", "B", "C", "D"]
    for index, subject in enumerate(subjects):
        items.append(item(subject, "country_capital", 100 + index))
        items.append(item(subject, "country_currency", 200 + index))
    meta = {"items": items, "subjects_bare": subjects}
    table = index_items(meta)
    trials = build_trials(table, [], subjects, max_targets=4, seed=0)
    if not trials:
        raise AssertionError("expected synthetic trials")
    for trial in trials:
        if len({trial["hit_id"], trial["leak_id"], trial["stay_id"]}) < 3:
            raise AssertionError("collapsed outcomes")
        if trial["source"] == trial["target"] or trial["donor"] in (trial["source"], trial["target"]):
            raise AssertionError("subject collision")
    # Identity reading on a hand-made array.
    matched = [True] * 20
    mismatched = [True] * 19 + [False]
    leak = [False] * 20
    control = [False] * 20
    got = reading_for(matched, mismatched, leak, control, ["s"] * 20)
    if got["label"] != "identity_sufficient":
        raise AssertionError(got)
    matched = [True] * 20
    mismatched = [False] * 20
    leak = [True] * 6 + [False] * 14
    control = [False] * 20
    got = reading_for(matched, mismatched, leak, control, [f"s{i}" for i in range(20)])
    if got["label"] != "relation_carried":
        raise AssertionError(got)
    grids = layer_grid(28, 8), layer_grid(24, 8)
    if grids != ([0, 4, 8, 12, 15, 19, 23, 27], [0, 3, 7, 10, 13, 16, 20, 23]):
        raise AssertionError(grids)
    print("self-test passed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="self-test")
    parser.add_argument("--model", default="q15")
    parser.add_argument("--direction", default="within_q15")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test or args.phase == "self-test":
        self_test()
        return
    if args.phase == "extract":
        phase_extract_fixed(args.model, args.batch_size)
        return
    if args.phase == "pairs":
        phase_pairs()
        return
    if args.phase == "eval":
        phase_eval(args.direction, args.batch_size)
        return
    if args.phase == "report":
        write_report()
        return
    if args.phase == "part-b":
        phase_part_b(args.batch_size)
        return
    raise SystemExit(f"unknown phase {args.phase}")


def part_b_by_source(part_b_payload: dict | None) -> dict | None:
    """Split the saved Part B hits by donor source. Reads I4 hits only to align the same ids."""
    if not part_b_payload:
        return None
    i4 = json.loads((ROOT / "results" / "i4" / "results.json").read_text(encoding="utf-8"))
    direction = i4["directions"]["smol_to_q15"]
    full = [int(x) for x in direction["test_pooled"]["FULL"]["hits"]]
    bare = [int(x) for x in direction["test_pooled"]["BARE-D"]["hits"]]
    rand = [int(x) for x in i4["i4d"]["test"]["arms"]["RAND-DIR"]["hits"]]
    ids = [int(i) for i in part_b_payload["ids"]]
    pooled_ids = [int(i) for i in direction["test_pooled"]["FULL"]["ids"]]
    if ids != pooled_ids or not (len(full) == len(bare) == len(rand) == len(ids)):
        raise AssertionError("Part B ids do not match the I4c pooled FULL order")
    ours = [int(x) for x in part_b_payload["hits"]]
    slices = {}
    for name in ("counterfact_other", "template_X_is"):
        chosen = [i for i, source in enumerate(part_b_payload["sources"]) if source["source"] == name]
        def total(flags, rows=chosen):
            return int(sum(flags[i] for i in rows))
        slices[name] = {
            "n": len(chosen),
            "DONOR-OTHER-REL_k": total(ours),
            "FULL_k": total(full),
            "BARE-D_k": total(bare),
            "RAND-DIR_k": total(rand),
        }
    return slices


def write_report() -> None:
    blocks = {}
    for direction in DIRECTIONS:
        path = cache_dir() / f"eval_{direction['name']}.json"
        if path.exists():
            blocks[direction["name"]] = json.loads(path.read_text())
    part_b = cache_dir() / "part_b.json"
    part_b_payload = json.loads(part_b.read_text()) if part_b.exists() else None
    results = {
        "task": "I6",
        "status": "PARTIAL" if len(blocks) < 4 or part_b_payload is None else "AGENT_COMPLETE",
        "directions_present": list(blocks),
        "part_b_present": part_b_payload is not None,
        "protocol": {
            "prompts": "primary template_index=1, newline sink prefix, last subject token",
            "max_targets_per_relation": MAX_TARGETS,
            "seed_val": SEED_VAL,
            "seed_test": SEED_TEST,
            "i2b_cross": I2B_CROSS,
            "i2b_within_layer": I2B_WITHIN,
            "grid": "layer_grid n_points=8, the I2b grid",
            "argmax": "VAL MATCHED-MISMATCHED on the grid only; ties smaller l_B then l_A",
            "test_cells": "I2b cell and VAL argmax, scored once",
            "readings": "pre-registered on TEST cross-model only. Within-model uses the same function and is not a pre-registered label.",
            "memory_cap": "torch.mps.set_per_process_memory_fraction(0.5) on a 16 GiB machine = 8 GiB",
            "correctness": "Primary template_index 1 only. A relation counts as known when the greedy first token of the newline-prefixed prompt is the answer. Within-model requires that model. Cross-model requires both models on every relation the trial uses.",
            "extra_exclusion": "Trials are dropped when the r_s(X) first token equals the r_t(Y) first token, and when the HIT, LEAK, and STAY token ids are not three distinct ids. HIT, LEAK, and STAY are then mutually exclusive.",
            "sampling": "At most 40 targets per relation, drawn independently on VAL (numpy seed 0) and TEST (numpy seed 1), relations in RELATIONS order. One source X per (target Y, r_s).",
            "other_subject": "Same split, correct on r_s, different from X and Y, and r_s(Z) answer token different from r_s(X). The trial is dropped if no such Z exists.",
            "val_arms": "VAL scores MATCHED, MISMATCHED, and BARE. RAND and the other-subject control are scored on TEST only.",
            "clopper_pearson": "One-sided 95 percent Clopper-Pearson lower bound by binary search on the binomial survival (alpha 0.05, math.lgamma). Zero successes give a lower bound of 0. The bound is compared with the other-subject control LEAK point rate.",
            "bootstrap": "Source-subject clusters, 1000 resamples, numpy seed 70, percentile 2.5 and 97.5 of the mismatched/matched HIT ratio.",
            "maps": "Cross-model Procrustes maps are fit on fit-split primary-template newline keys paired by probe id, including items the model gets wrong. Within-model uses the source key with no map.",
            "part_b_protocol": "smol to q15, lambda 2 frozen, I4c beta and Woodbury, three TEST batches of 100, the I4c FULL map. Donor state is the other CounterFact record for X with the lowest case_id and a different relation, else the template 'X is'.",
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": package_versions(),
        "directions": blocks,
        "part_b": part_b_payload,
        "part_b_by_source": part_b_by_source(part_b_payload),
    }
    results_path().write_text(json.dumps(json_safe(results), indent=2), encoding="utf-8")
    report = render_report(results)
    (ROOT / "results" / "i6" / "summary.md").write_text(report, encoding="utf-8")
    print(f"wrote {results_path()} status={results['status']}", flush=True)


def render_report(results: dict) -> str:
    status = results["status"]
    lines = [
        f"**Status: {status}**",
        "",
        "# I6: Does a swapped subject key carry the relation?",
        "",
        "Every number is copied from `results/i6/results.json`. Within-model rows use the same reading function and are not the pre-registered labels. The pre-registered labels are the cross-model TEST cells only.",
        "",
        "## Pre-registered readings (TEST, cross-model)",
        "",
    ]
    for name in ("q15_to_smol", "smol_to_q15"):
        block = results["directions"].get(name)
        if not block:
            lines.append(f"- `{name}`: not scored yet.")
            continue
        for reading in block.get("readings", []):
            lines.append(
                f"- `{name}` {reading['label_cell']} L{reading['l_A']}→L{reading['l_B']}: "
                f"**{reading['label']}**. ratio={reading.get('ratio')} "
                f"bootstrap low={reading.get('ratio_bootstrap', {}).get('low')} "
                f"high={reading.get('ratio_bootstrap', {}).get('high')} "
                f"LEAK={reading.get('leak_k')}/{reading.get('n')} "
                f"CP lower={reading.get('leak_cp_lower')} "
                f"control LEAK={reading.get('control_leak_k')}/{reading.get('n')}."
            )
    lines.extend(["", "## Protocol", ""])
    for key, value in results["protocol"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Validation curves")
    lines.append("")
    lines.append("VAL only. Gap is MATCHED HIT minus MISMATCHED HIT.")
    lines.append("")
    for name, block in results["directions"].items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append(f"n_val={block['n_val']} n_test={block['n_test']}. Argmax {block['val_argmax']}. I2b cell {block['i2b_cell']}.")
        lines.append("")
        lines.append("| l_A | l_B | grid | MATCHED | MISMATCHED | BARE | gap |")
        lines.append("| ---: | ---: | --- | ---: | ---: | ---: | ---: |")
        for cell in block["val_cells"]:
            matched = cell["arms"]["MATCHED"]["HIT"]
            mismatched = cell["arms"]["MISMATCHED"]["HIT"]
            bare = cell["arms"]["BARE"]["HIT"]
            gap = None if matched["rate"] is None else matched["rate"] - mismatched["rate"]
            lines.append(
                f"| {cell['l_A']} | {cell['l_B']} | {cell['on_grid']} | "
                f"{matched['k']}/{matched['n']} | {mismatched['k']}/{mismatched['n']} | "
                f"{bare['k']}/{bare['n']} | {None if gap is None else round(gap, 4)} |"
            )
        lines.append("")
        lines.append("TEST:")
        lines.append("")
        for cell in block["test_cells"]:
            if "arms" not in cell:
                lines.append(f"- {cell['label']} coincides with the other cell at L{cell['l_A']}→L{cell['l_B']}.")
                continue
            bits = []
            for arm, packed in cell["arms"].items():
                hit = packed["HIT"]
                leak = packed["LEAK"]
                stay = packed["STAY"]
                bits.append(f"{arm} HIT {hit['k']}/{hit['n']} LEAK {leak['k']}/{leak['n']} STAY {stay['k']}/{stay['n']}")
            lines.append(f"- {cell['label']} L{cell['l_A']}→L{cell['l_B']}: " + "; ".join(bits))
        lines.append("")
    if results.get("part_b"):
        summary = results["part_b"].get("summary", {})
        lines.extend(
            [
                "## Part B",
                "",
                "DONOR-OTHER-REL is descriptive. It is not one of the pre-registered Part A labels.",
                "",
                f"n={summary.get('n')} hits={summary.get('k')} rate={summary.get('rate')}. "
                f"CounterFact other-relation donors={summary.get('n_counterfact_other')}. "
                f"Template 'X is' donors={summary.get('n_template_X_is')}.",
                f"Stored comparators on the same 300 ids: FULL {summary.get('reference_FULL_k')}, "
                f"BARE-D {summary.get('reference_BARE-D_k')}, RAND-DIR {summary.get('reference_RAND-DIR_k')}.",
                f"McNemar vs FULL: {summary.get('mcnemar_vs_FULL')}.",
                f"McNemar vs BARE-D: {summary.get('mcnemar_vs_BARE-D')}.",
                f"McNemar vs RAND-DIR: {summary.get('mcnemar_vs_RAND-DIR')}.",
                "",
            ]
        )
        by_source = results.get("part_b_by_source") or {}
        if by_source:
            lines.append("Same facts split by donor source. Counts are hits, not rates.")
            lines.append("")
            for name, row in by_source.items():
                lines.append(
                    f"- `{name}` n={row['n']}: DONOR-OTHER-REL {row['DONOR-OTHER-REL_k']}, "
                    f"FULL {row['FULL_k']}, BARE-D {row['BARE-D_k']}, RAND-DIR {row['RAND-DIR_k']}."
                )
            lines.append("")
    else:
        lines.extend(["## Part B", "", "Not run yet.", ""])
    return "\n".join(lines) + "\n"


def phase_part_b(batch_size: int) -> None:
    """DONOR-OTHER-REL on the I4c smol→q15 TEST facts, λ=2, one batch at a time."""
    out_path = cache_dir() / "part_b.json"
    if out_path.exists():
        print("part-b cached", flush=True)
        return
    from run_i4 import (
        BETA,
        Prompt,
        eval_arm,
        load_lm,
        mcnemar_exact,
        release_lm,
        spec_for as i4_spec,
        woodbury_consolidation_apply,
        restore_weights,
        ActStore,
        fit_one_arm,
        paired_layers,
        load_cf_prompts,
    )
    i4 = json.loads((ROOT / "results" / "i4" / "results.json").read_text(encoding="utf-8"))
    direction = i4["directions"]["smol_to_q15"]
    pooled = direction["test_pooled"]
    order_ids = [int(i) for i in pooled["FULL"]["ids"]]
    batches = []
    for batch in direction["split"]["ids"]["test"]:
        batches.append([int(i) for i in batch["ids"]])
    flat = [i for batch in batches for i in batch]
    if flat != order_ids:
        raise AssertionError("I4c test batch order does not match pooled FULL ids")
    cap_memory()
    tok_s = load_tokenizer(i4_spec("smol"))
    tok_q = load_tokenizer(i4_spec("q15"))
    cf_path = ROOT / "interp" / "data" / "counterfact.json"
    prompts = load_cf_prompts(cf_path, [tok_s, tok_q])
    by_subject: dict[str, list[int]] = {}
    for index, prompt in enumerate(prompts):
        by_subject.setdefault(prompt.subject, []).append(index)
    other_prompts = []
    sources = []
    for index in order_ids:
        fact = prompts[index]
        choices = [
            j
            for j in by_subject.get(fact.subject, [])
            if j != index and prompts[j].rel != fact.rel
        ]
        if choices:
            chosen = sorted(choices, key=lambda j: prompts[j].case_id)[0]
            other_prompts.append(prompts[chosen])
            sources.append({"source": "counterfact_other", "case_id": int(prompts[chosen].case_id), "relation": prompts[chosen].rel})
        else:
            other_prompts.append(
                Prompt(before="", subject=fact.subject, after=" is", answer=fact.answer, rel="neutral", case_id=-1)
            )
            sources.append({"source": "template_X_is", "case_id": None, "relation": "neutral"})
    n_other = sum(1 for row in sources if row["source"] == "counterfact_other")
    print(f"part-b other-rel {n_other}/{len(sources)} from CounterFact, rest 'X is'", flush=True)
    # SmolLM2 has 24 layers, Qwen2.5-1.5B has 28. paired_layers uses those counts.
    from transformers import AutoConfig
    n_smol = int(AutoConfig.from_pretrained(i4_spec("smol")["name"], revision=i4_spec("smol")["revision"], local_files_only=True).num_hidden_layers)
    n_q = int(AutoConfig.from_pretrained(i4_spec("q15")["name"], revision=i4_spec("q15")["revision"], local_files_only=True).num_hidden_layers)
    lp = paired_layers(n_smol, n_q, 0.20, 0.80)
    donor_layers = sorted({la for la, _lb in lp})
    states_path = cache_dir() / "part_b_donor.npz"
    if states_path.exists():
        donor_states = np.load(states_path)["states"]
    else:
        lm = load_lm("smol", batch_size, dtype=torch.float16)
        try:
            hidden, _ntok = lm.extract_subset(other_prompts, list(range(len(other_prompts))))
            donor_states = hidden[:, donor_layers, :].float().cpu().numpy()
        finally:
            release_lm(lm)
        np.savez_compressed(states_path, states=donor_states, layers=np.array(donor_layers))
        print(f"part-b donor states {donor_states.shape}", flush=True)
    # Recipient edit. Reuse I4c activation bands for the FULL map and background keys.
    cache = ROOT / "results" / "i4" / "cache"
    donor_full = ActStore.open(cache / "i4c_acts" / "smol_to_q15_donor_full.dat", json.loads((cache / "i4c_acts" / "smol_to_q15_donor_full.json").read_text()))
    recip_full = ActStore.open(cache / "i4c_acts" / "smol_to_q15_recipient_full.dat", json.loads((cache / "i4c_acts" / "smol_to_q15_recipient_full.json").read_text()))
    train_idx = [int(i) for i in direction["split"]["ids"]["fit"]["ids"]]
    preserve_idx = [int(i) for i in direction["split"]["ids"]["preservation"]["ids"]]
    bg_idx = [int(i) for i in direction["split"]["ids"]["background"]["ids"]]
    maps = fit_one_arm("FULL", donor_full, None, recip_full, None, train_idx, lp)
    layer_slot = {layer: i for i, layer in enumerate(donor_layers)}
    lm_b = load_lm("q15", batch_size, dtype=torch.float16)
    hits = []
    try:
        edit_layers = [lb for _la, lb in lp]
        k_bg = lm_b.extract_mlp_keys([prompts[i] for i in bg_idx], edit_layers)
        from vendor_imprint.stage2 import WhitenedProcrustesMap  # noqa: F401
        for batch_i, batch_ids in enumerate(batches):
            positions = [order_ids.index(i) for i in batch_ids]
            targets = {}
            for la, lb in lp:
                rows = donor_states[positions, layer_slot[la], :]
                targets[lb] = maps["full"][lb].map_full(torch.from_numpy(rows))
            saved = woodbury_consolidation_apply(
                lm_b,
                [prompts[i] for i in batch_ids],
                targets,
                k_bg,
                edit_layers,
                lam=2.0,
                beta=BETA,
            )
            ans = []
            # answer ids from the recipient tokenizer are inside the Prompt via the loaded LM
            from vendor_imprint.stage2 import LM
            ans = np.array([lm_b.answer_id(prompts[i]) for i in batch_ids], dtype=np.int64)
            got = lm_b.eval_texts_top1([prompts[i].text for i in batch_ids], ans)
            hits.extend(bool(x) for x in got.tolist())
            restore_weights(lm_b, saved)
            print(f"part-b batch {batch_i} {int(got.sum())}/{len(batch_ids)}", flush=True)
    finally:
        release_lm(lm_b)
    full_hits = [bool(x) for x in pooled["FULL"]["hits"]]
    bare_hits = [bool(x) for x in pooled["BARE-D"]["hits"]]
    rand_hits = [bool(x) for x in i4["i4d"]["test"]["arms"]["RAND-DIR"]["hits"]]
    if not (len(hits) == len(full_hits) == 300):
        raise AssertionError(f"hit length {len(hits)}")
    summary = {
        "arm": "DONOR-OTHER-REL",
        "lambda": 2.0,
        "n": len(hits),
        "k": int(sum(hits)),
        "rate": float(sum(hits) / len(hits)),
        "n_counterfact_other": n_other,
        "n_template_X_is": len(sources) - n_other,
        "mcnemar_vs_FULL": mcnemar_exact(hits, full_hits),
        "mcnemar_vs_BARE-D": mcnemar_exact(hits, bare_hits),
        "mcnemar_vs_RAND-DIR": mcnemar_exact(hits, rand_hits),
        "reference_FULL_k": int(sum(full_hits)),
        "reference_BARE-D_k": int(sum(bare_hits)),
        "reference_RAND-DIR_k": int(sum(rand_hits)),
    }
    payload = {"summary": summary, "hits": [int(x) for x in hits], "sources": sources, "ids": order_ids}
    out_path.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")
    print("part-b", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
