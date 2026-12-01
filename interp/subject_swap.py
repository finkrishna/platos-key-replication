"""Within-model subject swap at the last subject token.

Success means the target prompt's greedy next token becomes the source
item's answer token. Pairs that already share that answer token are excluded.
"""

from __future__ import annotations

import numpy as np
import torch

from hooks import ResidualPatcher, overwrite_positions


def _collate_ids(sequences: list[list[int]], device: torch.device):
    lengths = [len(seq) for seq in sequences]
    width = max(lengths)
    ids = torch.zeros(len(sequences), width, dtype=torch.long, device=device)
    mask = torch.zeros(len(sequences), width, dtype=torch.long, device=device)
    for row, seq in enumerate(sequences):
        ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[row, : len(seq)] = 1
    return ids, mask, lengths


def _non_subject_position(item: dict) -> int | None:
    last = len(item["input_ids"]) - 1
    subject = set(item["subject_positions"])
    if last not in subject:
        return last
    if 0 not in subject:
        return 0
    return None


def _same_answer(left: dict, right: dict) -> bool:
    if left["answer_id"] == right["answer_id"]:
        return True
    return left["answer"].strip().casefold() == right["answer"].strip().casefold()


def build_pairs(items: list[dict], max_pairs: int, seed: int) -> dict:
    """Seeded pairs inside each relation, plus a cross-relation source for control (a)."""
    by_relation: dict[str, list[int]] = {}
    for index, item in enumerate(items):
        by_relation.setdefault(item["relation"], []).append(index)
    selector = np.random.default_rng(seed)
    cross = np.random.default_rng(seed + 1)
    pairs = []
    excluded_same_answer = 0
    for relation in sorted(by_relation):
        indexes = by_relation[relation]
        candidates = []
        for left in indexes:
            for right in indexes:
                if left == right:
                    continue
                if _same_answer(items[left], items[right]):
                    excluded_same_answer += 1
                    continue
                candidates.append((left, right))
        candidates.sort()
        if len(candidates) > max_pairs:
            chosen = np.sort(selector.choice(len(candidates), size=max_pairs, replace=False))
            candidates = [candidates[int(i)] for i in chosen]
        for left, right in candidates:
            pool = [
                index
                for index, item in enumerate(items)
                if item["relation"] != relation and not _same_answer(item, items[right])
            ]
            if not pool:
                continue
            other = pool[int(cross.integers(0, len(pool)))]
            pairs.append(
                {
                    "a": left,
                    "b": right,
                    "c": other,
                    "relation": relation,
                    "non_subject": _non_subject_position(items[right]),
                }
            )
    return {
        "pairs": pairs,
        "n_same_answer_ordered_pairs_excluded": excluded_same_answer,
        "max_pairs_per_relation": max_pairs,
        "pair_seed": seed,
        "cross_seed": seed + 1,
    }


def _same_norm(source: torch.Tensor, seed: int, pair_index: int, layer: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed((seed + 17) * 1_000_003 + pair_index * 10_007 + layer)
    draw = torch.randn(source.shape, generator=generator, dtype=torch.float32)
    draw_norm = torch.linalg.vector_norm(draw)
    source_norm = torch.linalg.vector_norm(source.float())
    if float(draw_norm) == 0.0:
        return torch.zeros_like(source)
    return (draw / draw_norm * source_norm).to(dtype=source.dtype)


def _cache_subject_vectors(model, items: list[dict], batch_size: int) -> list[list[torch.Tensor]]:
    device = next(model.parameters()).device
    n_layers = model.config.num_hidden_layers
    vectors: list[list[torch.Tensor] | None] = [None] * len(items)
    patcher = ResidualPatcher(model)
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        ids, mask, lengths = _collate_ids([item["input_ids"] for item in chunk], device)
        embeds = model.model.embed_tokens(ids)
        _logits, residual = patcher.capture(embeds, mask)
        for row, item in enumerate(chunk):
            position = item["subject_positions"][-1]
            per_layer = []
            for layer in range(n_layers):
                per_layer.append(residual[layer][row, position].detach().to("cpu"))
            vectors[start + row] = per_layer
    if any(row is None for row in vectors):
        raise RuntimeError("missing cached subject vector")
    return vectors  # type: ignore[return-value]


def _run_condition(model, items, pairs, vectors, condition: str, layer: int, batch_size: int, seed: int) -> list[bool]:
    device = next(model.parameters()).device
    patcher = ResidualPatcher(model)
    usable = []
    hit_map = {}
    for pair_index, pair in enumerate(pairs):
        if condition == "nonsubject" and pair["non_subject"] is None:
            hit_map[pair_index] = False
            continue
        usable.append(pair_index)

    for start in range(0, len(usable), batch_size):
        chosen = usable[start : start + batch_size]
        sequences = []
        positions = []
        values = []
        targets = []
        for pair_index in chosen:
            pair = pairs[pair_index]
            target_item = items[pair["b"]]
            sequences.append(target_item["input_ids"])
            if condition == "main":
                source_index = pair["a"]
                position = target_item["subject_positions"][-1]
                vector = vectors[source_index][layer]
                target = items[source_index]["answer_id"]
            elif condition == "cross":
                source_index = pair["c"]
                position = target_item["subject_positions"][-1]
                vector = vectors[source_index][layer]
                target = items[source_index]["answer_id"]
            elif condition == "random":
                source_index = pair["a"]
                position = target_item["subject_positions"][-1]
                vector = _same_norm(vectors[source_index][layer], seed, pair_index, layer)
                target = items[source_index]["answer_id"]
            elif condition == "nonsubject":
                source_index = pair["a"]
                position = pair["non_subject"]
                vector = vectors[source_index][layer]
                target = items[source_index]["answer_id"]
            else:
                raise ValueError(condition)
            positions.append(position)
            values.append(vector)
            targets.append(target)
        ids, mask, lengths = _collate_ids(sequences, device)
        embeds = model.model.embed_tokens(ids)
        pos = torch.tensor(positions, dtype=torch.long, device=device)
        vals = torch.stack([value.to(device=device, dtype=embeds.dtype) for value in values], dim=0)
        valid = torch.ones(len(chosen), dtype=torch.bool, device=device)

        def _patch(index, hidden, layer=layer, pos=pos, vals=vals, valid=valid):
            if index != layer:
                return None
            return overwrite_positions(hidden, pos, vals, valid)

        logits = patcher.logits(embeds, mask, _patch)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite logits during subject swap")
        last = torch.tensor([n - 1 for n in lengths], device=device)
        pred = logits[torch.arange(len(chosen), device=device), last].argmax(dim=-1).tolist()
        for row, pair_index in enumerate(chosen):
            hit_map[pair_index] = int(pred[row]) == int(targets[row])
    return [bool(hit_map[index]) for index in range(len(pairs))]


def evaluate(model, items: list[dict], batch_size: int, max_pairs: int, seed: int) -> dict:
    n_layers = model.config.num_hidden_layers
    built = build_pairs(items, max_pairs=max_pairs, seed=seed)
    pairs = built["pairs"]
    if not pairs:
        return {
            "definition": "No subject-swap pairs were available after exclusions.",
            "n_layers": n_layers,
            "n_pairs": 0,
            "n_same_answer_ordered_pairs_excluded": built["n_same_answer_ordered_pairs_excluded"],
            "max_pairs_per_relation": max_pairs,
            "pair_seed": seed,
            "cross_seed": seed + 1,
            "pair_ids": [],
            "by_layer": [],
            "by_relation": {},
            "peak_layer_index": None,
            "peak_layers_tied": [],
            "peak_depth_fraction": None,
            "peak_main_rate": None,
            "peak_margins": None,
            "beats_each_control_by_0.20": None,
        }
    vectors = _cache_subject_vectors(model, items, batch_size)
    conditions = ("main", "cross", "random", "nonsubject")
    hits = {name: [] for name in conditions}
    for layer in range(n_layers):
        for name in conditions:
            hits[name].append(_run_condition(model, items, pairs, vectors, name, layer, batch_size, seed))
        print(f"  swap layer {layer + 1}/{n_layers}", flush=True)

    def _rate(flags: list[bool]) -> float | None:
        if not flags:
            return None
        return float(sum(bool(flag) for flag in flags) / len(flags))

    by_layer = []
    for layer in range(n_layers):
        by_layer.append(
            {
                "layer_index": layer,
                "depth_fraction": (layer + 1) / n_layers,
                "n_pairs": len(pairs),
                "main": _rate(hits["main"][layer]),
                "control_cross_relation": _rate(hits["cross"][layer]),
                "control_random_same_norm": _rate(hits["random"][layer]),
                "control_non_subject_position": _rate(hits["nonsubject"][layer]),
                "main_count": int(sum(hits["main"][layer])),
                "control_cross_relation_count": int(sum(hits["cross"][layer])),
                "control_random_same_norm_count": int(sum(hits["random"][layer])),
                "control_non_subject_position_count": int(sum(hits["nonsubject"][layer])),
            }
        )

    relations = sorted({pair["relation"] for pair in pairs})
    by_relation = {}
    for relation in relations:
        indexes = [i for i, pair in enumerate(pairs) if pair["relation"] == relation]
        rows = []
        for layer in range(n_layers):
            rows.append(
                {
                    "layer_index": layer,
                    "depth_fraction": (layer + 1) / n_layers,
                    "n_pairs": len(indexes),
                    "main": _rate([hits["main"][layer][i] for i in indexes]),
                    "control_cross_relation": _rate([hits["cross"][layer][i] for i in indexes]),
                    "control_random_same_norm": _rate([hits["random"][layer][i] for i in indexes]),
                    "control_non_subject_position": _rate([hits["nonsubject"][layer][i] for i in indexes]),
                }
            )
        by_relation[relation] = rows

    main_rates = [row["main"] for row in by_layer]
    peak = int(np.argmax(np.asarray(main_rates, dtype=np.float64))) if main_rates else None
    peak_rate = None if peak is None else main_rates[peak]
    tied = []
    if peak_rate is not None:
        tied = [row["layer_index"] for row in by_layer if row["main"] == peak_rate]
    peak_row = None if peak is None else by_layer[peak]
    margins = None
    if peak_row is not None and peak_row["main"] is not None:
        margins = {
            "versus_cross_relation": peak_row["main"] - peak_row["control_cross_relation"],
            "versus_random_same_norm": peak_row["main"] - peak_row["control_random_same_norm"],
            "versus_non_subject_position": peak_row["main"] - peak_row["control_non_subject_position"],
        }
    ac4_margin = 0.20
    beats = None
    if margins is not None:
        beats = all(value >= ac4_margin for value in margins.values())

    return {
        "definition": (
            "Write the source item's residual at its last subject token into the target "
            "prompt at one layer. Success is the target's greedy next token equaling the "
            "source answer's first token. Pairs inside a relation are excluded when they share "
            "an answer token or the same answer text ignoring case. "
            "depth_fraction = (layer_index + 1) / n_layers. "
            "control_cross_relation writes a random other relation's subject vector and scores "
            "that other item's answer. control_random_same_norm writes a fresh Gaussian vector "
            "rescaled to the source vector's L2 norm. control_non_subject_position writes the "
            "source subject vector at the target's last token."
        ),
        "n_layers": n_layers,
        "n_pairs": len(pairs),
        "n_same_answer_ordered_pairs_excluded": built["n_same_answer_ordered_pairs_excluded"],
        "max_pairs_per_relation": max_pairs,
        "pair_seed": seed,
        "cross_seed": seed + 1,
        "pair_ids": [[items[p["a"]]["id"], items[p["b"]]["id"], items[p["c"]]["id"]] for p in pairs],
        "by_layer": by_layer,
        "by_relation": by_relation,
        "peak_layer_index": peak,
        "peak_layers_tied": tied,
        "peak_depth_fraction": None if peak is None else (peak + 1) / n_layers,
        "peak_main_rate": peak_rate,
        "peak_margins": margins,
        "beats_each_control_by_0.20": beats,
    }
