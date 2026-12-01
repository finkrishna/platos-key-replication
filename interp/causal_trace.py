"""ROME-style causal tracing on the residual stream.

Corrupt every subject-token embedding with one Gaussian draw,
sigma = 3 * the population standard deviation of the input embedding matrix.
Restore the clean hidden state at one (layer, token) at a time and record the
probability of the correct answer token.
"""

from __future__ import annotations

import numpy as np
import torch

from hooks import ResidualPatcher, overwrite_positions


class NonFinite(FloatingPointError):
    pass


def embedding_sigma(model) -> tuple[float, float]:
    weight = model.model.embed_tokens.weight.detach().float()
    std = float(torch.std(weight, unbiased=False).item())
    return std, 3.0 * std


def _collate(items: list[dict], device: torch.device):
    sequences = [it["input_ids"] for it in items]
    lengths = [len(seq) for seq in sequences]
    width = max(lengths)
    ids = torch.zeros(len(items), width, dtype=torch.long, device=device)
    mask = torch.zeros(len(items), width, dtype=torch.long, device=device)
    for row, seq in enumerate(sequences):
        ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[row, : len(seq)] = 1
    return ids, mask, lengths


def _answer_prob(logits: torch.Tensor, lengths: list[int], answer_ids: list[int]) -> list[float]:
    if not torch.isfinite(logits).all():
        raise NonFinite("nonfinite logits during causal tracing")
    last = torch.tensor([n - 1 for n in lengths], device=logits.device)
    selected = logits[torch.arange(logits.shape[0], device=logits.device), last].float()
    probs = torch.softmax(selected, dim=-1)
    return [float(probs[row, answer_ids[row]].item()) for row in range(len(answer_ids))]


def _prepare_noise(items: list[dict], hidden: int, sigma: float, seed: int) -> None:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    ordered = sorted(range(len(items)), key=lambda index: items[index]["id"])
    for index in ordered:
        item = items[index]
        seq = len(item["input_ids"])
        draw = torch.randn(seq, hidden, generator=generator, dtype=torch.float32) * sigma
        keep = torch.zeros(seq, 1, dtype=torch.float32)
        for position in item["subject_positions"]:
            keep[position, 0] = 1.0
        item["noise"] = draw * keep


def _category_positions(item: dict) -> dict[str, list[int]]:
    positions = item["subject_positions"]
    length = len(item["input_ids"])
    last = length - 1
    further = list(range(positions[-1] + 1, last))
    return {
        "subject_first": [positions[0]],
        "subject_last": [positions[-1]],
        "further": further,
        "last": [last],
    }


def _mean_heatmap(grid: np.ndarray, items: list[dict]) -> dict:
    categories = ["subject_first", "subject_last", "further", "last"]
    n_layers = grid.shape[1]
    sums = {name: np.zeros(n_layers, dtype=np.float64) for name in categories}
    counts = {name: np.zeros(n_layers, dtype=np.float64) for name in categories}
    for index, item in enumerate(items):
        cats = _category_positions(item)
        for layer in range(n_layers):
            for name, positions in cats.items():
                if not positions:
                    continue
                value = float(np.mean([grid[index, layer, position] for position in positions]))
                if not np.isfinite(value):
                    continue
                sums[name][layer] += value
                counts[name][layer] += 1.0
    mean = []
    n_items = []
    for layer in range(n_layers):
        row = []
        nrow = []
        for name in categories:
            count = counts[name][layer]
            nrow.append(int(count))
            row.append(float(sums[name][layer] / count) if count else None)
        mean.append(row)
        n_items.append(nrow)
    return {"categories": categories, "mean_probability": mean, "n_items": n_items}


def _indirect_effect(grid: np.ndarray, items: list[dict], clean: np.ndarray, corrupt: np.ndarray) -> dict:
    """Mean (restored - corrupt) / (clean - corrupt). Null where the denominator is tiny."""
    categories = ["subject_first", "subject_last", "further", "last"]
    n_layers = grid.shape[1]
    sums = {name: np.zeros(n_layers, dtype=np.float64) for name in categories}
    counts = {name: np.zeros(n_layers, dtype=np.float64) for name in categories}
    for index, item in enumerate(items):
        denom = float(clean[index] - corrupt[index])
        if abs(denom) < 1e-6:
            continue
        cats = _category_positions(item)
        for layer in range(n_layers):
            for name, positions in cats.items():
                if not positions:
                    continue
                restored = float(np.mean([grid[index, layer, position] for position in positions]))
                if not np.isfinite(restored):
                    continue
                sums[name][layer] += (restored - float(corrupt[index])) / denom
                counts[name][layer] += 1.0
    mean = []
    for layer in range(n_layers):
        row = []
        for name in categories:
            count = counts[name][layer]
            row.append(float(sums[name][layer] / count) if count else None)
        mean.append(row)
    return {
        "definition": "(P_restored - P_corrupt) / (P_clean - P_corrupt), items with |P_clean - P_corrupt| < 1e-6 omitted",
        "mean": mean,
    }


def _run_grid(model, items: list[dict], batch_size: int, kind: str) -> np.ndarray:
    """kind is 'residual', 'attn', or 'mlp'. `sigma_note_embeds` is the corrupt embedding builder."""
    device = next(model.parameters()).device
    n_layers = model.config.num_hidden_layers
    width = max(len(item["input_ids"]) for item in items)
    grid = np.full((len(items), n_layers, width), np.nan, dtype=np.float64)
    patcher = ResidualPatcher(model)
    hidden = model.config.hidden_size

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        ids, mask, lengths = _collate(chunk, device)
        clean_embeds = model.model.embed_tokens(ids)
        noise = torch.zeros(len(chunk), ids.shape[1], hidden, dtype=torch.float32, device=device)
        for row, item in enumerate(chunk):
            noise[row, : item["noise"].shape[0]] = item["noise"].to(device)
        corrupt_embeds = (clean_embeds.float() + noise).to(dtype=clean_embeds.dtype)
        if kind == "residual":
            _logits, residual = patcher.capture(clean_embeds, mask)
            banks = {"residual": residual}
        else:
            _logits, residual, attention, mlp = patcher.capture_sublayers(clean_embeds, mask)
            banks = {"residual": residual, "attn": attention, "mlp": mlp}
        clean_bank = banks[kind]
        answer_ids = [item["answer_id"] for item in chunk]
        for layer in range(n_layers):
            for position in range(ids.shape[1]):
                valid_list = [position < length for length in lengths]
                if not any(valid_list):
                    continue
                # Variant traces only need the heatmap columns, not every token.
                if kind != "residual":
                    interesting = False
                    for item, is_valid in zip(chunk, valid_list):
                        if not is_valid:
                            continue
                        cats = _category_positions(item)
                        if any(position in positions for positions in cats.values()):
                            interesting = True
                            break
                    if not interesting:
                        continue
                positions = torch.tensor(
                    [position if position < length else 0 for length in lengths],
                    dtype=torch.long,
                    device=device,
                )
                valid = torch.tensor(valid_list, dtype=torch.bool, device=device)
                values = clean_bank[layer][torch.arange(len(chunk), device=device), positions]

                def _patch(index, hidden_out, layer=layer, positions=positions, values=values, valid=valid):
                    if index != layer:
                        return None
                    return overwrite_positions(hidden_out, positions, values, valid)

                if kind == "residual":
                    logits = patcher.logits(corrupt_embeds, mask, _patch)
                else:
                    logits = patcher.logits_subpatch(
                        corrupt_embeds, mask, kind, layer, positions, values, valid
                    )
                probs = _answer_prob(logits, lengths, answer_ids)
                for row, prob in enumerate(probs):
                    if valid_list[row]:
                        grid[start + row, layer, position] = prob
        print(f"  trace:{kind} items {start + len(chunk)}/{len(items)}", flush=True)
    return grid


def evaluate(model, items: list[dict], batch_size: int, seed: int, variants: bool = True) -> dict:
    device = next(model.parameters()).device
    std, sigma = embedding_sigma(model)
    hidden = model.config.hidden_size
    _prepare_noise(items, hidden, sigma, seed)
    patcher = ResidualPatcher(model)
    clean_probs = []
    corrupt_probs = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        ids, mask, lengths = _collate(chunk, device)
        clean_embeds = model.model.embed_tokens(ids)
        noise = torch.zeros(len(chunk), ids.shape[1], hidden, dtype=torch.float32, device=device)
        for row, item in enumerate(chunk):
            noise[row, : item["noise"].shape[0]] = item["noise"].to(device)
        corrupt_embeds = (clean_embeds.float() + noise).to(dtype=clean_embeds.dtype)
        clean_logits = patcher.logits(clean_embeds, mask)
        corrupt_logits = patcher.logits(corrupt_embeds, mask)
        answer_ids = [item["answer_id"] for item in chunk]
        clean_probs.extend(_answer_prob(clean_logits, lengths, answer_ids))
        corrupt_probs.extend(_answer_prob(corrupt_logits, lengths, answer_ids))

    grid = _run_grid(model, items, batch_size, "residual")
    heatmap = _mean_heatmap(grid, items)
    importance = []
    for index, item in enumerate(items):
        length = len(item["input_ids"])
        scores = []
        for position in range(length):
            column = grid[index, :, position]
            scores.append(float(np.nanmax(column)))
        importance.append(scores)

    same_subject_token = sum(1 for item in items if len(item["subject_positions"]) == 1)
    result = {
        "definition": (
            "Add N(0, sigma^2) to every subject-token embedding, one draw per item. "
            "sigma = 3 * population std of embed_tokens.weight. "
            "Restore the clean module output at one (layer, position). "
            "The recorded value is the probability of the correct answer token. "
            "subject_first and subject_last are the first and last subject tokens. "
            "further is the mean over tokens strictly after the subject and strictly before the last token. "
            "last is the final prompt token. "
            "Layer k is the decoder-layer output residual, except attn/mlp variants which restore that sublayer's output before the residual add."
        ),
        "embedding_std_population": std,
        "noise_sigma": sigma,
        "noise_samples_per_item": 1,
        "noise_seed": seed,
        "n_items": len(items),
        "n_single_token_subjects": same_subject_token,
        "clean_probability_mean": float(np.mean(clean_probs)),
        "corrupt_probability_mean": float(np.mean(corrupt_probs)),
        "clean_probability_median": float(np.median(clean_probs)),
        "corrupt_probability_median": float(np.median(corrupt_probs)),
        "heatmap": heatmap,
        "indirect_effect": _indirect_effect(
            grid, items, np.asarray(clean_probs), np.asarray(corrupt_probs)
        ),
        "token_importance_max_over_layers": importance,
    }
    if variants:
        for kind in ("mlp", "attn"):
            try:
                variant_grid = _run_grid(model, items, batch_size, kind)
                result[f"{kind}_heatmap"] = _mean_heatmap(variant_grid, items)
            except (NonFinite, RuntimeError, TypeError, ValueError) as exc:
                result[f"{kind}_heatmap"] = {"error": f"{type(exc).__name__}: {exc}"}
    # Drop per-item noise so later stages do not serialize it.
    for item in items:
        item.pop("noise", None)
    return result
