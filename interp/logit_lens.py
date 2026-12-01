"""Logit lens: final RMSNorm and unembedding at the last prompt token."""

from __future__ import annotations

import numpy as np
import torch

from hooks import ResidualPatcher


def lens_logits(model, hidden_last: torch.Tensor) -> torch.Tensor:
    """`hidden_last` is [batch, hidden] residual. Returns float32 logits [batch, vocab]."""
    normed = model.model.norm(hidden_last)
    return model.lm_head(normed).float()


def rank_and_probability(logits: torch.Tensor, answer_ids: list[int]) -> tuple[list[int], list[float]]:
    """Rank is 1 plus the count of logits strictly greater than the answer logit."""
    ranks = []
    probs = []
    probabilities = torch.softmax(logits, dim=-1)
    for row, answer_id in enumerate(answer_ids):
        row_logits = logits[row]
        answer_logit = row_logits[answer_id]
        rank = 1 + int(torch.sum(row_logits > answer_logit).item())
        ranks.append(rank)
        probs.append(float(probabilities[row, answer_id].item()))
    return ranks, probs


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


def evaluate(model, items: list[dict], batch_size: int) -> dict:
    """Median rank and probability of the correct answer token after each layer."""
    device = next(model.parameters()).device
    n_layers = model.config.num_hidden_layers
    ranks = [[] for _ in range(n_layers)]
    probs = [[] for _ in range(n_layers)]
    last_layer_vs_model = []
    patcher = ResidualPatcher(model)

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        ids, mask, lengths = _collate(chunk, device)
        embeds = model.model.embed_tokens(ids)
        logits, residual = patcher.capture(embeds, mask)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite logits during logit lens")
        answer_ids = [it["answer_id"] for it in chunk]
        last = torch.tensor([n - 1 for n in lengths], device=device)
        model_logits = logits[torch.arange(len(chunk), device=device), last].float()
        model_prob = torch.softmax(model_logits, dim=-1)
        for layer in range(n_layers):
            hidden_last = residual[layer][torch.arange(len(chunk), device=device), last]
            layer_logits = lens_logits(model, hidden_last)
            layer_ranks, layer_probs = rank_and_probability(layer_logits, answer_ids)
            ranks[layer].extend(layer_ranks)
            probs[layer].extend(layer_probs)
            if layer == n_layers - 1:
                for row, answer_id in enumerate(answer_ids):
                    last_layer_vs_model.append(
                        abs(float(torch.softmax(layer_logits[row], dim=-1)[answer_id]) - float(model_prob[row, answer_id]))
                    )

    return {
        "definition": (
            "At each decoder-layer residual output, apply model.model.norm and lm_head "
            "at the last prompt token. Rank is 1 + the number of vocabulary logits "
            "strictly greater than the answer-token logit. Median is numpy's even-count average."
        ),
        "n_items": len(items),
        "n_layers": n_layers,
        "layer_index": list(range(n_layers)),
        "median_rank": [float(np.median(np.asarray(rows, dtype=np.float64))) for rows in ranks],
        "median_probability": [float(np.median(np.asarray(rows, dtype=np.float64))) for rows in probs],
        "mean_probability": [float(np.mean(np.asarray(rows, dtype=np.float64))) for rows in probs],
        "max_abs_last_layer_prob_minus_model_prob": float(max(last_layer_vs_model) if last_layer_vs_model else 0.0),
    }
