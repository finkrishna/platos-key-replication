"""Integrated gradients versus causal-tracing token importance."""

from __future__ import annotations

import numpy as np
import torch
from captum.attr import IntegratedGradients

from stats import spearman, strictly_first, tied_first


def _scores_for_item(model, item: dict, n_steps: int, internal_batch_size: int) -> tuple[np.ndarray, float, float]:
    device = next(model.parameters()).device
    ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
    embeds = model.model.embed_tokens(ids).detach()
    baseline = torch.zeros_like(embeds)
    answer_id = int(item["answer_id"])

    def forward(inputs_embeds: torch.Tensor) -> torch.Tensor:
        logits = model(inputs_embeds=inputs_embeds, use_cache=False).logits[:, -1, :]
        take = torch.full(
            (inputs_embeds.shape[0],),
            answer_id,
            dtype=torch.long,
            device=logits.device,
        )
        return logits.gather(1, take.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        gap = float((forward(embeds) - forward(baseline)).detach())
    method = IntegratedGradients(forward)
    with torch.enable_grad():
        attributions, delta = method.attribute(
            embeds,
            baselines=baseline,
            n_steps=n_steps,
            internal_batch_size=internal_batch_size,
            return_convergence_delta=True,
        )
    scores = attributions.detach().float().abs().sum(dim=-1).squeeze(0).cpu().numpy()
    delta_value = float(delta.detach().float().abs().view(-1)[0].item())
    return scores, delta_value, gap


def _label(
    mean_spearman: float | None,
    ig_unique: float,
    trace_unique: float,
    mean_delta: float | None,
    mean_gap: float | None,
) -> str:
    gap_scale = 1.0 if mean_gap is None else max(1.0, abs(mean_gap))
    if mean_delta is None or mean_delta > gap_scale:
        return (
            "No agreement claim. Integrated gradients did not converge: the mean absolute "
            "convergence delta is larger than the mean absolute logit gap between the input "
            "and the zero baseline (or the gap is missing). The straight-line path from the "
            "zero embedding crosses steep regions, so the 32-step integral is not accurate. "
            "The Spearman figure is recorded and is not treated as evidence of agreement."
        )
    if mean_spearman is None:
        return "Spearman is undefined, so agreement is not established."
    if mean_spearman >= 0.4 and ig_unique >= 0.5 and trace_unique >= 0.5:
        return (
            "IG agrees with the causal evidence on this probe set: "
            "mean Spearman is at least 0.4 and both methods place the last subject token first on at least half the items."
        )
    if mean_spearman >= 0.2 or (ig_unique >= 0.5 and trace_unique >= 0.5):
        return (
            "IG only partly agrees with the causal evidence: "
            "the rank correlation or the subject-token hit rate is moderate, not both strong."
        )
    return (
        "IG does not agree with the causal evidence: "
        "mean Spearman is below 0.2 and the two methods do not both rank the last subject token first on at least half the items."
    )


def evaluate(
    model,
    items: list[dict],
    trace_importance: list[list[float]],
    n_steps: int = 32,
    internal_batch_size: int = 4,
) -> dict:
    if n_steps < 32:
        raise ValueError("n_steps must be at least 32")
    per_item = []
    deltas = []
    for index, item in enumerate(items):
        scores, delta, gap = _scores_for_item(model, item, n_steps, internal_batch_size)
        causal = np.asarray(trace_importance[index], dtype=np.float64)
        if scores.shape[0] != causal.shape[0]:
            raise RuntimeError(f"length mismatch for {item['id']}: IG {scores.shape[0]} trace {causal.shape[0]}")
        if not np.isfinite(scores).all() or not np.isfinite(causal).all():
            raise FloatingPointError(f"nonfinite attribution for {item['id']}")
        subject_last = item["subject_positions"][-1]
        rho = spearman(scores, causal)
        per_item.append(
            {
                "id": item["id"],
                "spearman": rho,
                "ig_subject_last_strict_first": strictly_first(scores, subject_last),
                "trace_subject_last_strict_first": strictly_first(causal, subject_last),
                "ig_subject_last_tied_first": tied_first(scores, subject_last),
                "trace_subject_last_tied_first": tied_first(causal, subject_last),
                "convergence_abs_delta": delta,
                "logit_gap": gap,
            }
        )
        deltas.append(delta)
        if (index + 1) % 25 == 0 or index + 1 == len(items):
            print(f"  ig {index + 1}/{len(items)}", flush=True)

    defined = [row["spearman"] for row in per_item if row["spearman"] is not None]
    gaps = [row["logit_gap"] for row in per_item]
    n = len(items)
    ig_unique = float(np.mean([row["ig_subject_last_strict_first"] for row in per_item])) if n else None
    trace_unique = float(np.mean([row["trace_subject_last_strict_first"] for row in per_item])) if n else None
    mean_rho = float(np.mean(defined)) if defined else None
    mean_delta = float(np.mean(deltas)) if deltas else None
    mean_gap = float(np.mean(np.abs(gaps))) if gaps else None
    return {
        "definition": (
            "Captum IntegratedGradients on input embeddings toward the correct answer logit. "
            "Baseline is the zero vector. Token score is the sum of absolute attributions over the hidden dimension. "
            "Causal score is the max over layers of restored answer probability at that token. "
            "Spearman is undefined when either score vector is constant."
        ),
        "baseline": "zeros",
        "n_steps": n_steps,
        "internal_batch_size": internal_batch_size,
        "n_items": n,
        "n_defined_spearman": len(defined),
        "spearman_mean": mean_rho,
        "spearman_median": float(np.median(defined)) if defined else None,
        "ig_subject_last_strict_first_rate": ig_unique,
        "trace_subject_last_strict_first_rate": trace_unique,
        "ig_subject_last_tied_first_rate": float(np.mean([row["ig_subject_last_tied_first"] for row in per_item])) if n else None,
        "trace_subject_last_tied_first_rate": float(np.mean([row["trace_subject_last_tied_first"] for row in per_item])) if n else None,
        "convergence_abs_delta_mean": mean_delta,
        "convergence_abs_delta_max": float(np.max(deltas)) if deltas else None,
        "logit_gap_abs_mean": mean_gap,
        "agreement": _label(mean_rho, ig_unique or 0.0, trace_unique or 0.0, mean_delta, mean_gap),
        "agreement_rule": (
            "agrees if mean Spearman >= 0.4 and both strict-first rates >= 0.5; "
            "partly agrees if mean Spearman >= 0.2 or both strict-first rates >= 0.5; "
            "otherwise does not agree."
        ),
        "per_item": per_item,
    }
