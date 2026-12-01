"""Independent target construction, scoring, hook and paired-stat helpers for I34 QC.

No producer target-builder, scorer, or hook functions are used here. Producer model
loading/split data may be passed in by the calling harness.
"""
from __future__ import annotations
import math
import random
from collections import defaultdict
import numpy as np
import torch


def rand_dir_targets(current: torch.Tensor, full: torch.Tensor, seed: int = 3408) -> torch.Tensor:
    """Recipient state plus an isotropic per-fact, per-layer FULL-gap norm."""
    if current.shape != full.shape:
        raise ValueError(f"current/FULL shapes differ: {current.shape}, {full.shape}")
    gap = full.float() - current.float()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    direction = torch.randn(gap.shape, generator=gen, dtype=torch.float32)
    flat_gap, flat_dir = gap.reshape(-1, gap.shape[-1]), direction.reshape(-1, gap.shape[-1])
    norms = torch.linalg.vector_norm(flat_gap, dim=-1, keepdim=True)
    unit = flat_dir / torch.linalg.vector_norm(flat_dir, dim=-1, keepdim=True).clamp_min(1e-12)
    return (current.float() + (unit * norms).reshape_as(gap)).to(current.dtype)


def wrong_subject_source_indices(subjects: list[str], relations: list[str], seed: int = 3409) -> np.ndarray:
    """Within-relation derangement, preserving the relation while changing subject."""
    if len(subjects) != len(relations):
        raise ValueError("subjects/relations length mismatch")
    groups = defaultdict(list)
    for i, rel in enumerate(relations):
        groups[rel].append(i)
    out = np.arange(len(subjects))
    rng = random.Random(seed)
    for rel, ids in groups.items():
        if len(ids) < 2:
            raise ValueError(f"relation {rel!r} has fewer than two facts; cannot derange")
        order = list(ids)
        rng.shuffle(order)
        # Rotate until every source subject differs from its recipient subject.
        for shift in range(1, len(order)):
            candidate = order[shift:] + order[:shift]
            if all(subjects[dst] != subjects[src] for dst, src in zip(order, candidate)):
                for dst, src in zip(order, candidate):
                    out[dst] = src
                break
        else:
            raise ValueError(f"no subject derangement for relation {rel!r}")
    return out


def donor_knows_nothing_mask(donor_correct, recipient_correct) -> np.ndarray:
    """Both models fail their own gold answer; retain only recipient-wrong cases."""
    a, b = np.asarray(donor_correct, dtype=bool), np.asarray(recipient_correct, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("donor/recipient correctness shapes differ")
    return ~(a | b)


def mcnemar_exact(a, b) -> dict:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if a.shape != b.shape:
        raise ValueError("paired hit arrays differ in shape")
    n10 = int(np.sum(a & ~b)); n01 = int(np.sum(~a & b)); n = n10 + n01
    if n == 0:
        return {"n10": 0, "n01": 0, "discordant": 0, "p_two_sided": 1.0}
    k = min(n10, n01)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / (2**n))
    return {"n10": n10, "n01": n01, "discordant": n, "p_two_sided": p}


def agreement_kappa(cpu_hits, producer_hits) -> dict:
    a, b = np.asarray(cpu_hits, bool), np.asarray(producer_hits, bool)
    if a.shape != b.shape:
        raise ValueError("paired hit arrays differ in shape")
    agree = int(np.sum(a == b)); n = len(a)
    pa, pb = float(a.mean()), float(b.mean())
    pe = pa * pb + (1 - pa) * (1 - pb)
    return {"n": n, "agree": agree, "discordant": n - agree,
            "cpu_only": int(np.sum(a & ~b)), "producer_only": int(np.sum(~a & b)),
            "cohen_kappa": (agree / n - pe) / (1 - pe) if n and pe < 1 else None}


@torch.inference_mode()
def own_top1(model, tokenizer, texts: list[str], answers: list[int], batch_size: int = 1) -> np.ndarray:
    """Unpatched greedy first-token answer scoring, separate from producer scorer."""
    hits = []
    device = next(model.parameters()).device
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start:start+batch_size], padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        lengths = enc["attention_mask"].sum(-1) - 1
        rows = torch.arange(len(lengths), device=device)
        logits = model(**enc, use_cache=False).logits[rows, lengths]
        top = logits.argmax(-1).cpu().numpy()
        hits.extend(bool(x == y) for x, y in zip(top, answers[start:start+len(top)]))
    return np.asarray(hits, dtype=bool)


@torch.inference_mode()
def extract_nl_lex_vector(model, tokenizer, template: str, subject: str) -> torch.Tensor:
    """Run sink-prefixed bare-subject prompt and return last subject residual at all layers."""
    subject_at = template.index(subject)
    bare = (template[subject_at - 1] if subject_at > 0 and template[subject_at - 1].isspace() else "") + subject
    text = "\n" + bare
    offsets = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True, return_tensors="pt")["offset_mapping"][0]
    start = len("\n") + len(bare) - len(subject)
    end = start + len(subject)
    overlap = ((offsets[:, 1] > start) & (offsets[:, 0] < end) & (offsets[:, 1] > offsets[:, 0])).nonzero().flatten()
    if not len(overlap):
        raise ValueError(f"subject span not tokenized: {subject}")
    pos = int(overlap[-1])
    enc = tokenizer(text, add_special_tokens=True, return_tensors="pt")
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    out = model.model(**enc, output_hidden_states=True, use_cache=False)
    # hidden_states index 0 is embedding; index L is output of decoder layer L-1.
    return torch.stack([h[0, pos].detach().float().cpu() for h in out.hidden_states[1:]])


@torch.inference_mode()
def own_hook_hits(model, tokenizer, pairs: list[dict], rows_by_id: dict, layer: int,
                  vectors: list[torch.Tensor], sink_prefix: str = "", batch_size: int = 1) -> np.ndarray:
    """Patch a decoder layer's residual output at the target subject's final token.

    The hook is installed/removed per batch. `rows_by_id` rows provide template,
    subject, and answer_id; each pair's source answer is scored on target prompt.
    """
    device = next(model.parameters()).device
    hits = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start:start+batch_size]
        texts, positions, target_ids = [], [], []
        for pair in chunk:
            row = rows_by_id[pair["target_id"]]
            template, subj = row["template"], row["subject"]
            text = sink_prefix + template
            enc0 = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True, return_tensors="pt")
            offsets = enc0["offset_mapping"][0]
            s0 = len(sink_prefix) + template.index(subj)
            span = ((offsets[:, 1] > s0) & (offsets[:, 0] < s0 + len(subj)) & (offsets[:, 1] > offsets[:, 0])).nonzero().flatten()
            if not len(span):
                raise ValueError(f"target subject span missing: {subj}")
            texts.append(text); positions.append(int(span[-1]))
            target_ids.append(int(rows_by_id[pair["source_id"]]["answer_id"]))
        enc = tokenizer(texts, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        lengths = enc["attention_mask"].sum(-1) - 1
        rows = torch.arange(len(chunk), device=device)
        payload = torch.stack([v[layer] for v in vectors[start:start+len(chunk)]]).to(device)
        pos = torch.tensor(positions, device=device)
        def patch(_module, _inputs, output):
            hs = output[0] if isinstance(output, tuple) else output
            changed = hs.clone()
            changed[rows, pos] = payload.to(dtype=changed.dtype)
            return (changed, *output[1:]) if isinstance(output, tuple) else changed
        handle = model.model.layers[layer].register_forward_hook(patch)
        try:
            logits = model(**enc, use_cache=False).logits[rows, lengths]
        finally:
            handle.remove()
        pred = logits.argmax(-1).cpu().tolist()
        hits.extend(p == a for p, a in zip(pred, target_ids))
    return np.asarray(hits, dtype=bool)
