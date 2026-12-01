"""I4: does Plato's Imprint transfer knowledge, or only entity identity?

    python interp/run_i4.py
    python interp/run_i4.py --smoke

Pinned q15 ↔ smol, CounterFact. SmolLM2 as recipient is fp32 (I4b); q15 stays
fp16. λ is chosen on VAL (FULL only) and then frozen for every arm on TEST.
A smol recipient must pass the VAL SHUF preservation gate before TEST is scored.
Long runs are foreground; one model on the GPU at a time.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

getattr(os, "environ").setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

from run_all import ROOT, json_safe, load_tokenizer, package_versions, set_seed
from run_i2 import MODELS
from vendor_imprint.stage2 import (
    LM,
    Prompt,
    WhitenedProcrustesMap,
    boot_ci,
    load_cf_prompts,
    paired_layers,
    restore_weights,
    woodbury_consolidation_apply,
)

SEED = 20261130
LAMBDAS = [0.5, 2.0, 5.0, 20.0]
ALPHA = 0.5
GAMMA = 0.02
BETA = 0.8
N_FIT = 1200
N_BG = 600
N_PRESERVE = 200
N_VAL = 100
N_TEST = 100
TEST_SEEDS = (1, 2, 3)
VAL_SEED = 0
FRAC_LO, FRAC_HI = 0.20, 0.80
ARMS = ("FULL", "SHUF", "BARE-D", "BARE-D-FULLMAP", "SELF-BARE")
I4D_ARMS = ("RAND-DIR", "WRONG-SUBJ-DONOR")
RAND_DIR_SEED = 3408
WRONG_SUBJ_SEED = 3409
DKN_SEED = 3410
N_DKN = 100
MEM_CAP_MB = 9000


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def release_lm(lm) -> None:
    """Drop the module and its layer list. `blocks` keeps the weights alive if left set.

    Returns None so callers write `lm = release_lm(lm)` and drop their own reference.
    Moving weights to CPU first would allocate a second copy, so refs are dropped in place.
    """
    if lm is None:
        return None
    blocks = getattr(lm, "blocks", None)
    model = getattr(lm, "model", None)
    lm.blocks = None
    lm.model = None
    del blocks, model
    gc.collect()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
    return None


def spec_for(short: str) -> dict:
    return MODELS[short]


def recipient_dtype(short: str):
    """SmolLM2 is edited and evaluated in fp32. q15 stays fp16.

    fp16 VAL FULL writes were finite but ||ΔW||/||W|| reached ~14 at the first
    edit layer and preservation fell to 0/200. fp32 keeps the Woodbury update
    and the forward in a dtype that can represent that add. Donor loads stay
    fp16, so the q15 recipient path is unchanged.
    """
    if short == "smol":
        return torch.float32
    return torch.float16


def load_lm(short: str, batch_size: int, dtype=None) -> LM:
    if dtype is None:
        dtype = torch.float16
    spec = spec_for(short)
    print(f"load {short} {spec['name']} @ {spec['revision']} dtype={str(dtype).replace('torch.', '')}", flush=True)
    return LM(
        spec["name"],
        short,
        sink_mode="eot_bos",
        device="mps" if torch.backends.mps.is_available() else "cpu",
        dtype=dtype,
        revision=spec["revision"],
        local_files_only=False,
        batch_size=batch_size,
    )


def _finite_max_abs(t: torch.Tensor):
    finite = torch.isfinite(t)
    if not bool(finite.any()):
        return None
    return float(t[finite].abs().max().item())


def tensor_health(t: torch.Tensor) -> dict:
    x = t.detach()
    return {
        "dtype": str(x.dtype).replace("torch.", ""),
        "shape": list(x.shape),
        "n_nonfinite": int((~torch.isfinite(x)).sum().item()),
        "n_inf": int(torch.isinf(x).sum().item()),
        "n_nan": int(torch.isnan(x).sum().item()),
        "max_abs_finite": _finite_max_abs(x.float().cpu() if x.device.type != "cpu" else x.float()),
    }


def delta_health(w_param: torch.Tensor, dW: torch.Tensor) -> dict:
    """fp32 ΔW versus the same tensor cast into the weight dtype (the add's cast)."""
    d32 = dW.detach().float().cpu()
    w32 = w_param.detach().float().cpu()
    stored = dW.detach().to(dtype=w_param.dtype).float().cpu()
    d_finite = bool(torch.isfinite(d32).all())
    w_finite = bool(torch.isfinite(w32).all())
    rel = None
    if d_finite and w_finite:
        rel = float((d32.norm() / (w32.norm() + 1e-12)).item())
    return {
        "max_abs_dW_fp32": _finite_max_abs(d32),
        "dW_fp32_n_nonfinite": int((~torch.isfinite(d32)).sum().item()),
        "dW_stored_n_nonfinite": int((~torch.isfinite(stored)).sum().item()),
        "max_abs_dW_stored_finite": _finite_max_abs(stored),
        "rel_fro_dW_over_W": rel,
        "max_abs_W": _finite_max_abs(w32),
        "weight_dtype": str(w_param.dtype).replace("torch.", ""),
    }


@torch.inference_mode()
def probe_residuals(lm: LM, prompts: list[Prompt]) -> list[dict]:
    """Max-abs residual per hidden state, valid tokens only. Index 0 is the embedding."""
    enc = lm.tok([lm.full_text(p.text) for p in prompts], padding=True, return_tensors="pt")
    enc = lm._to_device(enc)
    out = lm.model.model(**enc, output_hidden_states=True, use_cache=False)
    mask = enc["attention_mask"].bool().unsqueeze(-1)
    rows = []
    for li, h in enumerate(out.hidden_states):
        valid = mask.expand_as(h)
        bad = ~torch.isfinite(h) & valid
        rows.append(
            {
                "hidden_index": li,
                "max_abs_finite": _finite_max_abs(h[valid].float().cpu()) if bool((torch.isfinite(h) & valid).any()) else None,
                "n_nonfinite": int(bad.sum().item()),
                "n_inf": int((torch.isinf(h) & valid).sum().item()),
                "n_nan": int((torch.isnan(h) & valid).sum().item()),
            }
        )
    return rows


def bare_prompt(p: Prompt) -> Prompt:
    return Prompt(before=" ", subject=p.subject, after="", answer=p.answer, rel=p.rel, case_id=p.case_id)


def assert_bare_off_sink(lm: LM, prompts: list[Prompt]) -> None:
    for p in prompts[: min(32, len(prompts))]:
        bp = bare_prompt(p)
        enc = lm.tok(lm.full_text(bp.text), add_special_tokens=True, return_offsets_mapping=True, return_tensors="pt")
        off = enc["offset_mapping"][0]
        _st, en = lm.subject_span(bp, off)
        if en < 1:
            raise AssertionError(f"bare subject last token at position {en} for {bp.subject!r}")
        if bp.after:
            raise AssertionError("bare after is not empty")
        if bp.before.strip():
            raise AssertionError("bare before carries relation text")


def mcnemar_exact(a, b) -> dict:
    a = [bool(x) for x in a]
    b = [bool(x) for x in b]
    n01 = sum((not x) and y for x, y in zip(a, b))
    n10 = sum(x and (not y) for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return {"n01": n01, "n10": n10, "n_discordant": 0, "p": 1.0}
    k = min(n01, n10)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"n01": n01, "n10": n10, "n_discordant": n, "p": float(min(1.0, p))}


def rand_dir_targets(current: torch.Tensor, full: torch.Tensor, seed: int = RAND_DIR_SEED) -> torch.Tensor:
    """Recipient state plus an isotropic per-fact, per-layer FULL-gap norm.

    Copied from Codex `qc/i34_adversarial.py` (read-only). Last dim is hidden;
    every other index is an independent fact×layer unit.
    """
    if current.shape != full.shape:
        raise ValueError(f"current/FULL shapes differ: {current.shape}, {full.shape}")
    gap = full.float() - current.float()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    direction = torch.randn(gap.shape, generator=gen, dtype=torch.float32)
    flat_gap, flat_dir = gap.reshape(-1, gap.shape[-1]), direction.reshape(-1, gap.shape[-1])
    norms = torch.linalg.vector_norm(flat_gap, dim=-1, keepdim=True)
    unit = flat_dir / torch.linalg.vector_norm(flat_dir, dim=-1, keepdim=True).clamp_min(1e-12)
    return (current.float() + (unit * norms).reshape_as(gap)).to(current.dtype)


def wrong_subject_source_indices(subjects: list[str], relations: list[str], seed: int = WRONG_SUBJ_SEED) -> np.ndarray:
    """Within-relation derangement, preserving the relation while changing subject.

    Copied from Codex `qc/i34_adversarial.py` (read-only). No fixed points.
    """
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
    """Both models fail their own gold answer; retain only recipient-wrong cases.

    Copied from Codex `qc/i34_adversarial.py` (read-only).
    """
    a, b = np.asarray(donor_correct, dtype=bool), np.asarray(recipient_correct, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("donor/recipient correctness shapes differ")
    return ~(a | b)


def extra_donor_pool(prompts, band_ids, extra_ids, blocked_subjects) -> list[int]:
    """Donor facts whose subjects are disjoint from all VAL and TEST subjects."""
    blocked = set(blocked_subjects)
    out = []
    seen = set()
    for i in list(band_ids) + list(extra_ids):
        idx = int(i)
        if idx in seen:
            continue
        if prompts[idx].subject in blocked:
            continue
        seen.add(idx)
        out.append(idx)
    return out


def extra_facts_for_derange(prompts, test_batches, band_ids, blocked_subjects) -> list[int]:
    """Same-relation extras for TEST-batch singletons the disjoint band cannot fill.

    Candidates must have subjects disjoint from every VAL and TEST subject, not
    only from the current batch.
    """
    blocked = set(blocked_subjects)
    band = {int(i) for i in band_ids}
    extra_pool_band = extra_donor_pool(prompts, band, [], blocked)
    by_rel = defaultdict(list)
    for i, p in enumerate(prompts):
        by_rel[p.rel].append(i)
    extras = []
    used = set()
    rng = random.Random(WRONG_SUBJ_SEED + 17)
    for batch in test_batches:
        have = defaultdict(list)
        for idx in batch:
            have[prompts[idx].rel].append(int(idx))
        for rel, group in have.items():
            n_in_batch = len(group)
            if n_in_batch >= 2:
                continue
            band_cands = [j for j in extra_pool_band if prompts[j].rel == rel and j not in group]
            if n_in_batch + len(band_cands) >= 2:
                continue
            pool = [
                j
                for j in by_rel[rel]
                if j not in band
                and j not in used
                and prompts[j].subject not in blocked
            ]
            if not pool:
                raise RuntimeError(f"no extra {rel} fact disjoint from VAL/TEST for WRONG-SUBJ-DONOR")
            rng.shuffle(pool)
            pick = pool[0]
            extras.append(pick)
            used.add(pick)
    assert_extra_subjects_disjoint(prompts, extras, blocked, "extracted extras")
    return extras


def extra_records(prompts, ids) -> list[dict]:
    rows = []
    for i in ids:
        p = prompts[int(i)]
        row = {"id": int(i), "subject": p.subject, "rel": p.rel}
        if getattr(p, "case_id", None) is not None:
            row["case_id"] = int(p.case_id)
        rows.append(row)
    return rows


def assert_extra_subjects_disjoint(prompts, ids, blocked_subjects, name: str) -> None:
    blocked = set(blocked_subjects)
    leaked = [int(i) for i in ids if prompts[int(i)].subject in blocked]
    if leaked:
        sample = leaked[:5]
        raise AssertionError(
            f"{name} includes {len(leaked)} facts whose subjects sit in VAL or TEST, e.g. {sample}"
        )


def wrong_subject_sources_for_batch(
    prompts, batch_ids, extra_pool_ids, seed: int = WRONG_SUBJ_SEED, blocked_subjects=None
) -> dict:
    """Derange a TEST batch with Codex's function. Singleton relations borrow extras.

    `extra_pool_ids` must already have donor full-prompt states. Extra donor
    subjects must be disjoint from all VAL and TEST subjects when
    `blocked_subjects` is set. Returns source fact ids aligned with `batch_ids`,
    plus the extras that were folded in so every relation had at least two facts.
    """
    ids = [int(i) for i in batch_ids]
    blocked = set(blocked_subjects or [])
    have = defaultdict(list)
    for i in ids:
        have[prompts[i].rel].append(i)
    used_subj = {prompts[i].subject for i in ids}
    used_ids = set(ids)
    pool_by_rel = defaultdict(list)
    for j in extra_pool_ids:
        idx = int(j)
        if prompts[idx].subject in blocked:
            continue
        pool_by_rel[prompts[idx].rel].append(idx)
    extras = []
    for rel, group in have.items():
        n_rel = len(group)
        if n_rel >= 2:
            continue
        for j in pool_by_rel[rel]:
            if j in used_ids or prompts[j].subject in used_subj:
                continue
            extras.append(j)
            used_ids.add(j)
            used_subj.add(prompts[j].subject)
            n_rel += 1
            if n_rel >= 2:
                break
        if n_rel < 2:
            raise ValueError(f"relation {rel!r} has fewer than two facts after extras; cannot derange")
    assert_extra_subjects_disjoint(prompts, extras, blocked, "WRONG-SUBJ extras")
    all_ids = ids + extras
    src_pos = wrong_subject_source_indices(
        [prompts[i].subject for i in all_ids],
        [prompts[i].rel for i in all_ids],
        seed=seed,
    )
    sources = [all_ids[int(src_pos[k])] for k in range(len(ids))]
    for dst, src in zip(ids, sources):
        if prompts[dst].rel != prompts[src].rel:
            raise AssertionError("wrong-subject source changed relation")
        if prompts[dst].subject == prompts[src].subject:
            raise AssertionError("wrong-subject source kept the same subject")
    extra_sources = [s for s in sources if s not in set(ids)]
    assert_extra_subjects_disjoint(prompts, extra_sources, blocked, "WRONG-SUBJ extra sources")
    return {
        "source_ids": sources,
        "extra_ids": extras,
        "extra_records": extra_records(prompts, extras),
        "derange_ids": all_ids,
        "derange_src_pos": src_pos.tolist(),
    }


def pick_facts(prompts, pool, ranks, n, seed, exclude_subjects, n_absent=35):
    rng = random.Random(seed)
    used = set(exclude_subjects)

    def take(candidates, k):
        rng.shuffle(candidates)
        out = []
        for i in candidates:
            subj = prompts[i].subject
            if subj in used:
                continue
            out.append(i)
            used.add(subj)
            if len(out) >= k:
                break
        return out

    dark = [i for i in pool if int(ranks[i]) <= 10]
    absent = [i for i in pool if int(ranks[i]) > 10]
    n_abs = min(n_absent, n, len(absent))
    chosen = take(absent, n_abs)
    chosen += take(dark, n - len(chosen))
    if len(chosen) < n:
        chosen += take(list(pool), n - len(chosen))
    rng.shuffle(chosen)
    return chosen[:n], used


def rate(hits) -> dict:
    hits = [bool(x) for x in hits]
    stats = boot_ci(hits, seed=SEED, n_boot=2000) if hits else [0.0, 0.0, 0.0]
    return {"n": len(hits), "k": int(sum(hits)), "rate": stats[0], "boot_low": stats[1], "boot_high": stats[2], "hits": [int(x) for x in hits]}


def transfer_side_prompts(B, prompts, idx):
    para_texts, para_tgts = [], []
    for i in idx:
        p = prompts[i]
        for pt in p.paraphrases:
            if p.subject in pt:
                aid = B.answer_id_text(pt, p.answer)
                if aid >= 0:
                    para_texts.append(pt)
                    para_tgts.append(aid)
    nb_cand_t, nb_cand_a = [], []
    for i in idx:
        p = prompts[i]
        for nt in p.neighbors[:3]:
            aid = B.answer_id_text(nt, p.answer)
            if aid >= 0:
                nb_cand_t.append(nt)
                nb_cand_a.append(aid)
    if nb_cand_t:
        base = B.eval_texts_top1(nb_cand_t, np.array(nb_cand_a, dtype=np.int64))
        nb_texts = [t for t, ok in zip(nb_cand_t, base) if ok][:200]
        nb_tgts = [a for a, ok in zip(nb_cand_a, base) if ok][:200]
    else:
        nb_texts, nb_tgts = [], []
    return para_texts, para_tgts, nb_texts, nb_tgts


def eval_arm(B, prompts, idx, ans_B, ranks_B, preserve_idx, all_prompts, para_texts, para_tgts, nb_texts, nb_tgts):
    tr_prompts = [prompts[i] for i in idx]
    tr_tgt = np.array([ans_B[i] for i in idx], dtype=np.int64)
    ht = B.eval_texts_top1([p.text for p in tr_prompts], tr_tgt)
    dark = np.array([ranks_B[i] <= 10 for i in idx])
    rel_top = {
        rel: Counter(p.answer for p in all_prompts if p.rel == rel).most_common(1)[0][0]
        for rel in {prompts[i].rel for i in idx}
    }
    nonprior = np.array([prompts[i].answer != rel_top[prompts[i].rel] for i in idx])
    hpa = B.eval_texts_top1(para_texts, np.array(para_tgts, dtype=np.int64)) if para_texts else np.zeros(0, dtype=bool)
    hnb = B.eval_texts_top1(nb_texts, np.array(nb_tgts, dtype=np.int64)) if nb_texts else np.zeros(0, dtype=bool)
    pr_prompts = [prompts[i] for i in preserve_idx]
    pr_tgt = np.array([ans_B[i] for i in preserve_idx], dtype=np.int64)
    hp = B.eval_texts_top1([p.text for p in pr_prompts], pr_tgt) if preserve_idx else np.zeros(0, dtype=bool)
    before_mask = np.array([bool(prompts[i].before.strip()) for i in idx])
    return {
        "overall": rate(ht),
        "dark": rate(ht[dark]) if dark.any() else rate([]),
        "absent": rate(ht[~dark]) if (~dark).any() else rate([]),
        "nonprior": rate(ht[nonprior]) if nonprior.any() else rate([]),
        "paraphrase": rate(hpa),
        "neighbourhood": rate(hnb),
        "preservation": rate(hp),
        "before_nonempty": rate(ht[before_mask]) if before_mask.any() else rate([]),
        "before_empty": rate(ht[~before_mask]) if (~before_mask).any() else rate([]),
        "n_dark": int(dark.sum()),
        "n_absent": int((~dark).sum()),
        "n_nonprior": int(nonprior.sum()),
        "n_before_nonempty": int(before_mask.sum()),
        "hits": ht.astype(int).tolist(),
        "ids": list(idx),
        "case_ids": [int(prompts[i].case_id) for i in idx],
        "subjects": [prompts[i].subject for i in idx],
        "dark_mask": dark.astype(int).tolist(),
        "before_mask": before_mask.astype(int).tolist(),
    }


def stack_H(H_map, indices):
    return torch.stack([H_map[i] for i in indices], dim=0)


def build_targets(arm, lp, maps, H_A_t_full, H_A_t_bare, H_B_t_bare):
    if arm == "FULL":
        return {lb: maps["full"][lb].map_full(H_A_t_full[:, la]) for la, lb in lp}
    if arm == "SHUF":
        return {lb: maps["shuf"][lb].map_full(H_A_t_full[:, la]) for la, lb in lp}
    if arm == "BARE-D":
        return {lb: maps["bare"][lb].map_full(H_A_t_bare[:, la]) for la, lb in lp}
    if arm == "BARE-D-FULLMAP":
        return {lb: maps["full"][lb].map_full(H_A_t_bare[:, la]) for la, lb in lp}
    if arm == "SELF-BARE":
        return {lb: H_B_t_bare[:, lb].float() for _la, lb in lp}
    raise KeyError(arm)


def select_lambda(sweep: dict) -> float:
    """Pre-registered: argmax VAL FULL overall rate; ties prefer 5.0 then larger λ."""
    best = None
    for lam, row in sweep.items():
        lam_f = float(lam)
        rate = row["overall"]["rate"]
        cand = (rate, 1 if abs(lam_f - 5.0) < 1e-12 else 0, lam_f)
        if best is None or cand > best[0]:
            best = (cand, lam_f)
    return float(best[1])


def identity_reading(full, shuf, bare, selfb, preservation_before=None, preservation_after=None) -> dict:
    def g(block):
        return float(block["overall"]["rate"])

    def gd(block):
        return float(block["dark"]["rate"])

    f, s, b, sb = g(full), g(shuf), g(bare), g(selfb)
    d_fs = f - s
    mcn_shuf = mcnemar_exact(full["hits"], shuf["hits"])
    mcn_bare = mcnemar_exact(full["hits"], bare["hits"])
    mcn_self = mcnemar_exact(full["hits"], selfb["hits"])
    mcn_abs = mcnemar_exact(
        [h for h, m in zip(full["hits"], full["dark_mask"]) if not m],
        [h for h, m in zip(shuf["hits"], shuf["dark_mask"]) if not m],
    )
    payload = {
        "FULL": f,
        "SHUF": s,
        "BARE-D": b,
        "SELF-BARE": sb,
        "FULL_minus_SHUF": d_fs,
        "FULL_minus_BARE-D": f - b,
        "FULL_minus_SELF-BARE": f - sb,
        "mcnemar_FULL_vs_SHUF": mcn_shuf,
        "mcnemar_FULL_vs_BARE-D": mcn_bare,
        "mcnemar_FULL_vs_SELF-BARE": mcn_self,
        "mcnemar_FULL_vs_SHUF_absent": mcn_abs,
        "thresholds": {
            "no_replication_pp": 0.10,
            "knowledge_pp": 0.10,
            "identity_frac": 0.80,
            "preservation_bar": PRESERVE_BAR,
        },
        "preservation_before": preservation_before,
        "preservation_after": preservation_after,
    }
    if not edit_preserves_recipient(preservation_before, preservation_after):
        payload["label"] = "collapsed"
        payload["reason"] = (
            "The edit collapsed the recipient: FULL preservation fell below 80% "
            "after a pre-edit rate at or above 80% (the I4b preservation bar). "
            "The reported label is collapsed."
        )
        return payload
    if d_fs < 0.10 or mcn_shuf["p"] >= 0.05:
        payload["label"] = "no_replication"
        payload["reason"] = "FULL − SHUF < 10 pp or McNemar p ≥ 0.05."
        return payload
    boot_bare = full.get("boot_FULL_minus_BARE-D") or {}
    boot_self = full.get("boot_FULL_minus_SELF-BARE") or {}
    knowledge = (
        (f - b) >= 0.10
        and (f - sb) >= 0.10
        and (boot_bare.get("low") is not None and boot_bare["low"] > 0)
        and (boot_self.get("low") is not None and boot_self["low"] > 0)
        and mcn_abs["p"] < 0.05
    )
    if knowledge:
        payload["label"] = "knowledge_beyond_identity"
        payload["reason"] = "FULL beats BARE-D and SELF-BARE by ≥ 10 pp with bootstrap lower bound > 0, and beats SHUF on absent facts."
        return payload
    gain = d_fs
    ident = False
    if gain > 0:
        ident = ((b - s) >= 0.8 * gain and (gd(bare) - gd(shuf)) >= 0.8 * (gd(full) - gd(shuf))) or (
            (sb - s) >= 0.8 * gain and (gd(selfb) - gd(shuf)) >= 0.8 * (gd(full) - gd(shuf))
        )
    if ident:
        payload["label"] = "identity_explains"
        payload["reason"] = "BARE-D or SELF-BARE reaches ≥ 80% of FULL's gain over SHUF overall and on dark memories."
        return payload
    payload["label"] = "inconclusive"
    payload["reason"] = "None of the pre-registered readings fired."
    return payload


def stratified_diff_bootstrap(hits_a, hits_b, batch_ids, n_boot=1000, seed=SEED + 99):
    hits_a = np.asarray(hits_a, dtype=np.float64)
    hits_b = np.asarray(hits_b, dtype=np.float64)
    batch_ids = np.asarray(batch_ids)
    groups = {int(g): np.where(batch_ids == g)[0] for g in sorted(set(batch_ids.tolist()))}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = []
        for g, rows in groups.items():
            draw = rng.choice(rows, size=len(rows), replace=True)
            idx.extend(draw.tolist())
        idx = np.array(idx)
        diffs.append(float(hits_a[idx].mean() - hits_b[idx].mean()))
    arr = np.asarray(diffs)
    return {"n": int(arr.size), "low": float(np.percentile(arr, 2.5)), "high": float(np.percentile(arr, 97.5)), "mean": float(arr.mean())}


def write_results(path: Path, results: dict, report_path: Path | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(json_safe(results), indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_report(results), encoding="utf-8")
        (path.parent / "summary.md").write_text(render_report(results), encoding="utf-8")


def render_report(results: dict) -> str:
    lines = [
        f"**{results.get('agent_status', 'RUNNING')}**",
        "",
        "# I4: Does Plato's Imprint transfer knowledge, or only entity identity?",
        "",
        "**Owner:** Grok (producer) · **QC:** Codex (I3/I4-QC, combined) · **PM:** Claude",
        "**Branch:** `interp/i3-identity`",
        f"**Status:** {results.get('agent_status')}",
        "",
        "## Reading",
        "",
    ]
    readings = results.get("readings") or {}
    if not readings:
        lines.append("Run still in progress.")
        lines.append("")
    for name, row in readings.items():
        lines.append(f"**{name}:** `{row.get('label')}`. {row.get('reason', '')}")
        lines.append("")
    lines.append("## Protocol")
    lines.append("")
    proto = results.get("protocol") or {}
    lines.append(json.dumps(proto, indent=2))
    lines.append("")
    if results.get("counterfact_sha256"):
        lines.append(f"CounterFact sha256: `{results['counterfact_sha256']}` ({results.get('n_prompts')} single-token-answer prompts).")
        lines.append("")
    if results.get("faithfulness"):
        lines.append("## Faithfulness")
        lines.append("")
        lines.append(json.dumps(results["faithfulness"], indent=2))
        lines.append("")
    for name, block in (results.get("directions") or {}).items():
        lines.append(f"## {name}")
        lines.append("")
        if "lambda_selected" in block:
            lines.append(f"λ selected on VAL FULL: **{block['lambda_selected']}**. Sweep: {json.dumps(block.get('val_lambda_sweep_rates'))}.")
            lines.append("")
        pooled = block.get("test_pooled") or {}
        if pooled:
            lines.append("| arm | overall | dark | absent | non-prior | paraphrase | neighbourhood | preservation |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for arm in ARMS:
                row = pooled.get(arm) or {}
                def _fmt(key):
                    r = row.get(key) or {}
                    if not r:
                        return "—"
                    return f"{r.get('k')}/{r.get('n')}={r.get('rate', 0):.4f}"
                lines.append(
                    f"| {arm} | {_fmt('overall')} | {_fmt('dark')} | {_fmt('absent')} | {_fmt('nonprior')} | "
                    f"{_fmt('paraphrase')} | {_fmt('neighbourhood')} | {_fmt('preservation')} |"
                )
            lines.append("")
        if block.get("mcnemar"):
            lines.append("McNemar FULL vs others: " + json.dumps(block["mcnemar"]))
            lines.append("")
        if block.get("bootstrap"):
            lines.append("Paired bootstrap: " + json.dumps(block["bootstrap"]))
            lines.append("")
        if block.get("online"):
            lines.append("Online patching (reference): " + json.dumps(block["online"]))
            lines.append("")
    lines.append("## Limitations")
    lines.append("")
    for item in results.get("limitations") or []:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append("- `interp/vendor_imprint/**` (commit 26f53a1, MIT)")
    lines.append("- `interp/run_i4.py`, `interp/test_i4.py`")
    lines.append("- `results/i4/results.json`")
    lines.append("- `results/i4/summary.md`")
    lines.append("")
    return "\n".join(lines) + "\n"


def recall_path(cache_dir: Path, short: str) -> Path:
    return cache_dir / f"{short}_recall.npz"


def save_recall(path: Path, ok, ranks, ans) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ok=np.asarray(ok), ranks=np.asarray(ranks), ans=np.asarray(ans))


def load_recall(path: Path):
    data = np.load(path)
    payload = data["ok"].astype(bool), data["ranks"].astype(np.int32), data["ans"].astype(np.int64)
    data.close()
    return payload


def extract_needed(lm: LM, prompts, indices, bare: bool):
    if bare:
        bares = [bare_prompt(p) for p in prompts]
        H, ntoks = lm.extract_subset(bares, indices)
        return H, ntoks
    return lm.extract_subset(prompts, indices)


def _subjects(prompts, indices) -> list[str]:
    return [prompts[i].subject for i in indices]


def _split_ids(prompts, indices) -> dict:
    return {
        "ids": [int(i) for i in indices],
        "subjects": _subjects(prompts, indices),
        "case_ids": [int(prompts[i].case_id) for i in indices],
    }


def pool_remaining(prompts, pool, ranks, exclude_subjects) -> dict:
    """Records and subjects still eligible in the transfer pool."""
    dark_subj, absent_subj = set(), set()
    dark_n = absent_n = 0
    excluded = set(exclude_subjects)
    for i in pool:
        subj = prompts[i].subject
        if subj in excluded:
            continue
        if int(ranks[i]) <= 10:
            dark_n += 1
            dark_subj.add(subj)
        else:
            absent_n += 1
            absent_subj.add(subj)
    return {
        "dark_records": dark_n,
        "absent_records": absent_n,
        "dark_subjects": len(dark_subj),
        "absent_subjects": len(absent_subj),
    }


def one_record_per_subject(prompts, indices, seed: int) -> list[int]:
    """Keep one both-known record per subject. Record choice is seeded; subject order is sorted."""
    grouped = defaultdict(list)
    for i in indices:
        grouped[prompts[i].subject].append(int(i))
    rng = random.Random(seed)
    chosen = []
    for subj in sorted(grouped):
        recs = list(grouped[subj])
        rng.shuffle(recs)
        chosen.append(recs[0])
    return chosen


def assert_unique_subjects(name: str, subjects) -> None:
    seq = list(subjects)
    if len(seq) != len(set(seq)):
        dup = [s for s, c in Counter(seq).items() if c > 1]
        raise AssertionError(f"{name} repeats {len(dup)} subjects, e.g. {dup[:3]}")


def assert_subject_disjoint(named_sets) -> None:
    materialized = []
    for name, subjects in named_sets:
        assert_unique_subjects(name, subjects)
        materialized.append((name, set(subjects)))
    for i in range(len(materialized)):
        for j in range(i + 1, len(materialized)):
            inter = materialized[i][1] & materialized[j][1]
            if inter:
                sample = sorted(inter)[:3]
                raise AssertionError(
                    f"{materialized[i][0]} ∩ {materialized[j][0]} has {len(inter)} subjects, e.g. {sample}"
                )


PRESERVE_BAR = 0.80


def edit_preserves_recipient(before_rate, after_rate) -> bool:
    """I4b bar: a recipient that started at ≥ 80% preservation must stay there."""
    if before_rate is None or after_rate is None:
        return True
    return not (before_rate >= PRESERVE_BAR and after_rate < PRESERVE_BAR)


def _direction_split(prompts, ok_A, ok_B, ranks_B, n_val, n_test, n_preserve, n_fit, n_bg, test_seeds):
    """VAL/TEST stay on the I4 seeds. Fit, preservation and background are one record per subject.

    Background is the leading slice of fit (upstream), so it is not subject-disjoint from fit.
    """
    both = np.where(ok_A & ok_B)[0].tolist()
    cand = np.where(ok_A & (~ok_B))[0].tolist()
    remaining = []
    val_idx, used = pick_facts(prompts, cand, ranks_B, n_val, VAL_SEED, set())
    remaining.append({"after": "val", "seed": VAL_SEED, **pool_remaining(prompts, cand, ranks_B, used)})
    test_batches = []
    for bi, seed in enumerate(test_seeds):
        idx, extra = pick_facts(prompts, cand, ranks_B, n_test, seed, used)
        used |= extra
        test_batches.append(idx)
        remaining.append({"after": f"test_{bi}", "seed": int(seed), **pool_remaining(prompts, cand, ranks_B, used)})
    test_subjects = {prompts[i].subject for batch in test_batches for i in batch}
    val_subjects = {prompts[i].subject for i in val_idx}
    blocked = val_subjects | test_subjects
    both_keep = [i for i in both if prompts[i].subject not in blocked]
    deduped = one_record_per_subject(prompts, both_keep, SEED)
    rng = random.Random(SEED)
    rng.shuffle(deduped)
    preserve_idx = deduped[:n_preserve]
    train_idx = deduped[n_preserve : n_preserve + n_fit]
    bg_idx = train_idx[: min(n_bg, len(train_idx))]

    named = [("val", _subjects(prompts, val_idx))]
    named.extend((f"test_{i}", _subjects(prompts, batch)) for i, batch in enumerate(test_batches))
    named.append(("fit", _subjects(prompts, train_idx)))
    named.append(("preservation", _subjects(prompts, preserve_idx)))
    assert_subject_disjoint(named)
    bg_ids = {int(i) for i in bg_idx}
    fit_ids = {int(i) for i in train_idx}
    if not bg_ids <= fit_ids:
        raise AssertionError("background record ids are not a subset of fit")
    assert_subject_disjoint(
        [("background", _subjects(prompts, bg_idx))]
        + [("val", _subjects(prompts, val_idx))]
        + [(f"test_{i}", _subjects(prompts, batch)) for i, batch in enumerate(test_batches)]
        + [("preservation", _subjects(prompts, preserve_idx))]
    )
    claims = [
        "val, each test batch, fit, and preservation are pairwise subject-disjoint",
        "val, each test batch, fit, and preservation each contain one record per subject",
        "background record ids are a subset of fit record ids (same subjects; not a disjoint split)",
        "background is subject-disjoint from val, from each test batch, and from preservation",
    ]
    record = {
        "val": _split_ids(prompts, val_idx),
        "test": [
            {**_split_ids(prompts, batch), "seed": int(seed), "n_dark": int(sum(int(ranks_B[i]) <= 10 for i in batch)), "n_absent": int(sum(int(ranks_B[i]) > 10 for i in batch))}
            for seed, batch in zip(test_seeds, test_batches)
        ],
        "fit": _split_ids(prompts, train_idx),
        "preservation": _split_ids(prompts, preserve_idx),
        "background": _split_ids(prompts, bg_idx),
        "background_is_subset_of_fit": True,
        "background_note": "Background is the leading slice of fit, as in the upstream edit. It shares subjects with fit by construction.",
        "one_record_per_subject": True,
        "n_both_records": len(both),
        "n_both_records_after_val_test_block": len(both_keep),
        "n_both_subjects_after_block": len(deduped),
        "n_fit_requested": int(n_fit),
        "n_preserve_requested": int(n_preserve),
        "n_bg_requested": int(n_bg),
        "remaining_transfer_pool": remaining,
        "assertions": claims,
    }
    return {
        "val_idx": val_idx,
        "test_batches": test_batches,
        "preserve_idx": preserve_idx,
        "train_idx": train_idx,
        "bg_idx": bg_idx,
        "both": both,
        "cand": cand,
        "record": record,
    }


def run_diagnose_val(args) -> None:
    """fp16 q15→smol, VAL FULL at the λ grid. No TEST scores. Does not touch results.json."""
    out_dir = args.out_dir or (ROOT / "results" / "i4")
    cache_dir = args.cache_dir or (out_dir / "cache")
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    t_q15 = load_tokenizer(spec_for("q15"))
    t_smol = load_tokenizer(spec_for("smol"))
    print("load CounterFact", args.cf_path, flush=True)
    prompts = load_cf_prompts(args.cf_path, [t_q15, t_smol])
    ok_q, ranks_q, ans_q = load_recall(recall_path(cache_dir, "q15"))
    ok_s, ranks_s, ans_s = load_recall(recall_path(cache_dir, "smol"))
    split = _direction_split(
        prompts, ok_q, ok_s, ranks_s, N_VAL, N_TEST, N_PRESERVE, N_FIT, N_BG, TEST_SEEDS
    )
    val_idx = split["val_idx"]
    test_batches = split["test_batches"]
    preserve_idx = split["preserve_idx"]
    train_idx = split["train_idx"]
    bg_idx = split["bg_idx"]
    both = split["both"]
    cand = split["cand"]
    if len(train_idx) < 2 or len(preserve_idx) < 5:
        raise RuntimeError(f"diagnose split too small train={len(train_idx)} preserve={len(preserve_idx)}")
    # TEST indices exist only so the subject split matches I4. They are not scored.
    need = sorted(set(train_idx + preserve_idx + val_idx))
    print(
        f"diagnose split val={len(val_idx)} train={len(train_idx)} bg={len(bg_idx)} "
        f"preserve={len(preserve_idx)} pool={len(cand)} both={len(both)} "
        f"test_batches_unscored={ [len(b) for b in test_batches] }",
        flush=True,
    )
    lm_A = load_lm("q15", args.batch_size, dtype=torch.float16)
    try:
        H_A_full, _ = extract_needed(lm_A, prompts, need, bare=False)
        n_layers_A = lm_A.n_layers
    finally:
        lm_A = release_lm(lm_A)
    idx_map = {item: k for k, item in enumerate(need)}
    H_A_full_map = {i: H_A_full[idx_map[i]] for i in need}
    del H_A_full

    lm_B = load_lm("smol", args.batch_size, dtype=torch.float16)
    payload = {
        "task": "I4b-diagnose",
        "direction": "q15_to_smol",
        "dtype": "fp16",
        "device": str(lm_B.device),
        "scored": "VAL FULL only",
        "test_scored": False,
    }
    try:
        H_B_full, _ = extract_needed(lm_B, prompts, need, bare=False)
        H_B_full_map = {i: H_B_full[idx_map[i]] for i in need}
        lp = paired_layers(n_layers_A, lm_B.n_layers, FRAC_LO, FRAC_HI)
        edit_layers = [lb for _, lb in lp]
        H_A_tr = stack_H(H_A_full_map, train_idx)
        H_B_tr = stack_H(H_B_full_map, train_idx)
        full_map = {
            lb: WhitenedProcrustesMap(H_A_tr[:, la], H_B_tr[:, lb], rank=None, alpha=ALPHA, gamma_frac=GAMMA)
            for la, lb in lp
        }
        print(f"diagnose extract bg keys n={len(bg_idx)} layers={edit_layers}", flush=True)
        K_bg = lm_B.extract_mlp_keys([prompts[i] for i in bg_idx], edit_layers)
        stored = []
        for la, lb in lp:
            stored.append({"layer": int(lb), "H_B_train": tensor_health(H_B_tr[:, lb]), "K_bg": tensor_health(K_bg[lb])})
        probe_prompts = [prompts[i] for i in preserve_idx[:5]]
        before = probe_residuals(lm_B, probe_prompts)
        print(
            "diagnose pre-edit residual max-abs "
            + " ".join(f"{r['hidden_index']}:{r['max_abs_finite']}/nf={r['n_nonfinite']}" for r in before),
            flush=True,
        )
        pr_tgt = np.array([ans_s[i] for i in preserve_idx], dtype=np.int64)
        base_pres = lm_B.eval_texts_top1([prompts[i].text for i in preserve_idx], pr_tgt)
        sweeps = []
        for lam in LAMBDAS:
            layer_rows = []

            def on_delta(layer, phase, w_param, dW, rows=layer_rows):
                if phase == "pre":
                    row = {"layer": int(layer), **delta_health(w_param, dW)}
                    rows.append(row)
                    print(
                        f"  λ={lam} L{layer} max|ΔW|fp32={row['max_abs_dW_fp32']} "
                        f"stored_nonfinite={row['dW_stored_n_nonfinite']} "
                        f"||ΔW||/||W||={row['rel_fro_dW_over_W']}",
                        flush=True,
                    )
                else:
                    rows[-1]["weight_after"] = tensor_health(w_param.data)

            H_tgt = {lb: full_map[lb].map_full(stack_H(H_A_full_map, val_idx)[:, la]) for la, lb in lp}
            saved = woodbury_consolidation_apply(
                lm_B,
                [prompts[i] for i in val_idx],
                H_tgt,
                K_bg,
                edit_layers,
                lam=lam,
                beta=BETA,
                on_delta=on_delta,
            )
            after = probe_residuals(lm_B, probe_prompts)
            edited_pres = lm_B.eval_texts_top1([prompts[i].text for i in preserve_idx], pr_tgt)
            restore_weights(lm_B, saved)
            sweeps.append(
                {
                    "lambda": lam,
                    "layers": layer_rows,
                    "residuals_after": after,
                    "preservation_k": int(edited_pres.sum()),
                    "preservation_n": int(edited_pres.size),
                }
            )
            print(
                f"diagnose λ={lam} preservation {int(edited_pres.sum())}/{int(edited_pres.size)} "
                f"post residual nonfinite={sum(r['n_nonfinite'] for r in after)}",
                flush=True,
            )
        payload.update(
            {
                "n_layers": lm_B.n_layers,
                "edit_layers": edit_layers,
                "model_dtype": str(lm_B.dtype).replace("torch.", ""),
                "stored_states": stored,
                "preservation_before_edit": {"k": int(base_pres.sum()), "n": int(base_pres.size)},
                "residuals_before": before,
                "lambda_grid": sweeps,
                "break": _diagnose_break(before, sweeps),
            }
        )
    finally:
        lm_B = release_lm(lm_B)
    path = out_dir / "diagnostics_fp16.json"
    path.write_text(json.dumps(json_safe(payload), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}", flush=True)
    print("BREAK " + json.dumps(payload.get("break")), flush=True)


def _diagnose_break(before, sweeps) -> dict:
    pre_bad = [r["hidden_index"] for r in before if r["n_nonfinite"]]
    notes = []
    if pre_bad:
        notes.append(f"pre-edit residuals already non-finite at hidden indices {pre_bad}")
    else:
        notes.append("pre-edit residuals on 5 preservation prompts are finite")
    first = None
    for sweep in sweeps:
        for row in sweep["layers"]:
            stored_bad = row.get("dW_stored_n_nonfinite", 0)
            after_bad = (row.get("weight_after") or {}).get("n_nonfinite", 0)
            fp32_bad = row.get("dW_fp32_n_nonfinite", 0)
            if stored_bad or after_bad or fp32_bad:
                first = {
                    "lambda": sweep["lambda"],
                    "layer": row["layer"],
                    "dW_fp32_n_nonfinite": fp32_bad,
                    "dW_stored_n_nonfinite": stored_bad,
                    "weight_after_n_nonfinite": after_bad,
                    "max_abs_dW_fp32": row.get("max_abs_dW_fp32"),
                    "rel_fro_dW_over_W": row.get("rel_fro_dW_over_W"),
                }
                break
        if first:
            break
    if first:
        notes.append(
            "first non-finite update at "
            f"λ={first['lambda']} layer {first['layer']}: "
            f"fp32 ΔW nonfinite={first['dW_fp32_n_nonfinite']}, "
            f"stored-dtype ΔW nonfinite={first['dW_stored_n_nonfinite']}, "
            f"weights after add nonfinite={first['weight_after_n_nonfinite']}"
        )
    else:
        notes.append("no inf/NaN in ΔW or edited weights on the VAL FULL grid")
    return {"first_nonfinite": first, "notes": notes}


def make_on_delta(layer_rows, K_bg):
    def on_delta(layer, phase, w_param, dW, rows=layer_rows):
        if phase == "post":
            rows[-1]["weight_after_n_nonfinite"] = int((~torch.isfinite(w_param.data)).sum().item())
            return
        row = {"layer": int(layer), **delta_health(w_param, dW)}
        Kb = K_bg[layer].detach().float().cpu()
        d32 = dW.detach().float().cpu()
        stored = dW.detach().to(dtype=w_param.dtype).float().cpu()
        base = Kb @ w_param.detach().float().cpu().T
        denom = float(base.norm().item()) + 1e-8
        row["bg_dW_fp32_over_Wk"] = float((Kb @ d32.T).norm().item()) / denom
        row["bg_dW_stored_over_Wk"] = float((Kb @ stored.T).norm().item()) / denom
        rows.append(row)
        print(
            f"    L{layer} max|ΔW|={row['max_abs_dW_fp32']} ||ΔW||/||W||={row['rel_fro_dW_over_W']} "
            f"stored_nonfinite={row['dW_stored_n_nonfinite']} bg_leak_fp32={row['bg_dW_fp32_over_Wk']:.4g} "
            f"bg_leak_stored={row['bg_dW_stored_over_Wk']:.4g}",
            flush=True,
        )

    return on_delta


def mem_mb() -> tuple[float, float, float]:
    rss = 0.0
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True)
        rss = int(out.strip() or "0") / 1024.0
    except Exception:
        rss = 0.0
    if torch.backends.mps.is_available():
        alloc = torch.mps.current_allocated_memory() / (1024**2)
        driver = torch.mps.driver_allocated_memory() / (1024**2)
    else:
        alloc = driver = 0.0
    return rss, alloc, driver


def mem_log(phase: str, extra: str = "") -> None:
    rss, alloc, driver = mem_mb()
    # On this Mac, MPS memory is mostly outside ps RSS. The sum is the budget.
    budget = rss + driver
    print(
        f"MEM {phase} rss_mb={rss:.0f} mps_alloc_mb={alloc:.0f} mps_driver_mb={driver:.0f} budget_mb={budget:.0f} {extra}",
        flush=True,
    )
    if budget > MEM_CAP_MB:
        raise MemoryError(f"memory budget {budget:.0f} MB at {phase} (cap {MEM_CAP_MB})")


def _np_dtype(dtype: torch.dtype):
    if dtype == torch.float16:
        return np.float16
    if dtype == torch.float32:
        return np.float32
    raise TypeError(f"band cache dtype {dtype} is not fp16 or fp32")


def _meta_dtype(dtype: torch.dtype) -> str:
    return "float16" if dtype == torch.float16 else "float32"


class ActStore:
    """Edit-band subject states as a memmap. Row order is `indices`.

    Storage matches the module dtype (fp16 for fp16 modules, fp32 for the
    SmolLM2 recipient) so the cached states are the ones extract_subset
    would have returned. Rows are read one layer at a time.
    """

    def __init__(self, mm, indices, layers, d_model):
        self.mm = mm
        self.indices = [int(i) for i in indices]
        self.row_of = {idx: row for row, idx in enumerate(self.indices)}
        self.layers = [int(layer) for layer in layers]
        self.slot = {layer: j for j, layer in enumerate(self.layers)}
        self.d_model = int(d_model)

    @classmethod
    def open(cls, path: Path, meta: dict) -> "ActStore":
        shape = tuple(meta["shape"])
        dtype = np.float16 if meta.get("dtype", "float16") == "float16" else np.float32
        mm = np.memmap(path, dtype=dtype, mode="r", shape=shape)
        return cls(mm, meta["indices"], meta["layers"], meta["d_model"])

    def close(self) -> None:
        mm = self.mm
        self.mm = None
        del mm

    def layer(self, fact_ids, layer: int) -> torch.Tensor:
        rows = [self.row_of[int(i)] for i in fact_ids]
        slot = self.slot[int(layer)]
        arr = np.asarray(self.mm[rows, slot, :], dtype=np.float32)
        return torch.from_numpy(np.ascontiguousarray(arr))


def model_n_layers(short: str) -> int:
    from transformers import AutoConfig

    spec = spec_for(short)
    cfg = AutoConfig.from_pretrained(spec["name"], revision=spec["revision"], local_files_only=False)
    return int(cfg.num_hidden_layers)


def _band_files(cache_dir: Path, direction: str, role: str, kind: str) -> tuple[Path, Path]:
    base = cache_dir / "i4c_acts" / f"{direction}_{role}_{kind}"
    return base.with_suffix(".dat"), base.with_suffix(".json")


def prompt_for_store(p: Prompt, kind: str) -> Prompt:
    """Full prompts keep the relation text. Bare prompts are the subject only, as in extract_needed."""
    if kind == "full":
        return p
    if kind == "bare":
        return bare_prompt(p)
    raise KeyError(kind)


def write_band(lm: LM, prompts, indices, layers, dat: Path, kind: str) -> None:
    """Stream subject-token states for `layers` only. Same positions as extract_subset."""
    indices = [int(i) for i in indices]
    layers = [int(layer) for layer in layers]
    n = len(indices)
    d = int(lm.d_model)
    np_dtype = _np_dtype(lm.dtype)
    dat.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(dat, dtype=np_dtype, mode="w+", shape=(n, len(layers), d))
    bs = lm.batch_size
    for st in range(0, n, bs):
        batch_ids = indices[st : st + bs]
        batch = [prompt_for_store(prompts[i], kind) for i in batch_ids]
        enc = lm.tok(
            [lm.full_text(p.text) for p in batch],
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")
        pos = [lm.subject_span(p, off)[1] for p, off in zip(batch, offsets)]
        pos_t = torch.tensor(pos, device=lm.device, dtype=torch.long)
        rows_t = torch.arange(len(batch), device=lm.device)
        enc = lm._to_device(enc)
        out = lm.model.model(**enc, output_hidden_states=True, use_cache=False)
        for j, layer in enumerate(layers):
            h = out.hidden_states[layer + 1][rows_t, pos_t]
            mm[st : st + len(batch), j, :] = h.detach().to(dtype=lm.dtype, device="cpu").numpy()
            del h
        del out
        if torch.backends.mps.is_available() and ((st // bs) % 8 == 7):
            torch.mps.empty_cache()
        if st == 0 or (st // bs) % 25 == 0:
            print(f"    band {dat.name} {min(st + bs, n)}/{n}", flush=True)
    mm.flush()
    del mm
    gc.collect()


def load_or_write_band(lm, prompts, indices, layers, cache_dir: Path, direction: str, role: str, kind: str, revision: str) -> ActStore:
    dat, meta_path = _band_files(cache_dir, direction, role, kind)
    indices = [int(i) for i in indices]
    layers = [int(layer) for layer in layers]
    meta = {
        "indices": indices,
        "layers": layers,
        "d_model": int(lm.d_model),
        "dtype": _meta_dtype(lm.dtype),
        "revision": revision,
        "version": 3,
        "prompt_form": kind,
        "shape": [len(indices), len(layers), int(lm.d_model)],
    }
    if dat.exists() and meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        same = all(
            old.get(k) == meta[k]
            for k in ("indices", "layers", "d_model", "dtype", "revision", "version", "prompt_form", "shape")
        )
        # Version 2 full bands were written from the full prompt. Bare bands in that
        # version were not, so they are never reused.
        legacy_full = (
            kind == "full"
            and old.get("version") == 2
            and old.get("prompt_form") in (None, "full")
            and all(old.get(k) == meta[k] for k in ("indices", "layers", "d_model", "dtype", "revision", "shape"))
        )
        if same or legacy_full:
            print(f"  reuse band {dat.name}", flush=True)
            return ActStore.open(dat, old)
    print(f"  write band {dat.name} n={len(indices)} L={len(layers)}", flush=True)
    write_band(lm, prompts, indices, layers, dat, kind)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return ActStore.open(dat, meta)


def targets_for(arm, lp, maps, donor_full: ActStore, donor_bare: ActStore, recip_bare: ActStore, fact_ids):
    if arm == "FULL":
        return {lb: maps["full"][lb].map_full(donor_full.layer(fact_ids, la)) for la, lb in lp}
    if arm == "SHUF":
        return {lb: maps["shuf"][lb].map_full(donor_full.layer(fact_ids, la)) for la, lb in lp}
    if arm == "BARE-D":
        return {lb: maps["bare"][lb].map_full(donor_bare.layer(fact_ids, la)) for la, lb in lp}
    if arm == "BARE-D-FULLMAP":
        return {lb: maps["full"][lb].map_full(donor_bare.layer(fact_ids, la)) for la, lb in lp}
    if arm == "SELF-BARE":
        return {lb: recip_bare.layer(fact_ids, lb) for _la, lb in lp}
    raise KeyError(arm)


def fit_one_arm(arm, donor_full, donor_bare, recip_full, recip_bare, train_idx, lp):
    """Fit only the map this arm reads. Same constructor arguments as fit_maps."""
    maps = {"full": {}, "shuf": {}, "bare": {}}
    for la, lb in lp:
        if arm == "FULL":
            x = donor_full.layer(train_idx, la)
            y = recip_full.layer(train_idx, lb)
            maps["full"][lb] = WhitenedProcrustesMap(x, y, rank=None, alpha=ALPHA, gamma_frac=GAMMA)
            del x, y
        elif arm == "SHUF":
            x = donor_full.layer(train_idx, la)
            y = recip_full.layer(train_idx, lb)
            maps["shuf"][lb] = WhitenedProcrustesMap(
                x, y, rank=None, alpha=ALPHA, gamma_frac=GAMMA, shuffle=True, seed=SEED + lb
            )
            del x, y
        elif arm == "SELF-BARE":
            break
        else:
            raise KeyError(arm)
    return maps


def fit_maps(donor_full, donor_bare, recip_full, recip_bare, train_idx, lp):
    maps = {"full": {}, "shuf": {}, "bare": {}}
    for la, lb in lp:
        x_full = donor_full.layer(train_idx, la)
        y_full = recip_full.layer(train_idx, lb)
        maps["full"][lb] = WhitenedProcrustesMap(x_full, y_full, rank=None, alpha=ALPHA, gamma_frac=GAMMA)
        maps["shuf"][lb] = WhitenedProcrustesMap(
            x_full, y_full, rank=None, alpha=ALPHA, gamma_frac=GAMMA, shuffle=True, seed=SEED + lb
        )
        maps["bare"][lb] = WhitenedProcrustesMap(
            donor_bare.layer(train_idx, la),
            recip_bare.layer(train_idx, lb),
            rank=None,
            alpha=ALPHA,
            gamma_frac=GAMMA,
        )
        del x_full, y_full
    return maps


def ckpt_file(cache_dir: Path, direction: str, key: str, family: str = "i4c_ckpt") -> Path:
    path = cache_dir / family / direction
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{key}.json"


def load_ckpt(cache_dir: Path, direction: str, key: str, family: str = "i4c_ckpt"):
    path = ckpt_file(cache_dir, direction, key, family=family)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_ckpt(cache_dir: Path, direction: str, key: str, payload, family: str = "i4c_ckpt") -> None:
    path = ckpt_file(cache_dir, direction, key, family=family)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(json_safe(payload)), encoding="utf-8")
    os.replace(tmp, path)


def open_existing_band(cache_dir: Path, direction: str, role: str, kind: str) -> ActStore:
    dat, meta_path = _band_files(cache_dir, direction, role, kind)
    if not dat.exists() or not meta_path.exists():
        raise FileNotFoundError(f"missing I4c band {dat}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return ActStore.open(dat, meta)


def stack_layers_from_stores(stores, fact_ids, layer: int) -> torch.Tensor:
    """Look up fact rows across one or more ActStores, preserving `fact_ids` order."""
    rows = []
    for i in fact_ids:
        idx = int(i)
        found = None
        for store in stores:
            if idx in store.row_of:
                found = store
                break
        if found is None:
            raise KeyError(f"fact {idx} missing from activation stores")
        rows.append(found.layer([idx], layer)[0])
    return torch.stack(rows, dim=0)


def _spill_weight(lm_B, layer: int):
    """Write one original down-proj to disk and drop the CPU clone."""
    w = lm_B.blocks[layer].mlp.down_proj.weight.detach().cpu().contiguous()
    fd, name = tempfile.mkstemp(prefix="i4orig_", suffix=".bin")
    os.close(fd)
    arr = w.numpy()
    arr.tofile(name)
    rec = (int(layer), name, tuple(arr.shape), arr.dtype)
    del arr, w
    return rec


def _restore_spilled(lm_B, spilled) -> None:
    for layer, name, shape, dtype in spilled:
        if not os.path.exists(name):
            continue
        arr = np.fromfile(name, dtype=dtype).reshape(shape)
        t = torch.from_numpy(np.ascontiguousarray(arr))
        w_param = lm_B.blocks[layer].mlp.down_proj.weight
        w_param.data.copy_(t.to(device=w_param.device, dtype=w_param.dtype))
        del arr, t
        os.remove(name)


def measure_gap_and_leak(lm_B, prompts, indices, arm, lp, maps, donor_full, donor_bare, recip_bare, K_bg, lam):
    """Sequential VAL edit. Gap uses H_curr after earlier layers in the band have been written.

    Weights are restored before return. Original weights are spilled to disk one
    layer at a time so a fp32 recipient does not also keep a full CPU clone.
    This does not score TEST.
    """
    edit_layers = [lb for _, lb in lp]
    tgts = targets_for(arm, lp, maps, donor_full, donor_bare, recip_bare, indices)
    spilled = []
    xfer = [prompts[i] for i in indices]
    rows = []
    try:
        for layer in edit_layers:
            spilled.append(_spill_weight(lm_B, layer))
        gc.collect()
        for la, lb in lp:
            _k, H_curr = lm_B.extract_layer_key_and_resid(xfer, lb)
            H_tgt = tgts[lb].detach().float().cpu()
            h_cur = H_curr.detach().float().cpu()
            gap = float((H_tgt - h_cur).norm().item() / (h_cur.norm().item() + 1e-12))
            layer_rows = []
            woodbury_consolidation_apply(
                lm_B,
                xfer,
                {lb: H_tgt},
                {lb: K_bg[lb]},
                [lb],
                lam=lam,
                beta=BETA,
                on_delta=make_on_delta(layer_rows, K_bg),
            )
            leak = layer_rows[0]["bg_dW_fp32_over_Wk"] if layer_rows else None
            rows.append(
                {
                    "layer": int(lb),
                    "donor_layer": int(la),
                    "rel_resid_gap": gap,
                    "bg_leak": leak,
                    "H_tgt_norm": float(H_tgt.norm().item()),
                    "H_curr_norm": float(h_cur.norm().item()),
                }
            )
            print(f"    gap {arm} L{lb} ||Htgt-Hcurr||/||Hcurr||={gap:.4g} bg_leak={leak}", flush=True)
    finally:
        _restore_spilled(lm_B, spilled)
        gc.collect()
    leaks = [r["bg_leak"] for r in rows if r["bg_leak"] is not None]
    return {
        "lambda": float(lam),
        "n_prompts": len(indices),
        "test_scored": False,
        "layers": rows,
        "mean_rel_resid_gap": float(np.mean([r["rel_resid_gap"] for r in rows])) if rows else None,
        "mean_bg_leak": float(np.mean(leaks)) if leaks else None,
        "first_layer": rows[0]["layer"] if rows else None,
        "first_layer_rel_resid_gap": rows[0]["rel_resid_gap"] if rows else None,
        "first_layer_bg_leak": rows[0]["bg_leak"] if rows else None,
    }


def gap_block(lam, arms, note):
    return {
        "lambda": float(lam),
        "test_scored": False,
        "prompts": "VAL",
        "definition": (
            "Per-layer ||H_tgt - H_curr|| / ||H_curr|| on the VAL prompts. H_curr is the recipient "
            "residual after earlier edit-band layers have been written. Background leak is "
            "||ΔW K_bg|| / ||W K_bg|| in fp32. Arms are FULL, SHUF, and SELF-BARE."
        ),
        "note": note,
        "arms": arms,
    }


def val_test_match(record, prior_direction) -> dict:
    if not prior_direction:
        return {"compared": False}
    val_prior = None
    for row in (prior_direction.get("val_lambda_sweep") or {}).values():
        if isinstance(row, dict) and row.get("ids"):
            val_prior = [int(i) for i in row["ids"]]
            break
    test_prior = []
    pooled = prior_direction.get("test_pooled") or {}
    full = pooled.get("FULL") if isinstance(pooled, dict) else None
    if full:
        for batch in full.get("batches") or []:
            if batch.get("ids"):
                test_prior.append([int(i) for i in batch["ids"]])
    val_new = [int(i) for i in record["val"]["ids"]]
    test_new = [[int(i) for i in batch["ids"]] for batch in record["test"]]
    return {
        "compared": val_prior is not None or bool(test_prior),
        "val_ids_unchanged": val_prior == val_new if val_prior is not None else None,
        "test_ids_unchanged": test_prior == test_new if test_prior else None,
        "n_val": len(val_new),
        "n_test_batches": len(test_new),
        "n_test_batches_prior": len(test_prior),
    }


def run_q15_val_gap(prompts, ok_q, ok_s, ranks_s, batch_size, n_fit, n_bg, n_preserve, n_val, n_test, test_seeds, cache_dir: Path):
    """q15 → smol at λ = 2 on VAL. No preservation or TEST scoring. One model at a time."""
    split = _direction_split(prompts, ok_q, ok_s, ranks_s, n_val, n_test, n_preserve, n_fit, n_bg, test_seeds)
    val_idx = split["val_idx"]
    train_idx = split["train_idx"]
    bg_idx = split["bg_idx"]
    if len(train_idx) < 2 or len(val_idx) < 1:
        raise RuntimeError(f"q15 gap split too small train={len(train_idx)} val={len(val_idx)}")
    need = sorted(set(train_idx + val_idx + bg_idx))
    lam = 2.0
    n_layers_A = model_n_layers("q15")
    n_layers_B = model_n_layers("smol")
    lp = paired_layers(n_layers_A, n_layers_B, FRAC_LO, FRAC_HI)
    donor_layers = sorted({la for la, _lb in lp})
    recip_layers = sorted({lb for _la, lb in lp})
    edit_layers = [lb for _, lb in lp]
    donor_full = donor_bare = recip_full = recip_bare = None
    mem_log("q15gap_before_donor")
    lm_A = load_lm("q15", batch_size, dtype=torch.float16)
    try:
        if lm_A.n_layers != n_layers_A:
            raise AssertionError(f"q15 n_layers {lm_A.n_layers} != config {n_layers_A}")
        donor_full = load_or_write_band(lm_A, prompts, need, donor_layers, cache_dir, "q15_to_smol_gap", "donor", "full", spec_for("q15")["revision"])
        donor_bare = load_or_write_band(lm_A, prompts, need, donor_layers, cache_dir, "q15_to_smol_gap", "donor", "bare", spec_for("q15")["revision"])
    finally:
        lm_A = release_lm(lm_A)
    mem_log("q15gap_donor_released")
    lm_B = load_lm("smol", batch_size, dtype=recipient_dtype("smol"))
    try:
        if lm_B.n_layers != n_layers_B:
            raise AssertionError(f"smol n_layers {lm_B.n_layers} != config {n_layers_B}")
        mem_log("q15gap_smol_fp32_loaded")
        recip_full = load_or_write_band(lm_B, prompts, need, recip_layers, cache_dir, "q15_to_smol_gap", "recipient", "full", spec_for("smol")["revision"])
        recip_bare = load_or_write_band(lm_B, prompts, need, recip_layers, cache_dir, "q15_to_smol_gap", "recipient", "bare", spec_for("smol")["revision"])
        print(f"  q15 gap extract bg keys n={len(bg_idx)}", flush=True)
        K_bg = lm_B.extract_mlp_keys([prompts[i] for i in bg_idx], edit_layers)
        arms = {}
        for arm in ("FULL", "SHUF", "SELF-BARE"):
            cached = load_ckpt(cache_dir, "q15_to_smol_gap", arm)
            if cached is not None:
                print(f"  resume q15→smol VAL gap {arm}", flush=True)
                arms[arm] = cached
                continue
            print(f"  q15→smol VAL gap {arm} λ={lam}", flush=True)
            maps = fit_one_arm(arm, donor_full, donor_bare, recip_full, recip_bare, train_idx, lp)
            try:
                arms[arm] = measure_gap_and_leak(
                    lm_B, prompts, val_idx, arm, lp, maps, donor_full, donor_bare, recip_bare, K_bg, lam
                )
                save_ckpt(cache_dir, "q15_to_smol_gap", arm, arms[arm])
            finally:
                maps = None
                gc.collect()
            mem_log(f"q15gap_{arm}")
        return gap_block(
            lam,
            arms,
            "Diagnostic only. λ is the requested VAL λ = 2, not a new selection. "
            "TEST was not scored. Recipient is fp32 SmolLM2. "
            "I4b still stands: the closed-form edit does not preserve this recipient.",
        ), split
    finally:
        for store in (donor_full, donor_bare, recip_full, recip_bare):
            if store is not None:
                store.close()
        gc.collect()
        lm_B = release_lm(lm_B)
        mem_log("q15gap_released")


def _check_splits_and_exit(args, prior) -> None:
    cache_dir = args.cache_dir or ((args.out_dir or (ROOT / "results" / "i4")) / "cache")
    t_q15 = load_tokenizer(spec_for("q15"))
    t_smol = load_tokenizer(spec_for("smol"))
    prompts = load_cf_prompts(args.cf_path, [t_q15, t_smol])
    ok_q, _ranks_q, _ans_q = load_recall(recall_path(cache_dir, "q15"))
    ok_s, ranks_s, _ans_s = load_recall(recall_path(cache_dir, "smol"))
    ok_q2, ranks_q, _ans_q2 = load_recall(recall_path(cache_dir, "q15"))
    del _ranks_q, _ans_q, _ans_s, _ans_q2
    specs = [
        (
            "q15_to_smol",
            ok_q,
            ok_s,
            ranks_s,
            ((prior or {}).get("superseded_fp16") or {}).get("direction"),
        ),
        (
            "smol_to_q15",
            ok_s,
            ok_q2,
            ranks_q,
            ((prior or {}).get("directions") or {}).get("smol_to_q15"),
        ),
    ]
    for name, ok_a, ok_b, ranks_b, prior_dir in specs:
        split = _direction_split(prompts, ok_a, ok_b, ranks_b, N_VAL, N_TEST, N_PRESERVE, N_FIT, N_BG, TEST_SEEDS)
        match = val_test_match(split["record"], prior_dir)
        rec = split["record"]
        print(
            f"{name} fit={len(rec['fit']['ids'])} preserve={len(rec['preservation']['ids'])} "
            f"bg={len(rec['background']['ids'])} match={json.dumps(match)}",
            flush=True,
        )
        if match.get("val_ids_unchanged") is False or match.get("test_ids_unchanged") is False:
            raise SystemExit(f"{name} VAL/TEST ids changed relative to I4")
        if len(rec["fit"]["ids"]) != N_FIT or len(rec["preservation"]["ids"]) != N_PRESERVE or len(rec["background"]["ids"]) != N_BG:
            raise SystemExit(f"{name} split is short of the requested sizes")
    print("check_splits passed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cf-path", type=Path, default=ROOT / "data" / "counterfact.json")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument(
        "--diagnose-val",
        action="store_true",
        help="q15→smol VAL FULL only: log per-layer ΔW and residual health. Does not score TEST or rewrite results.json.",
    )
    parser.add_argument(
        "--check-splits",
        action="store_true",
        help="Build both splits from the recall cache, assert subject disjointness, compare VAL/TEST ids to results.json, and exit.",
    )
    args = parser.parse_args()
    if args.diagnose_val:
        run_diagnose_val(args)
        return
    n_fit, n_bg, n_preserve, n_val, n_test = N_FIT, N_BG, N_PRESERVE, N_VAL, N_TEST
    lambdas = list(LAMBDAS)
    test_seeds = list(TEST_SEEDS)
    if args.smoke:
        n_fit, n_bg, n_preserve, n_val, n_test = 32, 16, 16, 8, 8
        lambdas = [5.0]
        test_seeds = [1]
        if args.out_dir is None:
            args.out_dir = Path(tempfile.mkdtemp(prefix="i4-smoke-"))
        if args.cache_dir is None:
            args.cache_dir = args.out_dir / "cache"
    if args.out_dir is None:
        args.out_dir = ROOT / "results" / "i4"
    if args.cache_dir is None:
        args.cache_dir = args.out_dir / "cache"
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    results = {
        "task": "I4c",
        "agent_status": "RUNNING",
        "smoke": bool(args.smoke),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "protocol": {
            "fixed_before_test_evaluation": True,
            "lambda_selection": "Argmax of VAL FULL overall transfer; ties prefer λ=5.0 then larger λ. TEST evaluated once at the frozen λ.",
            "hyperparameters": {
                "edit_band": [FRAC_LO, FRAC_HI],
                "N_fit": n_fit,
                "N_bg": n_bg,
                "alpha": ALPHA,
                "gamma": GAMMA,
                "beta": BETA,
                "lambda_grid": lambdas,
                "sink": "eot_bos",
                "dtype": "q15 fp16 on MPS; SmolLM2 recipient fp32 on MPS (I4b). Donors stay fp16. Woodbury solve fp32 CPU.",
                "split": "VAL/TEST use the I4 seeds. Fit, preservation and background are one both-known record per subject. Background is a subset of fit.",
            },
            "arms": list(ARMS),
            "test_seeds": test_seeds,
            "val_seed": VAL_SEED,
            "source_commit": "26f53a1",
        },
        "limitations": [
            "Scale is Qwen2.5-1.5B ↔ SmolLM2-1.7B, not their 7B pair.",
            "MPS: q15 stays fp16; SmolLM2 as recipient is fp32 after I4b (fp16 edits wiped preservation). Their run was CUDA bf16. Woodbury solve is fp32 on CPU.",
            "Success is first-token greedy match, as in their Stage 2.",
            "BARE-D-FULLMAP is off-distribution and secondary.",
        ],
        "directions": {},
        "readings": {},
        "status": "RUNNING",
    }
    # The I4 write-up is maintained by hand (I4b appends; smol→q15 stays).
    # render_report would replace that document on the first checkpoint.
    report_path = None
    prior_path = args.out_dir / "results.json"
    prior = None
    if not args.smoke and prior_path.exists():
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        if prior.get("superseded_fp16"):
            results["superseded_fp16"] = prior["superseded_fp16"]
        elif (prior.get("directions") or {}).get("q15_to_smol"):
            old_q = prior["directions"]["q15_to_smol"]
            results["superseded_fp16"] = {
                "note": (
                    "q15→smol fp16 recipient run. Not a replication result: every edit arm wiped "
                    "the preservation set (VAL preservation 0/200 at every λ; TEST FULL 45/200, "
                    "other arms 0/200). Superseded by the SmolLM2 fp32 recipient re-run."
                ),
                "direction": old_q,
                "reading": (prior.get("readings") or {}).get("q15_to_smol"),
                "faithfulness": (prior.get("faithfulness_by_direction") or {}).get("q15_to_smol"),
            }
        for name, block in (prior.get("directions") or {}).items():
            if args.only and name not in args.only:
                results["directions"][name] = block
        for name, reading in (prior.get("readings") or {}).items():
            if args.only and name not in args.only:
                results["readings"][name] = reading
        kept_faith = {
            k: v
            for k, v in (prior.get("faithfulness_by_direction") or {}).items()
            if not (args.only and k in args.only)
        }
        if kept_faith:
            results["faithfulness_by_direction"] = kept_faith
        rerun_smol = (not args.only) or ("smol_to_q15" in args.only)
        if rerun_smol and prior.get("superseded_i4"):
            results["superseded_i4"] = prior["superseded_i4"]
        elif rerun_smol and (prior.get("directions") or {}).get("smol_to_q15"):
            old_s = prior["directions"]["smol_to_q15"]
            results["superseded_i4"] = {
                "note": (
                    "I4 smol→q15 before one-record-per-subject fit and preservation. "
                    "VAL and TEST seeds are unchanged. Fit and preservation were sliced from "
                    "shuffled both-known records, so a subject could repeat inside fit and could "
                    "sit in both fit and preservation."
                ),
                "direction": old_s,
                "reading": (prior.get("readings") or {}).get("smol_to_q15"),
                "faithfulness": (prior.get("faithfulness_by_direction") or {}).get("smol_to_q15"),
            }
        if (not args.only) or ("q15_to_smol" not in args.only):
            results["readings"]["q15_to_smol"] = {
                "label": "invalid",
                "reason": "invalid: closed-form edit does not preserve SmolLM2 recipient",
            }
        if prior.get("i4d"):
            results["i4d"] = prior["i4d"]
    if args.check_splits:
        _check_splits_and_exit(args, prior)
        return
    write_results(args.out_dir / "results.json", results, report_path)

    t_q15 = load_tokenizer(spec_for("q15"))
    t_smol = load_tokenizer(spec_for("smol"))
    print("load CounterFact", args.cf_path, flush=True)
    prompts = load_cf_prompts(args.cf_path, [t_q15, t_smol])
    if args.smoke:
        prompts = prompts[:400]
    results["counterfact_sha256"] = file_sha256(args.cf_path)
    results["n_prompts"] = len(prompts)
    print(f"single-token prompts {len(prompts)}", flush=True)
    write_results(args.out_dir / "results.json", results, report_path)

    shorts = ["q15", "smol"]
    recall = {}
    for short in shorts:
        path = recall_path(args.cache_dir, short)
        if path.exists() and not args.smoke:
            print(f"reuse recall {short}", flush=True)
            recall[short] = load_recall(path)
            continue
        lm = load_lm(short, args.batch_size)
        try:
            assert_bare_off_sink(lm, prompts)
            ok, ranks, ans = lm.check_recall_only(prompts)
            save_recall(path, ok, ranks, ans)
            recall[short] = (ok, ranks, ans)
            print(f"  {short} correct {int(ok.sum())} / {len(prompts)}", flush=True)
        finally:
            lm = release_lm(lm)
        results["models"] = results.get("models") or {}
        results["models"][short] = {"n_correct": int(recall[short][0].sum()), "n_prompts": len(prompts)}
        write_results(args.out_dir / "results.json", results, report_path)

    ok_q, ranks_q, ans_q = recall["q15"]
    ok_s, ranks_s, ans_s = recall["smol"]
    directions = [
        {"name": "q15_to_smol", "src": "q15", "dst": "smol", "ok_A": ok_q, "ok_B": ok_s, "ranks_B": ranks_s, "ans_B": ans_s, "ranks_A": ranks_q, "ans_A": ans_q},
        {"name": "smol_to_q15", "src": "smol", "dst": "q15", "ok_A": ok_s, "ok_B": ok_q, "ranks_B": ranks_q, "ans_B": ans_q, "ranks_A": ranks_s, "ans_A": ans_s},
    ]
    if args.only:
        directions = [row for row in directions if row["name"] in args.only]

    wall0 = time.perf_counter()
    for row in directions:
        print(f"direction {row['name']}", flush=True)
        ok_A, ok_B, ranks_B, ans_B = row["ok_A"], row["ok_B"], row["ranks_B"], row["ans_B"]
        split = _direction_split(prompts, ok_A, ok_B, ranks_B, n_val, n_test, n_preserve, n_fit, n_bg, test_seeds)
        val_idx = split["val_idx"]
        test_batches = split["test_batches"]
        preserve_idx = split["preserve_idx"]
        train_idx = split["train_idx"]
        bg_idx = split["bg_idx"]
        both = split["both"]
        cand = split["cand"]
        if len(train_idx) < 2:
            raise RuntimeError(f"{row['name']} not enough both-known subjects after the split: {len(train_idx)}")
        prior_dir = None
        if prior is not None:
            if row["name"] == "q15_to_smol":
                prior_dir = (prior.get("superseded_fp16") or {}).get("direction") or (prior.get("directions") or {}).get("q15_to_smol")
            else:
                prior_dir = ((prior.get("superseded_i4") or {}).get("direction")) or (prior.get("directions") or {}).get(row["name"])
        id_match = val_test_match(split["record"], prior_dir)
        mix = {
            "val_n": len(val_idx),
            "val_dark": int(sum(ranks_B[i] <= 10 for i in val_idx)),
            "test_ns": [len(b) for b in test_batches],
            "test_dark": [int(sum(ranks_B[i] <= 10 for i in b)) for b in test_batches],
            "n_train": len(train_idx),
            "n_bg": len(bg_idx),
            "n_preserve": len(preserve_idx),
            "n_both": len(both),
            "n_transfer_pool": len(cand),
            "stratification": "65 dark / 35 absent per batch if the subject-disjoint pool allowed; otherwise the natural mix",
            "background_is_subset_of_fit": True,
            "one_record_per_subject": True,
            "ids": split["record"],
            "val_test_vs_i4": id_match,
        }
        print(
            f"  split train={len(train_idx)} bg={len(bg_idx)} preserve={len(preserve_idx)} "
            f"val/test unchanged={id_match}",
            flush=True,
        )
        need = sorted(set(train_idx + preserve_idx + val_idx + [i for b in test_batches for i in b]))
        donor_full = donor_bare = recip_full = recip_bare = None
        n_layers_A = model_n_layers(row["src"])
        n_layers_B = model_n_layers(row["dst"])
        lp = paired_layers(n_layers_A, n_layers_B, FRAC_LO, FRAC_HI)
        donor_layers = sorted({la for la, _lb in lp})
        recip_layers = sorted({lb for _la, lb in lp})
        edit_layers = [lb for _, lb in lp]
        rev_a = spec_for(row["src"])["revision"]
        rev_b = spec_for(row["dst"])["revision"]
        mem_log("before_donor", row["name"])
        lm_A = load_lm(row["src"], args.batch_size, dtype=torch.float16)
        try:
            if lm_A.n_layers != n_layers_A:
                raise AssertionError(f"{row['src']} n_layers {lm_A.n_layers} != config {n_layers_A}")
            assert_bare_off_sink(lm_A, [prompts[i] for i in need[:32]])
            donor_full = load_or_write_band(lm_A, prompts, need, donor_layers, args.cache_dir, row["name"], "donor", "full", rev_a)
            donor_bare = load_or_write_band(lm_A, prompts, need, donor_layers, args.cache_dir, row["name"], "donor", "bare", rev_a)
        finally:
            lm_A = release_lm(lm_A)
        mem_log("donor_released")
        lm_B = load_lm(row["dst"], args.batch_size, dtype=recipient_dtype(row["dst"]))
        try:
            if lm_B.n_layers != n_layers_B:
                raise AssertionError(f"{row['dst']} n_layers {lm_B.n_layers} != config {n_layers_B}")
            assert_bare_off_sink(lm_B, [prompts[i] for i in need[:32]])
            recip_full = load_or_write_band(lm_B, prompts, need, recip_layers, args.cache_dir, row["name"], "recipient", "full", rev_b)
            recip_bare = load_or_write_band(lm_B, prompts, need, recip_layers, args.cache_dir, row["name"], "recipient", "bare", rev_b)
            mem_log("recipient_bands")
            print(f"  fit maps layers={len(lp)}", flush=True)
            maps = fit_maps(donor_full, donor_bare, recip_full, recip_bare, train_idx, lp)
            mem_log("maps_fit")
            print(f"  extract bg keys n={len(bg_idx)} layers={len(edit_layers)}", flush=True)
            K_bg = lm_B.extract_mlp_keys([prompts[i] for i in bg_idx], edit_layers)
            aux = {}
            for key, indices in [("val", val_idx), *[(f"test{i}", batch) for i, batch in enumerate(test_batches)]]:
                para_t, para_a, nb_t, nb_a = transfer_side_prompts(lm_B, prompts, indices)
                aux[key] = (para_t, para_a, nb_t, nb_a)

            toy_n = min(10, len(val_idx), len(bg_idx))
            toy_idx = val_idx[:toy_n]
            toy_prompts = [prompts[i] for i in toy_idx]
            la0, lb0 = lp[len(lp) // 2]
            H_toy = maps["full"][lb0].map_full(donor_full.layer(toy_idx, la0))
            K_edit, H_curr = lm_B.extract_layer_key_and_resid(toy_prompts, lb0)
            w0 = lm_B.blocks[lb0].mlp.down_proj.weight.detach().cpu().clone()
            saved = woodbury_consolidation_apply(
                lm_B, toy_prompts, {lb0: H_toy}, {lb0: K_bg[lb0]}, [lb0], lam=5.0, beta=BETA
            )
            w1 = lm_B.blocks[lb0].mlp.down_proj.weight.detach().cpu().clone()
            restore_weights(lm_B, saved)
            dW = (w1 - w0).float().numpy()
            R = (BETA * (H_toy.float().cpu() - H_curr)).T
            Ke = K_edit.float().cpu().T
            Kbg = K_bg[lb0].float().cpu().T
            n_bg_t = Kbg.shape[1]
            B_mat = Kbg / np.sqrt(float(n_bg_t))
            bg_energy = float((B_mat.pow(2).sum() / B_mat.shape[0]).item()) + 1e-6
            mu = max(1e-4, 5.0 * bg_energy * 0.05)
            A = torch.cat([Ke, np.sqrt(5.0) * B_mat], dim=1)
            G = A.T @ A
            G.diagonal().add_(mu)
            X = torch.linalg.solve(G, A.T @ Ke)
            Z = (Ke - A @ X) / mu
            dW_ref = (R @ Z.T).numpy()
            rel = float(np.max(np.abs(dW - dW_ref)) / (np.max(np.abs(dW_ref)) + 1e-12))
            faith = {
                "direction": row["name"],
                "n_facts": toy_n,
                "layer": int(lb0),
                "max_abs_rel_diff": rel,
                "pass": bool(rel < 1e-2),
                "note": "Ported woodbury_consolidation_apply vs independent CPU replay of the captured keys. Solve is fp32 CPU.",
            }
            results["faithfulness"] = faith
            results.setdefault("faithfulness_by_direction", {})[row["name"]] = faith
            print(f"  faithfulness max|ΔW| rel {rel:.4g} pass={rel < 1e-2}", flush=True)

            def run_apply(arm, indices, lam, aux_key, on_delta=None, before_restore=None):
                tgts = targets_for(arm, lp, maps, donor_full, donor_bare, recip_bare, indices)
                saved_w = woodbury_consolidation_apply(
                    lm_B, [prompts[i] for i in indices], tgts, K_bg, edit_layers, lam=lam, beta=BETA, on_delta=on_delta
                )
                if before_restore is not None:
                    before_restore()
                para_t, para_a, nb_t, nb_a = aux[aux_key]
                scored = eval_arm(
                    lm_B, prompts, indices, ans_B, ranks_B, preserve_idx, prompts, para_t, para_a, nb_t, nb_a
                )
                restore_weights(lm_B, saved_w)
                return scored

            probe_prompts = [prompts[i] for i in preserve_idx[:5]]
            pre_resid = probe_residuals(lm_B, probe_prompts)
            pre_hits = lm_B.eval_texts_top1(
                [prompts[i].text for i in preserve_idx],
                np.array([ans_B[i] for i in preserve_idx], dtype=np.int64),
            )
            pre_pres = {"k": int(pre_hits.sum()), "n": int(pre_hits.size)}
            print(f"  pre-edit preservation {pre_pres['k']}/{pre_pres['n']}", flush=True)

            val_sweep = {}
            val_rates = {}
            val_numerics = {}
            print(f"  VAL λ sweep n={len(val_idx)}", flush=True)
            for lam in lambdas:
                ckpt_key = f"val_FULL_{lam}"
                cached = None if args.smoke else load_ckpt(args.cache_dir, row["name"], ckpt_key)
                if cached is not None:
                    scored = cached["scored"]
                    layer_rows = cached["layers"]
                    resid_after = cached.get("residuals_after")
                    print(f"    resume {ckpt_key} {scored['overall']['k']}/{scored['overall']['n']}", flush=True)
                else:
                    layer_rows = []
                    resid_holder = {}

                    def _before(holder=resid_holder):
                        holder["rows"] = probe_residuals(lm_B, probe_prompts)

                    scored = run_apply("FULL", val_idx, lam, "val", on_delta=make_on_delta(layer_rows, K_bg), before_restore=_before)
                    resid_after = resid_holder.get("rows")
                    if not args.smoke:
                        save_ckpt(
                            args.cache_dir,
                            row["name"],
                            ckpt_key,
                            {"scored": scored, "layers": layer_rows, "residuals_after": resid_after},
                        )
                val_sweep[str(lam)] = scored
                val_rates[str(lam)] = scored["overall"]["rate"]
                val_numerics[str(lam)] = {"layers": layer_rows, "residuals_after": resid_after}
                print(
                    f"    λ={lam} FULL val {scored['overall']['k']}/{scored['overall']['n']}={scored['overall']['rate']:.4f} "
                    f"preservation {scored['preservation']['k']}/{scored['preservation']['n']}",
                    flush=True,
                )
                mem_log(f"val_{lam}")
            lam_star = select_lambda({k: v for k, v in val_sweep.items()})
            print(f"  selected λ={lam_star} (VAL only, FULL)", flush=True)

            if row["name"] == "smol_to_q15" and not args.smoke:
                print(f"  recipient gap on VAL at selected λ={lam_star}", flush=True)
                gap_arms = {}
                for arm in ("FULL", "SHUF", "SELF-BARE"):
                    ckpt_key = f"gap_{arm}"
                    cached_gap = load_ckpt(args.cache_dir, row["name"], ckpt_key)
                    if cached_gap is not None:
                        gap_arms[arm] = cached_gap
                        print(f"    resume {ckpt_key}", flush=True)
                        continue
                    gap_arms[arm] = measure_gap_and_leak(
                        lm_B, prompts, val_idx, arm, lp, maps, donor_full, donor_bare, recip_bare, K_bg, lam_star
                    )
                    save_ckpt(args.cache_dir, row["name"], ckpt_key, gap_arms[arm])
                    mem_log(ckpt_key)
                results.setdefault("recipient_gap", {})["smol_to_q15"] = gap_block(
                    lam_star,
                    gap_arms,
                    "Same VAL prompts and selected λ as the smol→q15 re-run. TEST was not used. Recipient is fp16 Qwen2.5-1.5B.",
                )
                write_results(args.out_dir / "results.json", results, report_path)

            gate = None
            gate_failed = False
            if row["dst"] == "smol" and not args.smoke:
                shuf = {}
                print("  sanity gate: VAL SHUF preservation", flush=True)
                for lam in lambdas:
                    scored = run_apply("SHUF", val_idx, lam, "val")
                    shuf[str(lam)] = {
                        "k": scored["preservation"]["k"],
                        "n": scored["preservation"]["n"],
                        "rate": scored["preservation"]["rate"],
                    }
                    print(
                        f"    λ={lam} SHUF preservation {scored['preservation']['k']}/{scored['preservation']['n']}="
                        f"{scored['preservation']['rate']:.4f}",
                        flush=True,
                    )
                best_key = max(shuf, key=lambda k: (shuf[k]["k"] / max(shuf[k]["n"], 1), float(k)))
                best_rate = shuf[best_key]["k"] / max(shuf[best_key]["n"], 1)
                gate = {
                    "arm": "SHUF",
                    "split": "VAL",
                    "threshold": 0.80,
                    "by_lambda": shuf,
                    "best_lambda": float(best_key),
                    "best_rate": best_rate,
                    "pass": bool(best_rate >= 0.80),
                    "preservation_before_edit": pre_pres,
                    "rule": "Pass if SHUF preservation on VAL is ≥ 80% at some λ. TEST is not scored unless this passes.",
                }
                results["sanity_gate"] = gate
                print(f"  sanity gate pass={gate['pass']} best λ={best_key} rate={best_rate:.4f}", flush=True)
                if not gate["pass"]:
                    gate_failed = True
                    results["directions"][row["name"]] = {
                        "split": mix,
                        "edit_layers": edit_layers,
                        "n_edit_layers": len(edit_layers),
                        "recipient_dtype": str(lm_B.dtype).replace("torch.", ""),
                        "lambda_selected": lam_star,
                        "lambda_selected_on": "VAL FULL only",
                        "val_lambda_sweep_rates": val_rates,
                        "val_lambda_sweep": {
                            k: {kk: vv for kk, vv in val.items() if kk != "hits"} | {"hits": val["hits"]}
                            for k, val in val_sweep.items()
                        },
                        "val_numerics": val_numerics,
                        "residuals_before": pre_resid,
                        "preservation_before_edit": pre_pres,
                        "sanity_gate": gate,
                        "test_pooled": None,
                        "note": "TEST not scored. SHUF preservation on VAL stayed under 80% at every λ.",
                    }
                    results["agent_status"] = "BLOCKED"
                    results["status"] = "BLOCKED"
                    write_results(args.out_dir / "results.json", results, report_path)

            test_runs = {arm: [] for arm in ARMS}
            online = {"FULL": [], "BARE-D": []}
            if not gate_failed:
              for b_i, batch in enumerate(test_batches):
                print(f"  TEST batch {b_i + 1}/{len(test_batches)} n={len(batch)} λ={lam_star}", flush=True)
                for arm in ARMS:
                    ckpt_key = f"test_{b_i}_{arm}"
                    cached = None if args.smoke else load_ckpt(args.cache_dir, row["name"], ckpt_key)
                    if cached is not None:
                        scored = cached
                        print(f"    resume {ckpt_key} {scored['overall']['k']}/{scored['overall']['n']}", flush=True)
                    else:
                        scored = run_apply(arm, batch, lam_star, f"test{b_i}")
                        scored["batch"] = b_i
                        scored["seed"] = test_seeds[b_i]
                        if not args.smoke:
                            save_ckpt(args.cache_dir, row["name"], ckpt_key, scored)
                    test_runs[arm].append(scored)
                    print(f"    {arm} {scored['overall']['k']}/{scored['overall']['n']}={scored['overall']['rate']:.4f}", flush=True)
                mem_log(f"test_batch_{b_i}")
                tgt_full = targets_for("FULL", lp, maps, donor_full, donor_bare, recip_bare, batch)
                tgt_bare = targets_for("BARE-D", lp, maps, donor_full, donor_bare, recip_bare, batch)
                tr_prompts = [prompts[i] for i in batch]
                tr_tgt = np.array([ans_B[i] for i in batch], dtype=np.int64)
                on_full = lm_B.eval_patch(tr_prompts, tr_tgt, tgt_full, prefix_mask=False)
                on_bare = lm_B.eval_patch(tr_prompts, tr_tgt, tgt_bare, prefix_mask=False)
                online["FULL"].append(rate(on_full))
                online["BARE-D"].append(rate(on_bare))

            if gate_failed:
                continue

            def pool(arm):
                hits = []
                dark_hits, abs_hits, np_hits = [], [], []
                before_hits, empty_hits = [], []
                dark_mask, before_mask = [], []
                ids, subjects, case_ids, batch_ids = [], [], [], []
                para = []
                nb = []
                pr = None
                n_dark = n_abs = 0
                for b_i, scored in enumerate(test_runs[arm]):
                    hits.extend(scored["hits"])
                    dark_mask.extend(scored["dark_mask"])
                    before_mask.extend(scored["before_mask"])
                    ids.extend(scored["ids"])
                    subjects.extend(scored["subjects"])
                    case_ids.extend(scored["case_ids"])
                    batch_ids.extend([b_i] * len(scored["hits"]))
                    para.extend(scored["paraphrase"]["hits"])
                    nb.extend(scored["neighbourhood"]["hits"])
                    pr = scored["preservation"]
                    n_dark += scored["n_dark"]
                    n_abs += scored["n_absent"]
                dark_mask_a = np.array(dark_mask, dtype=bool)
                before_mask_a = np.array(before_mask, dtype=bool)
                hits_a = np.array(hits, dtype=bool)
                return {
                    "overall": rate(hits_a),
                    "dark": rate(hits_a[dark_mask_a]),
                    "absent": rate(hits_a[~dark_mask_a]),
                    "nonprior": rate([h for b in test_runs[arm] for h in b["nonprior"]["hits"]]),
                    "paraphrase": rate(para),
                    "neighbourhood": rate(nb),
                    "preservation": pr,
                    "before_nonempty": rate(hits_a[before_mask_a]),
                    "before_empty": rate(hits_a[~before_mask_a]) if (~before_mask_a).any() else rate([]),
                    "hits": hits_a.astype(int).tolist(),
                    "dark_mask": dark_mask,
                    "before_mask": before_mask,
                    "ids": ids,
                    "subjects": subjects,
                    "case_ids": case_ids,
                    "batch_ids": batch_ids,
                    "n_dark": n_dark,
                    "n_absent": n_abs,
                    "batches": test_runs[arm],
                }

            pooled = {arm: pool(arm) for arm in ARMS}
            boot = {
                "FULL_minus_BARE-D": stratified_diff_bootstrap(pooled["FULL"]["hits"], pooled["BARE-D"]["hits"], pooled["FULL"]["batch_ids"]),
                "FULL_minus_SELF-BARE": stratified_diff_bootstrap(pooled["FULL"]["hits"], pooled["SELF-BARE"]["hits"], pooled["FULL"]["batch_ids"]),
            }
            pooled["FULL"]["boot_FULL_minus_BARE-D"] = boot["FULL_minus_BARE-D"]
            pooled["FULL"]["boot_FULL_minus_SELF-BARE"] = boot["FULL_minus_SELF-BARE"]
            mcn = {arm: mcnemar_exact(pooled["FULL"]["hits"], pooled[arm]["hits"]) for arm in ARMS if arm != "FULL"}
            pre_rate = (pre_pres["k"] / pre_pres["n"]) if pre_pres["n"] else None
            post_rate = pooled["FULL"]["preservation"]["rate"] if pooled["FULL"]["preservation"]["n"] else None
            reading = identity_reading(
                pooled["FULL"],
                pooled["SHUF"],
                pooled["BARE-D"],
                pooled["SELF-BARE"],
                preservation_before=pre_rate,
                preservation_after=post_rate,
            )
            results["directions"][row["name"]] = {
                "split": mix,
                "edit_layers": edit_layers,
                "n_edit_layers": len(edit_layers),
                "recipient_dtype": str(lm_B.dtype).replace("torch.", ""),
                "lambda_selected": lam_star,
                "lambda_selected_on": "VAL FULL only",
                "val_lambda_sweep_rates": val_rates,
                "val_lambda_sweep": {k: {kk: vv for kk, vv in val.items() if kk != "hits"} | {"hits": val["hits"]} for k, val in val_sweep.items()},
                "val_numerics": val_numerics,
                "residuals_before": pre_resid,
                "preservation_before_edit": pre_pres,
                "sanity_gate": gate,
                "test_pooled": pooled,
                "mcnemar": mcn,
                "bootstrap": boot,
                "online": {
                    "FULL": {"batches": online["FULL"], "pooled": rate([h for b in online["FULL"] for h in b["hits"]])},
                    "BARE-D": {"batches": online["BARE-D"], "pooled": rate([h for b in online["BARE-D"] for h in b["hits"]])},
                },
                "reading": reading,
            }
            results["readings"][row["name"]] = {"label": reading["label"], "reason": reading["reason"], **{k: reading[k] for k in ("FULL", "SHUF", "BARE-D", "SELF-BARE", "FULL_minus_SHUF", "FULL_minus_BARE-D", "FULL_minus_SELF-BARE")}}
            write_results(args.out_dir / "results.json", results, report_path)
        finally:
            for store in (donor_full, donor_bare, recip_full, recip_bare):
                if store is not None:
                    store.close()
            maps = None
            K_bg = None
            gc.collect()
            lm_B = release_lm(lm_B)
            mem_log("recipient_released")

    ran = [item["name"] for item in directions]
    if not args.smoke and "q15_to_smol" not in ran:
        print("q15→smol VAL gap diagnostic λ=2 (no TEST)", flush=True)
        gap, gap_split = run_q15_val_gap(
            prompts, ok_q, ok_s, ranks_s, args.batch_size, n_fit, n_bg, n_preserve, n_val, n_test, test_seeds, args.cache_dir
        )
        prior_q = None
        if prior is not None:
            prior_q = (prior.get("superseded_fp16") or {}).get("direction")
        gap["val_test_vs_i4"] = val_test_match(gap_split["record"], prior_q)
        gap["split_sizes"] = {
            "n_fit": len(gap_split["train_idx"]),
            "n_bg": len(gap_split["bg_idx"]),
            "n_preserve": len(gap_split["preserve_idx"]),
            "n_val": len(gap_split["val_idx"]),
            "background_is_subset_of_fit": True,
        }
        gap["splits"] = gap_split["record"]
        results.setdefault("recipient_gap", {})["q15_to_smol"] = gap
        results["readings"]["q15_to_smol"] = {
            "label": "invalid",
            "reason": "invalid: closed-form edit does not preserve SmolLM2 recipient",
        }

    results["timing"] = {"wall_sec": time.perf_counter() - wall0}
    labels = [row.get("label") for row in results["readings"].values()]
    faith_ok = all(
        bool(v.get("pass", False))
        for v in (results.get("faithfulness_by_direction") or {"": results.get("faithfulness") or {"pass": True}}).values()
    )
    gate = results.get("sanity_gate")
    smol_ran = "smol_to_q15" in ran
    q15_gap_ok = "q15_to_smol" in (results.get("recipient_gap") or {})
    if args.smoke:
        results["agent_status"] = "SMOKE_OK"
    elif smol_ran and gate is not None and not gate.get("pass"):
        results["agent_status"] = "BLOCKED"
        results["partial_reason"] = {"sanity_gate": gate, "note": "TEST was not scored."}
    elif faith_ok and all(name in results["readings"] for name in ran) and (args.smoke or "q15_to_smol" in ran or q15_gap_ok):
        results["agent_status"] = "AGENT_COMPLETE"
    else:
        results["agent_status"] = "PARTIAL"
        results["partial_reason"] = {"readings": labels, "faithfulness": results.get("faithfulness"), "ran": ran, "q15_gap": q15_gap_ok}
    results["status"] = results["agent_status"]
    write_results(args.out_dir / "results.json", results, report_path)
    print(f"wrote {args.out_dir / 'results.json'} status {results['agent_status']}", flush=True)


if __name__ == "__main__":
    main()
