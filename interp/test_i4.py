"""I4 protocol checks. No model downloads.

    python interp/test_i4.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import os


import numpy as np
import torch

from vendor_imprint.stage2 import Prompt, paired_layers, woodbury_consolidation_apply


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def bare_prompt(p: Prompt) -> Prompt:
    return Prompt(before=" ", subject=p.subject, after="", answer=p.answer, rel=p.rel, case_id=p.case_id)


def test_bare_prompts_have_no_relation_text() -> None:
    full = Prompt(
        before="The mother tongue of ",
        subject="Danielle Darrieux",
        after=" is",
        answer="French",
        rel="P103",
        case_id=1,
        paraphrases=("Danielle Darrieux is a native speaker of",),
        neighbors=("The mother tongue of Édith Piaf is",),
    )
    bare = bare_prompt(full)
    _assert(bare.before.strip() == "", "BARE before is not a bare space")
    _assert(bare.after == "", "BARE after must be empty")
    _assert(bare.subject == full.subject, "subject dropped")
    _assert("mother tongue" not in bare.text.lower(), bare.text)
    _assert("native speaker" not in bare.text.lower(), bare.text)
    _assert(bare.text.strip() == full.subject, bare.text)
    self_bare = bare_prompt(full)
    _assert(self_bare.text == " " + full.subject, self_bare.text)
    _assert(self_bare.after == "" and "P103" not in self_bare.text, self_bare)


def test_paired_layers_band() -> None:
    pairs = paired_layers(28, 24, 0.20, 0.80)
    lbs = [lb for _, lb in pairs]
    _assert(lbs[0] == round(23 * 0.20), lbs)
    _assert(lbs[-1] == round(23 * 0.80), lbs)
    _assert(all(0 <= la <= 27 and 0 <= lb <= 23 for la, lb in pairs), pairs)


def _numpy_woodbury(K_edit, H_curr, H_tgt, K_bg, lam, beta, eye_frac=0.05):
    R = (beta * (H_tgt - H_curr)).T
    Ke = K_edit.T
    n_bg = K_bg.shape[0]
    B_mat = K_bg.T / np.sqrt(float(n_bg))
    bg_energy = float((B_mat ** 2).sum() / B_mat.shape[0]) + 1e-6
    mu = max(1e-4, lam * bg_energy * eye_frac)
    A = np.concatenate([Ke, np.sqrt(lam) * B_mat], axis=1)
    G = A.T @ A
    np.fill_diagonal(G, G.diagonal() + mu)
    rhs = A.T @ Ke
    X = np.linalg.solve(G, rhs)
    Z = (Ke - A @ X) / mu
    return R @ Z.T


class _ToyLM:
    def __init__(self, d_model, d_ff, n, seed=0):
        rng = np.random.default_rng(seed)
        self.device = torch.device("cpu")
        self._K = torch.tensor(rng.standard_normal((n, d_ff)), dtype=torch.float32)
        self._H = torch.tensor(rng.standard_normal((n, d_model)), dtype=torch.float32)
        w = torch.nn.Linear(d_ff, d_model, bias=False)
        self.blocks = {0: type("L", (), {"mlp": type("M", (), {"down_proj": w})()})()}
        self._dW_last = None

    def extract_layer_key_and_resid(self, _prompts, _l):
        return self._K.clone(), self._H.clone()


def test_woodbury_matches_numpy_reference() -> None:
    rng = np.random.default_rng(0)
    m, n_bg, d_model, d_ff = 10, 32, 16, 24
    K_edit = rng.standard_normal((m, d_ff)).astype(np.float64)
    H_curr = rng.standard_normal((m, d_model)).astype(np.float64)
    H_tgt = rng.standard_normal((m, d_model)).astype(np.float64)
    K_bg = rng.standard_normal((n_bg, d_ff)).astype(np.float64)
    dW_ref = _numpy_woodbury(K_edit, H_curr, H_tgt, K_bg, lam=5.0, beta=0.8)
    toy = _ToyLM(d_model, d_ff, m)
    toy._K = torch.tensor(K_edit, dtype=torch.float32)
    toy._H = torch.tensor(H_curr, dtype=torch.float32)
    w0 = toy.blocks[0].mlp.down_proj.weight.detach().clone()
    woodbury_consolidation_apply(
        toy,
        [None] * m,
        {0: torch.tensor(H_tgt, dtype=torch.float32)},
        {0: torch.tensor(K_bg, dtype=torch.float32)},
        [0],
        lam=5.0,
        beta=0.8,
    )
    dW = (toy.blocks[0].mlp.down_proj.weight.detach() - w0).numpy().astype(np.float64)
    rel = np.max(np.abs(dW - dW_ref)) / (np.max(np.abs(dW_ref)) + 1e-12)
    _assert(rel < 1e-2, f"woodbury relative diff {rel} >= 1e-2")


def _prompt(i, subject):
    return Prompt(
        before="The mother tongue of ",
        subject=subject,
        after=" is",
        answer="French",
        rel="P103",
        case_id=i,
    )


def test_fit_and_preservation_are_one_subject_each() -> None:
    from run_i4 import (
        SEED,
        VAL_SEED,
        _direction_split,
        assert_subject_disjoint,
        identity_reading,
    )

    prompts = []
    # Transfer-pool records: one per subject S0..S19, ranks alternate dark/absent.
    # Both-known records: subjects B0..B29, and a second record for B0..B4 so the old slice can overlap.
    for i in range(20):
        prompts.append(_prompt(i, f"S{i}"))
    for i in range(30):
        prompts.append(_prompt(100 + i, f"B{i}"))
    for i in range(5):
        prompts.append(_prompt(200 + i, f"B{i}"))
    ok_A = np.ones(len(prompts), dtype=bool)
    ok_B = np.array([False] * 20 + [True] * 35, dtype=bool)
    ranks_B = np.array([1 if i % 2 == 0 else 100 for i in range(len(prompts))], dtype=np.int32)
    split = _direction_split(prompts, ok_A, ok_B, ranks_B, n_val=4, n_test=4, n_preserve=6, n_fit=10, n_bg=4, test_seeds=(1, 2))
    rec = split["record"]
    assert_subject_disjoint(
        [
            ("val", rec["val"]["subjects"]),
            ("test_0", rec["test"][0]["subjects"]),
            ("test_1", rec["test"][1]["subjects"]),
            ("fit", rec["fit"]["subjects"]),
            ("preservation", rec["preservation"]["subjects"]),
        ]
    )
    _assert(len(rec["fit"]["subjects"]) == len(set(rec["fit"]["subjects"])) == 10, rec["fit"]["subjects"])
    _assert(len(rec["preservation"]["subjects"]) == len(set(rec["preservation"]["subjects"])) == 6, "preserve")
    _assert(set(rec["background"]["ids"]) <= set(rec["fit"]["ids"]), "background not inside fit")
    _assert(set(rec["background"]["subjects"]).isdisjoint(rec["preservation"]["subjects"]), "bg overlaps preserve")
    _assert(rec["remaining_transfer_pool"][0]["after"] == "val", rec["remaining_transfer_pool"])
    _assert("dark_records" in rec["remaining_transfer_pool"][-1], rec["remaining_transfer_pool"][-1])
    # VAL/TEST ignore the both-known duplicates, so they match a second call.
    again = _direction_split(prompts, ok_A, ok_B, ranks_B, 4, 4, 6, 10, 4, (1, 2))
    _assert(split["val_idx"] == again["val_idx"], "val not stable")
    _assert(split["test_batches"] == again["test_batches"], "test not stable")
    _assert(VAL_SEED == 0 and SEED == 20261130, "seeds moved")
    # A hand-built overlap must fail the assertion the runner relies on.
    try:
        assert_subject_disjoint([("fit", ["A", "B"]), ("preservation", ["B"])])
    except AssertionError:
        pass
    else:
        raise AssertionError("overlap assertion did not fire")
    collapsed = identity_reading(
        {"overall": {"rate": 0.0}, "dark": {"rate": 0.0}, "hits": [0, 0], "dark_mask": [1, 0]},
        {"overall": {"rate": 0.0}, "dark": {"rate": 0.0}, "hits": [0, 0], "dark_mask": [1, 0]},
        {"overall": {"rate": 0.0}, "dark": {"rate": 0.0}, "hits": [0, 0], "dark_mask": [1, 0]},
        {"overall": {"rate": 0.0}, "dark": {"rate": 0.0}, "hits": [0, 0], "dark_mask": [1, 0]},
        preservation_before=1.0,
        preservation_after=0.0,
    )
    _assert(collapsed["label"] == "collapsed", collapsed["label"])
    _assert("no_replication" not in collapsed["label"], collapsed)


def test_band_store_uses_bare_prompts_for_bare_kind() -> None:
    from run_i4 import prompt_for_store

    full = Prompt(
        before="The mother tongue of ",
        subject="Danielle Darrieux",
        after=" is",
        answer="French",
        rel="P103",
        case_id=1,
    )
    stored_full = prompt_for_store(full, "full")
    stored_bare = prompt_for_store(full, "bare")
    _assert(stored_full.text == full.text, "full band prompt changed")
    _assert(stored_bare.text == bare_prompt(full).text, "bare band prompt is not the bare subject")
    _assert(stored_bare.after == "" and stored_bare.before.strip() == "", stored_bare.text)
    _assert(stored_bare.text != stored_full.text, "bare and full prompts collapsed")


def test_i4d_controls_match_codex() -> None:
    from run_i4 import (
        DKN_SEED,
        RAND_DIR_SEED,
        WRONG_SUBJ_SEED,
        assert_extra_subjects_disjoint,
        donor_knows_nothing_mask,
        extra_donor_pool,
        extra_facts_for_derange,
        rand_dir_targets,
        wrong_subject_source_indices,
        wrong_subject_sources_for_batch,
    )

    _assert(RAND_DIR_SEED == 3408, RAND_DIR_SEED)
    _assert(WRONG_SUBJ_SEED == 3409, WRONG_SUBJ_SEED)
    _assert(DKN_SEED == 3410, DKN_SEED)

    current = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=torch.float32)
    full = torch.tensor([[4.0, 0.0, 0.0], [0.0, 6.0, 0.0]], dtype=torch.float32)
    out = rand_dir_targets(current, full, seed=3408)
    gap = full - current
    got = torch.linalg.vector_norm(out - current, dim=-1)
    want = torch.linalg.vector_norm(gap, dim=-1)
    _assert(torch.allclose(got, want, rtol=1e-5, atol=1e-5), (got, want))
    again = rand_dir_targets(current, full, seed=3408)
    _assert(torch.equal(out, again), "RAND-DIR seed is not deterministic")
    other = rand_dir_targets(current, full, seed=3409)
    _assert(not torch.equal(out, other), "RAND-DIR ignored the seed")

    stacked_cur = torch.stack([current, current + 1], dim=1)
    stacked_full = torch.stack([full, full + 2], dim=1)
    stacked = rand_dir_targets(stacked_cur, stacked_full, seed=3408)
    flat_gap = (stacked_full - stacked_cur).reshape(-1, 3)
    flat_out = (stacked - stacked_cur).reshape(-1, 3)
    _assert(
        torch.allclose(torch.linalg.vector_norm(flat_out, dim=-1), torch.linalg.vector_norm(flat_gap, dim=-1), rtol=1e-5, atol=1e-5),
        "stacked RAND-DIR norms",
    )

    subjects = ["Ada", "Bob", "Cia", "Dan"]
    relations = ["P1", "P1", "P2", "P2"]
    src = wrong_subject_source_indices(subjects, relations, seed=3409)
    _assert(len(src) == 4, src)
    for i, j in enumerate(src.tolist()):
        _assert(relations[i] == relations[j], (i, j))
        _assert(subjects[i] != subjects[j], (subjects[i], subjects[j]))
    src2 = wrong_subject_source_indices(subjects, relations, seed=3409)
    _assert(list(src) == list(src2), "wrong-subject seed is not deterministic")
    try:
        wrong_subject_source_indices(["Ada"], ["P1"], seed=3409)
    except ValueError:
        pass
    else:
        raise AssertionError("singleton relation did not raise")

    class P:
        def __init__(self, subject, rel):
            self.subject = subject
            self.rel = rel

    prompts = [
        P("Ada", "P1"),
        P("Bob", "P1"),
        P("Cia", "P2"),
        P("Dan", "P2"),
        P("Eve", "P3"),
        P("Fay", "P3"),
    ]
    # Batch has a singleton P3; extra pool supplies Fay.
    payload = wrong_subject_sources_for_batch(prompts, [0, 1, 4], extra_pool_ids=[2, 3, 5], seed=3409)
    _assert(payload["extra_ids"] == [5], payload)
    _assert(payload["source_ids"][2] == 5, payload)
    _assert(prompts[payload["source_ids"][2]].subject == "Fay", payload)

    # VAL=Cia (idx 2) and TEST=Ada,Bob,Eve must not enter the extra donor pool.
    blocked = {"Ada", "Bob", "Cia", "Eve"}
    pool = extra_donor_pool(prompts, band_ids=[0, 1, 2, 3, 4], extra_ids=[5], blocked_subjects=blocked)
    _assert(pool == [3, 5], pool)
    extras = extra_facts_for_derange(
        prompts, test_batches=[[0, 1, 4]], band_ids=[0, 1, 2, 4], blocked_subjects=blocked
    )
    _assert(extras == [5], extras)
    payload_blocked = wrong_subject_sources_for_batch(
        prompts, [0, 1, 4], extra_pool_ids=[2, 3, 5], seed=3409, blocked_subjects=blocked
    )
    _assert(payload_blocked["extra_ids"] == [5], payload_blocked)
    _assert(all(prompts[i].subject not in blocked for i in payload_blocked["extra_ids"]), payload_blocked)
    try:
        assert_extra_subjects_disjoint(prompts, [2], blocked, "leaky")
    except AssertionError:
        pass
    else:
        raise AssertionError("VAL extra did not trip the disjointness assert")

    mask = donor_knows_nothing_mask([True, False, False, True], [False, True, False, True])
    _assert(mask.tolist() == [False, False, True, False], mask)


def main() -> None:
    test_bare_prompts_have_no_relation_text()
    test_paired_layers_band()
    test_woodbury_matches_numpy_reference()
    test_fit_and_preservation_are_one_subject_each()
    test_band_store_uses_bare_prompts_for_bare_kind()
    test_i4d_controls_match_codex()
    print("test_i4 passed")


if __name__ == "__main__":
    main()
