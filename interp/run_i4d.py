"""I4d: post-hoc adversarial controls on I4c smol → q15.

    python interp/run_i4d.py

Reuses I4c splits, λ = 2, edit band, maps, and TEST facts. Does not change
the pre-registered I4c reading. Arrays are written under results.json → i4d.
One model on the GPU at a time. Checkpoint per arm per batch.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

getattr(os, "environ").setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

import run_i4 as i4
from run_all import ROOT, json_safe, load_tokenizer, set_seed
from vendor_imprint.stage2 import paired_layers, restore_weights, woodbury_consolidation_apply, load_cf_prompts

I4D_FAMILY = "i4d_ckpt"
DIRECTION = "smol_to_q15"
LAMBDA = 2.0


def _band_dir(cache_dir: Path) -> Path:
    return cache_dir / "i4d_acts"


def patch_results_i4d(path: Path, payload: dict) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["i4d"] = json_safe(payload)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(json_safe(data), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def pool_runs(runs: list[dict]) -> dict:
    hits, dark_mask, before_mask = [], [], []
    ids, subjects, case_ids, batch_ids = [], [], [], []
    para, nb = [], []
    pr = None
    n_dark = n_abs = 0
    preserve_batches = []
    for b_i, scored in enumerate(runs):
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
        preserve_batches.append(
            {"batch": b_i, "k": scored["preservation"]["k"], "n": scored["preservation"]["n"], "rate": scored["preservation"]["rate"]}
        )
        n_dark += scored["n_dark"]
        n_abs += scored["n_absent"]
    dark_mask_a = np.array(dark_mask, dtype=bool)
    before_mask_a = np.array(before_mask, dtype=bool)
    hits_a = np.array(hits, dtype=bool)
    return {
        "overall": i4.rate(hits_a),
        "dark": i4.rate(hits_a[dark_mask_a]) if dark_mask_a.any() else i4.rate([]),
        "absent": i4.rate(hits_a[~dark_mask_a]) if (~dark_mask_a).any() else i4.rate([]),
        "nonprior": i4.rate([h for b in runs for h in b["nonprior"]["hits"]]),
        "paraphrase": i4.rate(para),
        "neighbourhood": i4.rate(nb),
        "preservation": pr,
        "preservation_batches": preserve_batches,
        "before_nonempty": i4.rate(hits_a[before_mask_a]) if before_mask_a.any() else i4.rate([]),
        "before_empty": i4.rate(hits_a[~before_mask_a]) if (~before_mask_a).any() else i4.rate([]),
        "hits": hits_a.astype(int).tolist(),
        "dark_mask": dark_mask,
        "before_mask": before_mask,
        "ids": ids,
        "subjects": subjects,
        "case_ids": case_ids,
        "batch_ids": batch_ids,
        "n_dark": n_dark,
        "n_absent": n_abs,
        "batches": runs,
    }


def stratum_block(hits_a, hits_b, mask, batch_ids, boot_seed) -> dict:
    mask = np.asarray(mask, dtype=bool)
    a = np.asarray(hits_a, dtype=bool)[mask]
    b = np.asarray(hits_b, dtype=bool)[mask]
    bids = np.asarray(batch_ids)[mask]
    return {
        "n": int(mask.sum()),
        "a": i4.rate(a) if mask.any() else i4.rate([]),
        "b": i4.rate(b) if mask.any() else i4.rate([]),
        "mcnemar": i4.mcnemar_exact(a, b) if mask.any() else i4.mcnemar_exact([], []),
        "bootstrap": i4.stratified_diff_bootstrap(a.astype(int), b.astype(int), bids, seed=boot_seed) if mask.any() else None,
    }


WRONG_SUBJ_CKPT = "WRONG-SUBJ-DONOR_noleak"


def pick_dkn(prompts, ok_A, ok_B, ranks_B, blocked_subjects, n, seed) -> list[int]:
    mask = i4.donor_knows_nothing_mask(ok_A, ok_B)
    pool = [i for i, keep in enumerate(mask.tolist()) if keep]
    chosen, _used = i4.pick_facts(prompts, pool, ranks_B, n, seed, set(blocked_subjects), n_absent=35)
    if not chosen:
        raise RuntimeError("DONOR-KNOWS-NOTHING pool is empty")
    for i in chosen:
        if prompts[i].subject in blocked_subjects:
            raise AssertionError("DONOR-KNOWS-NOTHING subject collides with VAL/TEST/fit/preservation")
        if bool(ok_A[i]) or bool(ok_B[i]):
            raise AssertionError("DONOR-KNOWS-NOTHING fact is known to a model")
    return chosen


def apply_arm(lm_B, prompts, indices, tgts, K_bg, edit_layers, lam, ans_B, ranks_B, preserve_idx, aux):
    saved_w = woodbury_consolidation_apply(
        lm_B, [prompts[i] for i in indices], tgts, K_bg, edit_layers, lam=lam, beta=i4.BETA
    )
    para_t, para_a, nb_t, nb_a = aux
    scored = i4.eval_arm(lm_B, prompts, indices, ans_B, ranks_B, preserve_idx, prompts, para_t, para_a, nb_t, nb_a)
    restore_weights(lm_B, saved_w)
    del saved_w
    gc.collect()
    return scored


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cf-path", type=Path, default=ROOT / "data" / "counterfact.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "i4")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--fix-wrong-subj",
        action="store_true",
        help="Rescore WRONG-SUBJ-DONOR only with a VAL/TEST-disjoint extra pool. Do not rerun RAND-DIR or DONOR-KNOWS-NOTHING.",
    )
    args = parser.parse_args()
    if args.cache_dir is None:
        args.cache_dir = args.out_dir / "cache"
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    _band_dir(args.cache_dir).mkdir(parents=True, exist_ok=True)

    i4.MEM_CAP_MB = 8000
    set_seed(i4.SEED)
    wall0 = time.perf_counter()
    results_path = args.out_dir / "results.json"
    prior = json.loads(results_path.read_text(encoding="utf-8"))
    i4c_dir = (prior.get("directions") or {}).get(DIRECTION) or {}
    i4c_reading = (prior.get("readings") or {}).get(DIRECTION) or {}
    lam = float(i4c_dir.get("lambda_selected", LAMBDA))
    if abs(lam - LAMBDA) > 1e-12:
        raise SystemExit(f"I4c λ is {lam}, I4d requires {LAMBDA}")

    payload = {
        "post_hoc": True,
        "note": (
            "Post-hoc controls added after QC. They do not change the pre-registered I4c reading. "
            "RAND-DIR and WRONG-SUBJ-DONOR match Codex qc/i34_adversarial.py. "
            "DONOR-KNOWS-NOTHING is a new both-wrong sample, disjoint from VAL/TEST/fit/preservation."
        ),
        "i4c_reading_untouched": {
            "smol_to_q15": (prior.get("readings") or {}).get("smol_to_q15"),
            "q15_to_smol": (prior.get("readings") or {}).get("q15_to_smol"),
        },
        "direction": DIRECTION,
        "lambda": lam,
        "lambda_source": "I4c VAL FULL, frozen",
        "seeds": {
            "rand_dir": i4.RAND_DIR_SEED,
            "rand_dir_per_layer": "3408 + recipient_layer",
            "wrong_subj": i4.WRONG_SUBJ_SEED,
            "donor_knows_nothing": i4.DKN_SEED,
        },
        "definitions": {
            "RAND-DIR": "H_curr + isotropic unit direction × ||H_FULL − H_curr||, per fact and per layer.",
            "WRONG-SUBJ-DONOR": "FULL map on the donor full-prompt state of a relation-preserving subject derangement with no fixed points.",
            "DONOR-KNOWS-NOTHING": "FULL vs SHUF on up to 100 facts both models get wrong.",
        },
        "agent_status": "RUNNING",
        "peak_budget_mb": None,
    }
    if prior.get("i4d"):
        payload.update({k: v for k, v in prior["i4d"].items() if k not in {"agent_status"}})
        payload["agent_status"] = "RUNNING"
        if args.fix_wrong_subj and "superseded_wrong_subj_leaky" not in payload:
            old_test = (payload.get("test") or {})
            old_arms = old_test.get("arms") or {}
            old_cmp = old_test.get("comparisons") or {}
            payload["superseded_wrong_subj_leaky"] = {
                "note": (
                    "WRONG-SUBJ-DONOR extra pool previously borrowed VAL/TEST facts "
                    "(VAL 3575; TEST 316 and 665). Kept as the leaky run. The current "
                    "WRONG-SUBJ-DONOR arm uses extras whose subjects are disjoint from "
                    "all VAL and TEST subjects."
                ),
                "extra_ids": payload.get("extra_ids"),
                "wrong_subject_derange": payload.get("wrong_subject_derange"),
                "arm": old_arms.get("WRONG-SUBJ-DONOR"),
                "comparisons": {k: v for k, v in old_cmp.items() if "WRONG-SUBJ" in k},
                "preservation": ((old_test.get("preservation") or {}).get("WRONG-SUBJ-DONOR")),
            }
    patch_results_i4d(results_path, payload)

    t_q15 = load_tokenizer(i4.spec_for("q15"))
    t_smol = load_tokenizer(i4.spec_for("smol"))
    print("load CounterFact", args.cf_path, flush=True)
    prompts = load_cf_prompts(args.cf_path, [t_q15, t_smol])
    ok_s, ranks_s, ans_s = i4.load_recall(i4.recall_path(args.cache_dir, "smol"))
    ok_q, ranks_q, ans_q = i4.load_recall(i4.recall_path(args.cache_dir, "q15"))
    split = i4._direction_split(prompts, ok_s, ok_q, ranks_q, i4.N_VAL, i4.N_TEST, i4.N_PRESERVE, i4.N_FIT, i4.N_BG, i4.TEST_SEEDS)
    val_idx = split["val_idx"]
    test_batches = split["test_batches"]
    preserve_idx = split["preserve_idx"]
    train_idx = split["train_idx"]
    bg_idx = split["bg_idx"]

    i4c_pooled = i4c_dir.get("test_pooled") or {}
    i4c_full = i4c_pooled.get("FULL") or {}
    i4c_ids = [int(x) for x in (i4c_full.get("ids") or [])]
    ours = [int(i) for b in test_batches for i in b]
    if i4c_ids and i4c_ids != ours:
        raise SystemExit("I4d TEST ids differ from I4c; refusing to mix hits")
    print(f"TEST ids match I4c n={len(ours)}", flush=True)

    blocked = {prompts[i].subject for i in val_idx + preserve_idx + train_idx}
    for batch in test_batches:
        blocked |= {prompts[i].subject for i in batch}

    donor_full = i4.open_existing_band(args.cache_dir, DIRECTION, "donor", "full")
    donor_bare = i4.open_existing_band(args.cache_dir, DIRECTION, "donor", "bare")
    recip_full = i4.open_existing_band(args.cache_dir, DIRECTION, "recipient", "full")
    recip_bare = i4.open_existing_band(args.cache_dir, DIRECTION, "recipient", "bare")
    band_ids = list(donor_full.indices)
    eval_subjects = {prompts[i].subject for i in val_idx}
    for batch in test_batches:
        eval_subjects |= {prompts[i].subject for i in batch}
    extra_ids = i4.extra_facts_for_derange(prompts, test_batches, band_ids, eval_subjects)
    extra_pool = i4.extra_donor_pool(prompts, band_ids, extra_ids, eval_subjects)
    i4.assert_extra_subjects_disjoint(prompts, extra_ids, eval_subjects, "extracted extras")
    i4.assert_extra_subjects_disjoint(prompts, extra_pool, eval_subjects, "WRONG-SUBJ extra pool")
    print(
        f"WRONG-SUBJ extras n={len(extra_ids)} ids={extra_ids} extra_pool n={len(extra_pool)} "
        f"blocked_eval_subjects={len(eval_subjects)}",
        flush=True,
    )

    dkn_cached = i4.load_ckpt(args.cache_dir, DIRECTION, "dkn_split", family=I4D_FAMILY)
    if dkn_cached is not None:
        dkn_idx = [int(i) for i in dkn_cached["ids"]]
        print(f"resume DKN split n={len(dkn_idx)}", flush=True)
    else:
        dkn_idx = pick_dkn(prompts, ok_s, ok_q, ranks_q, blocked, i4.N_DKN, i4.DKN_SEED)
        i4.save_ckpt(
            args.cache_dir,
            DIRECTION,
            "dkn_split",
            {
                "ids": dkn_idx,
                "subjects": [prompts[i].subject for i in dkn_idx],
                "case_ids": [int(prompts[i].case_id) for i in dkn_idx],
                "rels": [prompts[i].rel for i in dkn_idx],
                "n_dark": int(sum(int(ranks_q[i]) <= 10 for i in dkn_idx)),
                "n_absent": int(sum(int(ranks_q[i]) > 10 for i in dkn_idx)),
                "seed": i4.DKN_SEED,
            },
            family=I4D_FAMILY,
        )
        print(
            f"DKN n={len(dkn_idx)} dark={sum(int(ranks_q[i]) <= 10 for i in dkn_idx)} "
            f"absent={sum(int(ranks_q[i]) > 10 for i in dkn_idx)}",
            flush=True,
        )

    n_layers_A = i4.model_n_layers("smol")
    n_layers_B = i4.model_n_layers("q15")
    lp = paired_layers(n_layers_A, n_layers_B, i4.FRAC_LO, i4.FRAC_HI)
    donor_layers = sorted({la for la, _lb in lp})
    edit_layers = [lb for _, lb in lp]
    extra_store = None
    dkn_donor = None

    def _band_ready(direction: str) -> bool:
        dat, meta_path = i4._band_files(args.cache_dir, direction, "donor", "full")
        return dat.exists() and meta_path.exists()

    extra_band_name = "smol_to_q15_i4d_extra_noleak"
    extra_ready = (not extra_ids) or _band_ready(extra_band_name)
    dkn_ready = (not args.fix_wrong_subj) and _band_ready("smol_to_q15_i4d_dkn")
    if extra_ids and extra_ready:
        extra_store = i4.open_existing_band(args.cache_dir, extra_band_name, "donor", "full")
    if dkn_ready:
        dkn_donor = i4.open_existing_band(args.cache_dir, "smol_to_q15_i4d_dkn", "donor", "full")
    need_donor = (bool(extra_ids) and extra_store is None) or ((not args.fix_wrong_subj) and dkn_donor is None)
    if need_donor:
        i4.mem_log("i4d_before_donor")
        lm_A = i4.load_lm("smol", args.batch_size, dtype=torch.float16)
        try:
            if extra_ids and extra_store is None:
                extra_store = i4.load_or_write_band(
                    lm_A,
                    prompts,
                    extra_ids,
                    donor_layers,
                    args.cache_dir,
                    extra_band_name,
                    "donor",
                    "full",
                    i4.spec_for("smol")["revision"],
                )
            if dkn_donor is None and not args.fix_wrong_subj:
                dkn_donor = i4.load_or_write_band(
                    lm_A,
                    prompts,
                    dkn_idx,
                    donor_layers,
                    args.cache_dir,
                    "smol_to_q15_i4d_dkn",
                    "donor",
                    "full",
                    i4.spec_for("smol")["revision"],
                )
        finally:
            lm_A = i4.release_lm(lm_A)
        i4.mem_log("i4d_donor_released")
    donor_stores = [donor_full] + ([extra_store] if extra_store is not None else [])

    derange_maps = []
    for b_i, batch in enumerate(test_batches):
        mapping = i4.wrong_subject_sources_for_batch(
            prompts,
            batch,
            extra_pool_ids=extra_pool,
            seed=i4.WRONG_SUBJ_SEED,
            blocked_subjects=eval_subjects,
        )
        mapping["batch"] = b_i
        derange_maps.append(mapping)
        n_changed = sum(int(s) != int(d) for s, d in zip(mapping["source_ids"], batch))
        print(f"  batch {b_i} WRONG-SUBJ deranged {n_changed}/{len(batch)} extras_used={mapping['extra_ids']}", flush=True)
    used_extras = [i for m in derange_maps for i in m["extra_ids"]]
    i4.assert_extra_subjects_disjoint(prompts, used_extras, eval_subjects, "per-batch WRONG-SUBJ extras")
    print(f"WRONG-SUBJ used extras n={len(used_extras)} globally disjoint from VAL/TEST", flush=True)

    i4.mem_log("i4d_before_recipient")
    lm_B = i4.load_lm("q15", args.batch_size, dtype=i4.recipient_dtype("q15"))
    peak = 0.0
    try:
        i4.assert_bare_off_sink(lm_B, [prompts[i] for i in (test_batches[0][:32])])
        maps = i4.fit_maps(donor_full, donor_bare, recip_full, recip_bare, train_idx, lp)
        i4.mem_log("i4d_maps_fit")
        print(f"  extract bg keys n={len(bg_idx)} layers={len(edit_layers)}", flush=True)
        K_bg = lm_B.extract_mlp_keys([prompts[i] for i in bg_idx], edit_layers)
        i4.mem_log("i4d_kbg")
        aux = {}
        for b_i, batch in enumerate(test_batches):
            aux[b_i] = i4.transfer_side_prompts(lm_B, prompts, batch)
        if not args.fix_wrong_subj:
            aux["dkn"] = i4.transfer_side_prompts(lm_B, prompts, dkn_idx)

        test_runs = {arm: [] for arm in i4.I4D_ARMS}
        for b_i, batch in enumerate(test_batches):
            print(f"  I4d TEST batch {b_i + 1}/{len(test_batches)} n={len(batch)} λ={lam}", flush=True)
            for arm in i4.I4D_ARMS:
                if args.fix_wrong_subj and arm != "WRONG-SUBJ-DONOR":
                    continue
                ckpt_key = f"test_{b_i}_{WRONG_SUBJ_CKPT if arm == 'WRONG-SUBJ-DONOR' else arm}"
                cached = i4.load_ckpt(args.cache_dir, DIRECTION, ckpt_key, family=I4D_FAMILY)
                if cached is not None:
                    scored = cached
                    print(f"    resume {ckpt_key} {scored['overall']['k']}/{scored['overall']['n']}", flush=True)
                else:
                    if arm == "RAND-DIR":
                        tgts = {}
                        for la, lb in lp:
                            current = recip_full.layer(batch, lb)
                            full = maps["full"][lb].map_full(donor_full.layer(batch, la))
                            tgts[lb] = i4.rand_dir_targets(current, full, seed=i4.RAND_DIR_SEED + lb)
                    else:
                        src = derange_maps[b_i]["source_ids"]
                        tgts = {}
                        for la, lb in lp:
                            donor_h = i4.stack_layers_from_stores(donor_stores, src, la)
                            tgts[lb] = maps["full"][lb].map_full(donor_h)
                    scored = apply_arm(
                        lm_B, prompts, batch, tgts, K_bg, edit_layers, lam, ans_q, ranks_q, preserve_idx, aux[b_i]
                    )
                    scored["batch"] = b_i
                    scored["seed"] = int(i4.TEST_SEEDS[b_i])
                    if arm == "WRONG-SUBJ-DONOR":
                        scored["wrong_subject"] = {
                            "source_ids": derange_maps[b_i]["source_ids"],
                            "extra_ids": derange_maps[b_i]["extra_ids"],
                            "extra_records": derange_maps[b_i]["extra_records"],
                        }
                    i4.save_ckpt(args.cache_dir, DIRECTION, ckpt_key, scored, family=I4D_FAMILY)
                    del tgts
                    gc.collect()
                test_runs[arm].append(scored)
                print(f"    {arm} {scored['overall']['k']}/{scored['overall']['n']}={scored['overall']['rate']:.4f}", flush=True)
            rss, _alloc, driver = i4.mem_mb()
            peak = max(peak, rss + driver)
            i4.mem_log(f"i4d_test_batch_{b_i}")

        if args.fix_wrong_subj:
            prior_rand = (((prior.get("i4d") or {}).get("test") or {}).get("arms") or {}).get("RAND-DIR")
            if not prior_rand:
                raise SystemExit("I4d RAND-DIR arrays missing; cannot keep them while fixing WRONG-SUBJ")
            test_runs["RAND-DIR"] = prior_rand["batches"]

        dkn_runs = {}
        if args.fix_wrong_subj:
            prior_dkn = (prior.get("i4d") or {}).get("donor_knows_nothing")
            if not prior_dkn:
                raise SystemExit("I4d DONOR-KNOWS-NOTHING missing; refusing to rerun it")
            dkn_runs["FULL"] = prior_dkn["FULL"]
            dkn_runs["FULL"]["n_dark"] = prior_dkn["n_dark"]
            dkn_runs["FULL"]["n_absent"] = prior_dkn["n_absent"]
            dkn_runs["SHUF"] = prior_dkn["SHUF"]
            dkn_runs["SHUF"]["n_dark"] = prior_dkn["n_dark"]
            dkn_runs["SHUF"]["n_absent"] = prior_dkn["n_absent"]
        else:
          for arm in ("FULL", "SHUF"):
            ckpt_key = f"dkn_{arm}"
            cached = i4.load_ckpt(args.cache_dir, DIRECTION, ckpt_key, family=I4D_FAMILY)
            if cached is not None:
                dkn_runs[arm] = cached
                print(f"    resume {ckpt_key} {cached['overall']['k']}/{cached['overall']['n']}", flush=True)
                continue
            print(f"  DKN {arm} n={len(dkn_idx)} λ={lam}", flush=True)
            tgts = {}
            src_store = dkn_donor if dkn_donor is not None else donor_full
            for la, lb in lp:
                tgts[lb] = maps[arm.lower() if arm == "SHUF" else "full"][lb].map_full(src_store.layer(dkn_idx, la))
            scored = apply_arm(
                lm_B, prompts, dkn_idx, tgts, K_bg, edit_layers, lam, ans_q, ranks_q, preserve_idx, aux["dkn"]
            )
            i4.save_ckpt(args.cache_dir, DIRECTION, ckpt_key, scored, family=I4D_FAMILY)
            dkn_runs[arm] = scored
            del tgts
            gc.collect()
            print(f"    {arm} {scored['overall']['k']}/{scored['overall']['n']}={scored['overall']['rate']:.4f}", flush=True)
            rss, _alloc, driver = i4.mem_mb()
            peak = max(peak, rss + driver)
            i4.mem_log(f"i4d_dkn_{arm}")
    finally:
        for store in (donor_full, donor_bare, recip_full, recip_bare, extra_store, dkn_donor):
            if store is not None:
                store.close()
        maps = None
        K_bg = None
        gc.collect()
        lm_B = i4.release_lm(lm_B)
        i4.mem_log("i4d_recipient_released")

    pooled_new = {arm: pool_runs(test_runs[arm]) for arm in i4.I4D_ARMS}
    pooled_i4c = {arm: i4c_pooled[arm] for arm in ("FULL", "SHUF", "BARE-D") if arm in i4c_pooled}
    batch_ids = pooled_new["RAND-DIR"]["batch_ids"]
    dark_mask = pooled_new["RAND-DIR"]["dark_mask"]
    before_mask = pooled_new["RAND-DIR"]["before_mask"]

    def pair_stats(name_a, hits_a, name_b, hits_b, seed_off):
        hits_a = np.asarray(hits_a)
        hits_b = np.asarray(hits_b)
        return {
            "overall": {
                "mcnemar": i4.mcnemar_exact(hits_a, hits_b),
                "bootstrap": i4.stratified_diff_bootstrap(hits_a, hits_b, batch_ids, seed=i4.SEED + seed_off),
            },
            "dark": stratum_block(hits_a, hits_b, dark_mask, batch_ids, i4.SEED + seed_off + 1),
            "absent": stratum_block(hits_a, hits_b, np.logical_not(np.asarray(dark_mask, dtype=bool)), batch_ids, i4.SEED + seed_off + 2),
            "before_nonempty": stratum_block(hits_a, hits_b, before_mask, batch_ids, i4.SEED + seed_off + 3),
            "pair": [name_a, name_b],
        }

    comparisons = {
        "FULL_vs_RAND-DIR": pair_stats("FULL", pooled_i4c["FULL"]["hits"], "RAND-DIR", pooled_new["RAND-DIR"]["hits"], 110),
        "FULL_vs_WRONG-SUBJ-DONOR": pair_stats("FULL", pooled_i4c["FULL"]["hits"], "WRONG-SUBJ-DONOR", pooled_new["WRONG-SUBJ-DONOR"]["hits"], 120),
        "RAND-DIR_vs_SHUF": pair_stats("RAND-DIR", pooled_new["RAND-DIR"]["hits"], "SHUF", pooled_i4c["SHUF"]["hits"], 130),
        "WRONG-SUBJ-DONOR_vs_SHUF": pair_stats("WRONG-SUBJ-DONOR", pooled_new["WRONG-SUBJ-DONOR"]["hits"], "SHUF", pooled_i4c["SHUF"]["hits"], 140),
        "FULL_minus_RAND-DIR": pair_stats("FULL", pooled_i4c["FULL"]["hits"], "RAND-DIR", pooled_new["RAND-DIR"]["hits"], 150),
        "FULL_minus_WRONG-SUBJ": pair_stats("FULL", pooled_i4c["FULL"]["hits"], "WRONG-SUBJ-DONOR", pooled_new["WRONG-SUBJ-DONOR"]["hits"], 160),
        "BARE-D_minus_RAND-DIR": pair_stats("BARE-D", pooled_i4c["BARE-D"]["hits"], "RAND-DIR", pooled_new["RAND-DIR"]["hits"], 170),
    }

    if args.fix_wrong_subj:
        dkn_block = (prior.get("i4d") or {}).get("donor_knows_nothing")
        if not dkn_block:
            raise SystemExit("I4d DONOR-KNOWS-NOTHING missing after the WRONG-SUBJ fix")
        dkn_full = dkn_block["FULL"]
        dkn_shuf = dkn_block["SHUF"]
    else:
        dkn_full = dkn_runs["FULL"]
        dkn_shuf = dkn_runs["SHUF"]
        dkn_block = {
            "n": len(dkn_idx),
            "ids": dkn_idx,
            "subjects": [prompts[i].subject for i in dkn_idx],
            "case_ids": [int(prompts[i].case_id) for i in dkn_idx],
            "seed": i4.DKN_SEED,
            "n_dark": int(dkn_full["n_dark"]),
            "n_absent": int(dkn_full["n_absent"]),
            "FULL": {k: dkn_full[k] for k in ("overall", "dark", "absent", "before_nonempty", "preservation", "hits", "dark_mask", "before_mask", "n_dark", "n_absent")},
            "SHUF": {k: dkn_shuf[k] for k in ("overall", "dark", "absent", "before_nonempty", "preservation", "hits", "dark_mask", "before_mask", "n_dark", "n_absent")},
            "mcnemar_FULL_vs_SHUF": {
                "overall": i4.mcnemar_exact(dkn_full["hits"], dkn_shuf["hits"]),
                "dark": i4.mcnemar_exact(
                    [h for h, m in zip(dkn_full["hits"], dkn_full["dark_mask"]) if m],
                    [h for h, m in zip(dkn_shuf["hits"], dkn_shuf["dark_mask"]) if m],
                ),
                "absent": i4.mcnemar_exact(
                    [h for h, m in zip(dkn_full["hits"], dkn_full["dark_mask"]) if not m],
                    [h for h, m in zip(dkn_shuf["hits"], dkn_shuf["dark_mask"]) if not m],
                ),
                "before_nonempty": i4.mcnemar_exact(
                    [h for h, m in zip(dkn_full["hits"], dkn_full["before_mask"]) if m],
                    [h for h, m in zip(dkn_shuf["hits"], dkn_shuf["before_mask"]) if m],
                ),
            },
            "FULL_beats_SHUF_overall": bool(
                dkn_full["overall"]["rate"] > dkn_shuf["overall"]["rate"]
                and i4.mcnemar_exact(dkn_full["hits"], dkn_shuf["hits"])["p"] < 0.05
            ),
        }

    rss, _alloc, driver = i4.mem_mb()
    peak = max(peak, rss + driver)
    payload.update(
        {
            "agent_status": "AGENT_COMPLETE",
            "peak_budget_mb": peak,
            "timing": {"wall_sec": time.perf_counter() - wall0},
            "wrong_subject_derange": derange_maps,
            "extra_ids": extra_ids,
            "extra_records": i4.extra_records(prompts, extra_ids),
            "extra_pool_ids": extra_pool,
            "extra_pool_records": i4.extra_records(prompts, extra_pool),
            "extra_pool_disjoint_from_val_test": True,
            "n_eval_subjects_blocked": len(eval_subjects),
            "extra_ids_used": used_extras,
            "extra_ids_used_records": i4.extra_records(prompts, used_extras),
            "test": {
                "arms": pooled_new,
                "i4c_reference_arms": {
                    arm: {
                        "overall": pooled_i4c[arm]["overall"],
                        "dark": pooled_i4c[arm]["dark"],
                        "absent": pooled_i4c[arm]["absent"],
                        "before_nonempty": pooled_i4c[arm]["before_nonempty"],
                        "preservation": pooled_i4c[arm]["preservation"],
                        "hits": pooled_i4c[arm]["hits"],
                    }
                    for arm in ("FULL", "SHUF", "BARE-D")
                },
                "comparisons": comparisons,
                "preservation": {
                    arm: pooled_new[arm]["preservation_batches"] for arm in i4.I4D_ARMS
                },
            },
            "donor_knows_nothing": dkn_block,
        }
    )
    patch_results_i4d(results_path, payload)
    print(f"wrote {results_path} i4d status {payload['agent_status']} peak_mb={peak:.0f}", flush=True)
    print(
        "RAND-DIR {k}/{n} WRONG-SUBJ {k2}/{n2} DKN FULL {dk}/{dn} SHUF {sk}/{sn}".format(
            k=pooled_new["RAND-DIR"]["overall"]["k"],
            n=pooled_new["RAND-DIR"]["overall"]["n"],
            k2=pooled_new["WRONG-SUBJ-DONOR"]["overall"]["k"],
            n2=pooled_new["WRONG-SUBJ-DONOR"]["overall"]["n"],
            dk=dkn_full["overall"]["k"],
            dn=dkn_full["overall"]["n"],
            sk=dkn_shuf["overall"]["k"],
            sn=dkn_shuf["overall"]["n"],
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
