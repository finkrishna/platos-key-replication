#!/usr/bin/env python3
"""Recompute the statistics quoted in README.md from results/*.json.

CPU only. No model weights. Prints PASS, FAIL, or EXTERNAL per claim.
Exit 0 when every claim is PASS or EXTERNAL.

Rounding used for a quoted one-decimal percent is round(rate * 100, 1).
An integer percent is round(rate * 100). A "≤ 3%" control claim uses that
integer percent. Bootstrap intervals are percentile 2.5/97.5 of the same
stratified resample as interp/run_i4.py:stratified_diff_bootstrap
(seed 20261130 + 99, 1000 draws). McNemar p-values are the two-sided exact
test in interp/run_i4.py:mcnemar_exact.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261130  # interp/run_i4.py SEED


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name / "results.json").read_text(encoding="utf-8"))


def pct1(rate: float) -> float:
    return round(float(rate) * 100.0, 1)


def pct0(rate: float) -> int:
    return int(round(float(rate) * 100.0))


def kn(block: dict) -> float:
    return int(block["k"]) / int(block["n"])


def mcnemar_exact(a, b) -> float:
    a = [bool(x) for x in a]
    b = [bool(x) for x in b]
    n01 = sum((not x) and y for x, y in zip(a, b))
    n10 = sum(x and (not y) for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, p))


def stratified_diff_bootstrap(hits_a, hits_b, batch_ids, n_boot=1000, seed=SEED + 99) -> dict:
    hits_a = np.asarray(hits_a, dtype=np.float64)
    hits_b = np.asarray(hits_b, dtype=np.float64)
    batch_ids = np.asarray(batch_ids)
    groups = {int(g): np.where(batch_ids == g)[0] for g in sorted(set(batch_ids.tolist()))}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = []
        for _g, rows in groups.items():
            draw = rng.choice(rows, size=len(rows), replace=True)
            idx.extend(draw.tolist())
        idx = np.asarray(idx)
        diffs.append(float(hits_a[idx].mean() - hits_b[idx].mean()))
    arr = np.asarray(diffs)
    return {
        "low": float(np.percentile(arr, 2.5)),
        "high": float(np.percentile(arr, 97.5)),
        "mean": float(arr.mean()),
    }


class Report:
    def __init__(self) -> None:
        self.failed = 0
        self.external = 0
        self.passed = 0

    def emit(self, status: str, name: str, detail: str) -> None:
        print(f"{status}  {name}: {detail}")
        if status == "PASS":
            self.passed += 1
        elif status == "EXTERNAL":
            self.external += 1
        else:
            self.failed += 1

    def check(self, name: str, ok: bool, detail: str) -> None:
        self.emit("PASS" if ok else "FAIL", name, detail)


def near(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def load_json(*parts: str):
    path = ROOT.joinpath(*parts)
    return json.loads(path.read_text(encoding="utf-8"))


def cohen_kappa(a, b) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    po = float((a == b).mean())
    pa = float(a.mean())
    pb = float(b.mean())
    pe = pa * pb + (1.0 - pa) * (1.0 - pb)
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


def share_bootstrap(full, bare, rand, groups, seed=20261229, n_boot=1000) -> dict:
    """(bare − rand) / (full − rand), stratified by batch. Same draw as qc/i7_recompute.py."""
    full = np.asarray(full, dtype=np.float64)
    bare = np.asarray(bare, dtype=np.float64)
    rand = np.asarray(rand, dtype=np.float64)
    groups = np.asarray(groups)
    cells = [np.where(groups == v)[0] for v in sorted(set(groups.tolist()))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(cell, size=len(cell), replace=True) for cell in cells])
        den = full[idx].mean() - rand[idx].mean()
        if abs(den) < 1e-12:
            continue
        values.append((bare[idx].mean() - rand[idx].mean()) / den)
    arr = np.asarray(values)
    return {"low": float(np.percentile(arr, 2.5)), "high": float(np.percentile(arr, 97.5))}


def check_i6_i7(out: Report, readme: str) -> None:
    i6 = load_json("results", "i6", "results.json")
    prereg = []
    val_gaps = []
    for name, direction in i6["directions"].items():
        if not direction.get("pre_registered_reading_applies"):
            continue
        val_gaps.append(round(float(direction["val_argmax"]["gap"]) * 100))
        for reading in direction["readings"]:
            prereg.append(reading)
    ratios = sorted(round(float(r["ratio"]) * 100) for r in prereg)
    leaks = [(int(r["leak_k"]), int(r["n"])) for r in prereg]
    labels = {r["label"] for r in prereg}
    out.check(
        "i6_cross_model_ratio_93_to_98",
        ratios == [93, 97, 98] and "93–98%" in readme and labels == {"identity_sufficient"},
        f"rounded mismatched/matched percents {ratios}, labels {labels}",
    )
    out.check(
        "i6_source_leak_at_most_1_of_325",
        leaks == [(0, 325), (1, 325), (1, 325)] and "1 of 325" in readme,
        f"source-answer leaks {leaks}",
    )
    test_gaps = []
    for name in ("q15_to_smol", "smol_to_q15"):
        direction = i6["directions"][name]
        for cell in direction["test_cells"]:
            if "arms" not in cell:
                continue
            matched = cell["arms"]["MATCHED"]["HIT"]
            mismatched = cell["arms"]["MISMATCHED"]["HIT"]
            gap = (int(matched["k"]) - int(mismatched["k"])) / int(matched["n"])
            test_gaps.append(round(gap * 100.0, 1))
    out.check(
        "i6_val_gaps_16_to_18_test_gaps_1_5_to_3",
        sorted(val_gaps) == [16, 18]
        and test_gaps == [1.5, 1.5, 3.1]
        and "16–18" in readme
        and "1.5–3" in readme,
        f"validation gaps {val_gaps} points, test gaps {test_gaps} points",
    )
    part_b = i6["part_b"]["summary"]
    by_source = i6["part_b_by_source"]["counterfact_other"]
    cos = load_json("results", "qc", "i6-round2.json")["part_b_compare_full"]["overall"]["mean_cosine"]
    out.check(
        "i6_part_b_fallback_272_of_300_cos_0.94",
        int(part_b["n_template_X_is"]) == 272
        and int(part_b["n"]) == 300
        and round(float(cos), 2) == 0.94
        and "272 of the 300" in readme
        and "0.94" in readme,
        f"X-is fallback {part_b['n_template_X_is']}/{part_b['n']}, mean cosine {cos:.4f}",
    )
    out.check(
        "i6_part_b_genuine_other_relation_7_vs_8",
        int(by_source["n"]) == 28
        and int(by_source["DONOR-OTHER-REL_k"]) == 7
        and int(by_source["BARE-D_k"]) == 8
        and "recovered 7" in readme
        and "recovered 8" in readme,
        f"genuine other-relation donors {by_source['DONOR-OTHER-REL_k']}/28, bare donor {by_source['BARE-D_k']}/28",
    )

    stage1 = load_json("results", "i7", "stage1_v2.json")
    i7c = load_json("results", "i7", "i7c_results.json")
    gate = load_json("results", "i7", "results.json")["stage0_gate"]
    out.check(
        "i7_stage0_33_vs_reported_39_within_8pp",
        float(gate["full_rate"]) == 0.33
        and "full_within_8pp_of_0.390" in gate
        and abs(0.33 - 0.39) <= 0.08
        and "33%" in readme
        and "39%" in readme,
        f"stage 0 full rate {gate['full_rate']}, gate reference 0.390",
    )

    quoted_ratios = {
        "mistral_to_qwen": (0.99, 1.00),
        "qwen_to_mistral": (0.79, 0.90),
    }
    for name, (rot_q, bare_q) in quoted_ratios.items():
        swap = stage1["directions"][name]["swap"]
        rot = round(float(swap["rotation_over_self_swap"]["point"]), 2)
        bare = round(float(swap["blex_nl_over_self_swap"]["point"]), 2)
        fit_n = int(swap["fit_n"])
        out.check(
            f"i7_swap_{name}_{rot_q:.2f}_and_{bare_q:.2f}",
            rot == rot_q and bare == bare_q and fit_n == 2157 and "2,157" in readme,
            f"rotation/self {rot:.2f}, bare/self {bare:.2f}, fit {fit_n}",
        )

    q_to_m = stage1["directions"]["qwen_to_mistral"]
    sweep = [int(q_to_m["lambda_sweep_val"][lam]["overall"]["k"]) for lam in ("0.5", "2.0", "5.0", "20.0")]
    out.check(
        "i7_qwen_to_mistral_lambda_tie_33_of_100",
        sweep == [33, 33, 33, 33]
        and float(q_to_m["lambda_selected"]) == 5.0
        and "33 of 100" in readme,
        f"VAL FULL hits by λ {sweep}, selected {q_to_m['lambda_selected']}",
    )

    expected_arms = {
        "mistral_to_qwen": {"SHUF": 7.7, "SELF-BARE": 8.0, "RAND-DIR": 10.7, "WRONG": 10.3, "BARE-D": 30.7, "FULL": 33.7},
        "qwen_to_mistral": {"SHUF": 20.7, "SELF-BARE": 6.3, "RAND-DIR": 17.3, "WRONG": 19.3, "BARE-D": 28.0, "FULL": 35.3},
    }
    for name, expected in expected_arms.items():
        test = stage1["directions"][name]["test"]
        wrong = i7c["directions"][name]["test"]["WRONG-SUBJ-DONOR"]["overall"]
        shown = {
            "SHUF": pct1(kn(test["SHUF"]["overall"])),
            "SELF-BARE": pct1(kn(test["SELF-BARE"]["overall"])),
            "RAND-DIR": pct1(kn(test["RAND-DIR"]["overall"])),
            "WRONG": pct1(kn(wrong)),
            "BARE-D": pct1(kn(test["BARE-D"]["overall"])),
            "FULL": pct1(kn(test["FULL"]["overall"])),
        }
        present = all(f"{value:.1f}%" in readme for value in shown.values())
        beats = int(test["FULL"]["overall"]["k"]) > int(test["RAND-DIR"]["overall"]["k"]) and int(test["FULL"]["overall"]["k"]) > int(wrong["k"])
        out.check(
            f"i7_imprint_arms_{name}",
            shown == expected and present and beats and all(block["n"] == 300 for block in (
                test["FULL"]["overall"], test["RAND-DIR"]["overall"], wrong,
            )),
            f"{shown}",
        )
        full_h = test["FULL"]["hits"]
        bare_h = test["BARE-D"]["hits"]
        rand_h = test["RAND-DIR"]["hits"]
        batches = test["FULL"]["batch_ids"]
        share = (sum(bare_h) - sum(rand_h)) / (sum(full_h) - sum(rand_h))
        boot = share_bootstrap(full_h, bare_h, rand_h, batches)
        if name == "mistral_to_qwen":
            ok = pct0(share) == 87 and round(boot["low"], 2) == 0.71 and round(boot["high"], 2) == 1.05
            detail = "87% CI 0.71–1.05"
        else:
            ok = pct0(share) == 59 and round(boot["low"], 2) == 0.36 and round(boot["high"], 2) == 0.78
            detail = "59% CI 0.36–0.78"
        out.check(
            f"i7_bare_share_{name}",
            ok and "87%" in readme and "59%" in readme and "0.71–1.05" in readme and "0.36–0.78" in readme,
            f"share {share:.4f}, bootstrap [{boot['low']:.4f}, {boot['high']:.4f}] ({detail})",
        )

    absent = stage1["directions"]["mistral_to_qwen"]["test"]
    out.check(
        "i7_absent_28_of_105_controls_0_bare_24",
        absent["FULL"]["absent"]["k"] == 28
        and absent["FULL"]["absent"]["n"] == 105
        and absent["SHUF"]["absent"]["k"] == 0
        and absent["RAND-DIR"]["absent"]["k"] == 0
        and absent["BARE-D"]["absent"]["k"] == 24
        and "28 of 105" in readme
        and "recovered 24" in readme,
        "FULL 28/105, shuffled 0, random push 0, bare donor 24",
    )

    for name in ("mistral_to_qwen", "qwen_to_mistral"):
        dkn = stage1["directions"][name]["DONOR-KNOWS-NOTHING"]
        p = mcnemar_exact(dkn["FULL"]["hits"], dkn["SHUF"]["hits"])
        out.check(
            f"i7_donor_does_not_know_{name}",
            int(dkn["n"]) == 100 and p > 0.05 and "not proof of zero" in readme,
            f"n={dkn['n']}, FULL {dkn['FULL']['overall']['k']}/100 vs SHUF {dkn['SHUF']['overall']['k']}/100, p={p:.4f}",
        )

    rerun = load_json("results", "qc", "i7-kaggle-qc-rerun.json")
    manifest = load_json("results", "i7", "manifest.json")
    producer = stage1["directions"]["mistral_to_qwen"]["test"]
    facts = manifest["directions"]["mistral_to_qwen"]["test_batches"][0]
    order = [i for i, batch in enumerate(producer["FULL"]["batch_ids"]) if int(batch) == 0]
    case_ids = [int(facts[j]["case_id"]) for j in range(len(facts))]
    dataset_ids = [int(producer["FULL"]["ids"][i]) for i in order]
    joined = dataset_ids == [int(fact["dataset_index"]) for fact in facts]
    expected_kappa = {"FULL": (34, 34, 0.96), "BARE-D": (29, 27, 0.85), "RAND-DIR": (8, 6, 0.69)}
    for arm, (rerun_k, prod_k, quoted) in expected_kappa.items():
        prod_hits = [bool(producer[arm]["hits"][i]) for i in order]
        rerun_hits = [bool(rerun["arms"][arm]["hits"][str(case_id)]["hit"]) for case_id in case_ids]
        kappa = cohen_kappa(rerun_hits, prod_hits)
        out.check(
            f"i7_rerun_{arm}_kappa_{quoted:.2f}",
            joined and sum(rerun_hits) == rerun_k and sum(prod_hits) == prod_k and round(kappa, 2) == quoted,
            f"rerun {sum(rerun_hits)} vs saved {sum(prod_hits)}, κ {kappa:.3f}",
        )

    hours = load_json("results", "i7", "results.json")["gpu_hours"]
    rerun_sec = float(rerun["elapsed_seconds"])
    device_hours = float(hours["total_device_hours"]) + 2.0 * rerun_sec / 3600.0
    out.check(
        "i7_gpu_about_10_7_of_20_device_hours",
        round(device_hours, 1) == 10.7
        and int(hours["budget_device_hours"]) == 20
        and "10.7 of the 20" in readme,
        f"producer {hours['total_device_hours']:.4f} plus rerun {2.0 * rerun_sec / 3600.0:.4f} = {device_hours:.4f}",
    )


def main() -> int:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    i2 = load("i2")
    i2b = load("i2b")
    i3 = load("i3")
    i4 = load("i4")
    out = Report()

    probes = i2b["n_probe_rows"]
    subjects = i2b["split_counts"]["subjects"]
    out.check(
        "probes_and_subjects",
        probes == 5847 and subjects == 781 and "5,800" in readme and "781" in readme,
        f"{probes} probes (about 5,800), {subjects} subjects",
    )

    fit = {name: i2b["directions"][name]["test_selected"]["n_fit"] for name in ("P2_q15_to_smol", "P2_smol_to_q15")}
    out.check(
        "fit_size_3219",
        set(fit.values()) == {3219} and "3,219" in readme,
        f"n_map_fit {fit}",
    )

    dims = (i2b["models"]["q15"]["hidden_size"], i2b["models"]["smol"]["hidden_size"])
    out.check(
        "hidden_sizes_1500_to_2000",
        dims == (1536, 2048),
        f"q15 hidden {dims[0]}, smol hidden {dims[1]} (article: 1,500–2,000)",
    )

    def arm(direction: str, key: str) -> dict:
        return i2b["directions"][direction]["test_selected"][key]

    q_to_s = arm("P2_q15_to_smol", "rotation")
    s_to_q = arm("P2_smol_to_q15", "rotation")
    ceil_s = arm("P2_q15_to_smol", "self_swap")
    ceil_q = arm("P2_smol_to_q15", "self_swap")
    out.check("qwen_to_smol_rotation_60.7", pct1(kn(q_to_s)) == 60.7, f"{q_to_s['k']}/{q_to_s['n']} = {pct1(kn(q_to_s))}%")
    out.check("smol_to_qwen_rotation_45.1", pct1(kn(s_to_q)) == 45.1, f"{s_to_q['k']}/{s_to_q['n']} = {pct1(kn(s_to_q))}%")
    out.check("smol_ceiling_86.8", pct1(kn(ceil_s)) == 86.8, f"{ceil_s['k']}/{ceil_s['n']} = {pct1(kn(ceil_s))}%")
    out.check("qwen_ceiling_79.8", pct1(kn(ceil_q)) == 79.8, f"{ceil_q['k']}/{ceil_q['n']} = {pct1(kn(ceil_q))}%")

    shares = (kn(q_to_s) / kn(ceil_s), kn(s_to_q) / kn(ceil_q))
    out.check(
        "rotation_is_56_to_70_percent_of_ceiling",
        pct0(shares[0]) == 70 and pct0(shares[1]) == 56,
        f"{pct0(shares[1])}% and {pct0(shares[0])}% of the two ceilings",
    )

    control_rates = []
    for direction in ("P2_q15_to_smol", "P2_smol_to_q15"):
        for key in ("C1_random_orthogonal", "C2_shuffled_pairs", "C3_random_same_norm"):
            control_rates.append(kn(arm(direction, key)))
    control_pct = [pct0(rate) for rate in control_rates]
    out.check(
        "unprefixed_controls_at_most_3pct",
        max(control_pct) <= 3,
        f"integer percents {control_pct}; max rate {max(control_rates):.4f} rounds to {max(control_pct)}%",
    )

    small = []
    small_n = []
    for direction in ("P2_q15_to_smol", "P2_smol_to_q15"):
        block = i2["directions"][direction]
        rotation = block["test_selected"]["rotation"]
        small.append(pct0(kn(rotation)))
        small_n.append(int(block["n_map_fit"]))
    out.check(
        "first_attempt_60_to_90_examples_got_9_to_12",
        small == [9, 12] and all(60 <= n <= 90 for n in small_n),
        f"I2 n_map_fit {small_n}, integer-percent test rotation {small}",
    )

    def i3_rate(direction: str, *keys) -> dict:
        node = i3["directions"][direction]
        for key in keys:
            node = node[key]
        return node

    nl_s = i3_rate("P2_q15_to_smol", "robustness_nl_full", "rotation")
    nl_q = i3_rate("P2_smol_to_q15", "robustness_nl_full", "rotation")
    bare_s = i3_rate("P2_q15_to_smol", "b_lex_none")
    bare_q = i3_rate("P2_smol_to_q15", "b_lex_none")
    lex_s = i3_rate("P2_q15_to_smol", "b_lex_nl")
    lex_q = i3_rate("P2_smol_to_q15", "b_lex_nl")
    out.check("nl_rotation_68.8_and_58.8", pct1(kn(nl_s)) == 68.8 and pct1(kn(nl_q)) == 58.8, f"{pct1(kn(nl_s))}, {pct1(kn(nl_q))}")
    out.check("bare_none_37.3_and_40.7", pct1(kn(bare_s)) == 37.3 and pct1(kn(bare_q)) == 40.7, f"{pct1(kn(bare_s))}, {pct1(kn(bare_q))}")
    out.check("bare_nl_82.4_and_75.1", pct1(kn(lex_s)) == 82.4 and pct1(kn(lex_q)) == 75.1, f"{pct1(kn(lex_s))}, {pct1(kn(lex_q))}")

    overall_gaps = (kn(ceil_s) - kn(lex_s), kn(ceil_q) - kn(lex_q))
    out.check(
        "bare_nl_within_about_5_points_of_ceiling",
        all(0.04 <= gap <= 0.06 for gap in overall_gaps),
        f"ceiling minus newline bare: {overall_gaps[0]*100:.1f} and {overall_gaps[1]*100:.1f} points",
    )
    single_s = i3_rate("P2_q15_to_smol", "single_token_A")
    single_q = i3_rate("P2_smol_to_q15", "single_token_A")
    single_gaps = (
        kn(single_s["self_swap"]) - kn(single_s["b_lex_nl"]),
        kn(single_q["self_swap"]) - kn(single_q["b_lex_nl"]),
    )
    out.check(
        "single_token_gap_5_to_8_points",
        pct0(single_gaps[0]) == 8 and pct0(single_gaps[1]) == 5,
        f"{single_gaps[0]*100:.1f} and {single_gaps[1]*100:.1f} points",
    )

    pooled = i4["directions"]["smol_to_q15"]["test_pooled"]
    table = {
        "SHUF": pooled["SHUF"]["overall"],
        "SELF-BARE": pooled["SELF-BARE"]["overall"],
        "RAND-DIR": i4["i4d"]["test"]["arms"]["RAND-DIR"]["overall"],
        "WRONG-SUBJ-DONOR": i4["i4d"]["test"]["arms"]["WRONG-SUBJ-DONOR"]["overall"],
        "BARE-D": pooled["BARE-D"]["overall"],
        "FULL": pooled["FULL"]["overall"],
    }
    expected = {
        "SHUF": 8.7,
        "SELF-BARE": 13.7,
        "RAND-DIR": 16.3,
        "WRONG-SUBJ-DONOR": 20.0,
        "BARE-D": 26.7,
        "FULL": 33.7,
    }
    shown = {name: pct1(kn(block)) for name, block in table.items()}
    out.check(
        "imprint_recovery_table",
        shown == expected and all(block["n"] == 300 for block in table.values()),
        f"{shown} on n=300",
    )

    full_hits = pooled["FULL"]["hits"]
    bare_hits = pooled["BARE-D"]["hits"]
    rand_hits = i4["i4d"]["test"]["arms"]["RAND-DIR"]["hits"]
    wrong_hits = i4["i4d"]["test"]["arms"]["WRONG-SUBJ-DONOR"]["hits"]
    batches = pooled["FULL"]["batch_ids"]
    # Seed offsets match interp/run_i4d.py pair_stats calls (110 is unused here;
    # 150 and 160 are the FULL-minus-control intervals quoted in the article).
    # FULL minus BARE-D is the I4c bootstrap, which uses the default seed.
    boot_rand = stratified_diff_bootstrap(full_hits, rand_hits, batches, seed=SEED + 150)
    boot_wrong = stratified_diff_bootstrap(full_hits, wrong_hits, batches, seed=SEED + 160)
    boot_bare = stratified_diff_bootstrap(full_hits, bare_hits, batches)
    out.check(
        "full_minus_random_17_points_ci_12_23",
        pct0(kn(table["FULL"]) - kn(table["RAND-DIR"])) == 17
        and pct0(boot_rand["low"]) == 12
        and pct0(boot_rand["high"]) == 23,
        f"gap {pct1(kn(table['FULL']) - kn(table['RAND-DIR']))} points, bootstrap [{boot_rand['low']:.4f}, {boot_rand['high']:.4f}]",
    )
    out.check(
        "full_minus_wrong_subject_14_points_ci_8_20",
        pct0(kn(table["FULL"]) - kn(table["WRONG-SUBJ-DONOR"])) == 14
        and pct0(boot_wrong["low"]) == 8
        and pct0(boot_wrong["high"]) == 20,
        f"gap {pct1(kn(table['FULL']) - kn(table['WRONG-SUBJ-DONOR']))} points, bootstrap [{boot_wrong['low']:.4f}, {boot_wrong['high']:.4f}]",
    )
    bare_points = pct0(kn(table["BARE-D"]) - kn(table["RAND-DIR"]))
    full_points = pct0(kn(table["FULL"]) - kn(table["RAND-DIR"]))
    out.check(
        "bare_donor_is_10_of_the_17_points",
        bare_points == 10 and full_points == 17,
        f"bare-minus-random {bare_points} of full-minus-random {full_points}",
    )
    out.check(
        "full_question_adds_7_points_ci_2_12",
        pct0(kn(table["FULL"]) - kn(table["BARE-D"])) == 7
        and pct0(boot_bare["low"]) == 2
        and pct0(boot_bare["high"]) == 12,
        f"gap {pct1(kn(table['FULL']) - kn(table['BARE-D']))} points, bootstrap [{boot_bare['low']:.4f}, {boot_bare['high']:.4f}]",
    )

    pres = [kn(batch["preservation"]) for batch in pooled["FULL"]["batches"]]
    out.check(
        "qwen_keeps_92_to_95_percent",
        min(pres) >= 0.92 and max(pres) <= 0.95,
        "FULL preservation batches " + ", ".join(f"{rate*100:.1f}%" for rate in pres),
    )
    absent = pooled["FULL"]["absent"]
    out.check("absent_facts_5_of_28", absent["k"] == 5 and absent["n"] == 28, f"{absent['k']}/{absent['n']}")

    dkn = i4["i4d"]["donor_knows_nothing"]
    dkn_p = mcnemar_exact(dkn["FULL"]["hits"], dkn["SHUF"]["hits"])
    out.check(
        "donor_knows_nothing_4_vs_1_p_0.38",
        dkn["FULL"]["overall"]["k"] == 4
        and dkn["FULL"]["overall"]["n"] == 100
        and dkn["SHUF"]["overall"]["k"] == 1
        and dkn["SHUF"]["overall"]["n"] == 100
        and round(dkn_p, 2) == 0.38,
        f"{dkn['FULL']['overall']['k']}/100 vs {dkn['SHUF']['overall']['k']}/100, McNemar p={dkn_p:.4f}",
    )

    def share(full: float, bare: float, shuf: float) -> float:
        return (bare - shuf) / (full - shuf)

    old = i4["superseded_i4"]["reading"]
    new = i4["readings"]["smol_to_q15"]
    old_share = share(old["FULL"], old["BARE-D"], old["SHUF"])
    new_share = share(new["FULL"], new["BARE-D"], new["SHUF"])
    out.check(
        "identity_share_moved_57_to_72",
        pct0(old_share) == 57 and pct0(new_share) == 72,
        f"before split fix {old_share:.3f}, after {new_share:.3f}",
    )
    leaky = i4["i4d"]["superseded_wrong_subj_leaky"]["arm"]["overall"]
    clean = table["WRONG-SUBJ-DONOR"]
    out.check(
        "wrong_subject_control_19.0_to_20.0",
        pct1(kn(leaky)) == 19.0 and pct1(kn(clean)) == 20.0,
        f"leaky {leaky['k']}/{leaky['n']} = {pct1(kn(leaky))}%, clean {clean['k']}/{clean['n']} = {pct1(kn(clean))}%",
    )

    leak_smol = i4["recipient_gap"]["q15_to_smol"]["arms"]["FULL"]["first_layer_bg_leak"]
    leak_qwen = i4["recipient_gap"]["smol_to_q15"]["arms"]["FULL"]["first_layer_bg_leak"]
    out.check(
        "first_layer_leak_0.77_vs_0.05",
        round(leak_smol, 2) == 0.77 and round(leak_qwen, 2) == 0.05,
        f"stored first-layer background leak {leak_smol:.4f} on SmolLM2 and {leak_qwen:.4f} on Qwen (activations are not shipped)",
    )

    gate = i4["directions"]["q15_to_smol"]["sanity_gate"]["by_lambda"]
    before = i4["directions"]["q15_to_smol"]["preservation_before_edit"]
    after_zero = all(int(row["k"]) == 0 and int(row["n"]) == 200 for row in gate.values())
    out.check(
        "smol_edit_200_before_0_after",
        before["k"] == 200 and before["n"] == 200 and after_zero,
        f"before {before['k']}/{before['n']}; every λ preservation is 0/200",
    )

    qc_step7 = json.loads((ROOT / "results" / "qc" / "i34-qc-step7-batch1.json").read_text(encoding="utf-8"))
    kappas = {name: float(qc_step7["arms"][name]["agreement"]["cohen_kappa"])
              for name in ("FULL", "BARE-D", "SELF-BARE")}
    quoted = all(token in readme for token in ("0.95", "0.90", "1.0")) and "κ" in readme
    out.check(
        "cohen_kappa_0.95_0.90_1.0",
        quoted and round(kappas["FULL"], 2) == 0.95
        and round(kappas["BARE-D"], 2) == 0.90
        and round(kappas["SELF-BARE"], 1) == 1.0,
        f"CPU fp32 vs producer MPS fp16, TEST batch 1: FULL {kappas['FULL']:.3f}, BARE-D {kappas['BARE-D']:.3f}, SELF-BARE {kappas['SELF-BARE']:.3f}",
    )

    check_i6_i7(out, readme)
    print(f"\n{out.passed} PASS, {out.external} EXTERNAL, {out.failed} FAIL")
    return 0 if out.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
