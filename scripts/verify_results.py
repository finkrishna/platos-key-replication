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

    print(f"\n{out.passed} PASS, {out.external} EXTERNAL, {out.failed} FAIL")
    return 0 if out.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
