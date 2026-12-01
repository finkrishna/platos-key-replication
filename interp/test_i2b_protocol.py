"""Protocol checks for I2b. No model weights.

    python interp/test_i2b_protocol.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from build_probes_v2 import build_records, build_split
from procrustes import (
    cluster_bootstrap_rates,
    curve_ns,
    nested_prefix_ids,
    saturation_label,
    shared_key_checks,
    transfer_rise,
)


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_records_and_split() -> None:
    records = build_records()
    split = build_split(records)
    i1 = [json.loads(line) for line in open(ROOT / "data" / "probes.jsonl", encoding="utf-8") if line.strip()]
    i1_split = json.loads((ROOT / "data" / "split.json").read_text(encoding="utf-8"))
    got = {row["id"]: row for row in records if row["i1_item"]}
    _assert(set(got) == {row["id"] for row in i1}, "I1 ids are not the template-1 subset")
    for row in i1:
        copy = got[row["id"]]
        for key in ("relation", "template", "subject", "answer"):
            _assert(copy[key] == row[key], f"{row['id']} {key}")
    _assert(700 <= split["counts"]["subjects"] <= 1000, str(split["counts"]))
    _assert(split["counts"]["test"] >= 200, "test floor")
    _assert(split["counts"]["validation"] >= 150, "validation floor")
    fit, val, test = set(split["fit_subjects"]), set(split["validation_subjects"]), set(split["test_subjects"])
    _assert(not (fit & val or fit & test or val & test), "overlap")
    _assert(fit | val | test == {row["subject"] for row in records}, "coverage")
    _assert(set(i1_split["test_subjects"]) <= test, "I1 test moved")
    _assert(not (set(i1_split["fit_subjects"]) & test), "I1 fit moved into test")
    for row in records:
        _assert((row["answer"] == "") == (row["answer_confidence"] == "blank"), row["id"])
        _assert(row["template"].count(row["subject"]) == 1, row["id"])


def test_curve_rules() -> None:
    points = curve_ns(1200)
    _assert(points[0] == 15 and points[-1] == 1200 and 90 in points and 1000 in points, str(points))
    small = curve_ns(40)
    _assert(small == [15, 30, 40] and 90 not in small, str(small))
    rise = transfer_rise(
        [{"n": 90, "rate": 0.10}, {"n": 1000, "rate": 0.21}],
    )
    _assert(rise["holds"] and abs(rise["delta"] - 0.11) < 1e-12, rise)
    flat = transfer_rise([{"n": 90, "rate": 0.20}, {"n": 500, "rate": 0.25}])
    _assert(flat["holds"] is False, flat)
    sat = saturation_label([{"n": 500, "rate": 0.20}, {"n": 1000, "rate": 0.22}])
    _assert(sat["unsaturated"] is True, sat)
    done = saturation_label([{"n": 500, "rate": 0.20}, {"n": 1000, "rate": 0.205}])
    _assert(done["unsaturated"] is False, done)


def test_nested_and_bootstrap_and_bar() -> None:
    ids = [f"id-{i}" for i in range(20)]
    order = nested_prefix_ids(ids, 7)
    _assert(order[:5] == nested_prefix_ids(ids, 7)[:5], "prefix not stable")
    _assert(len(set(order)) == 20, "nested order dropped an id")
    subjects = ["a", "a", "b", "b"]
    hits = {"rotation": [True, False, True, True], "b_lex": [False, False, True, False]}
    one = cluster_bootstrap_rates(subjects, hits, 200, 1)
    two = cluster_bootstrap_rates(subjects, hits, 200, 1)
    _assert(one["rotation_minus_b_lex"] == two["rotation_minus_b_lex"], "bootstrap not reproducible")
    _assert(one["n_clusters"] == 2, one)
    passing = shared_key_checks(0.50, 1.0, 0.20, [0.01, 0.0, 0.02], 0.05)
    _assert(passing["holds"], passing)
    wide = shared_key_checks(0.50, 1.0, 0.20, [0.01, 0.0, 0.02], -0.01)
    _assert(wide["holds"] is False, wide)
    weak = shared_key_checks(0.20, 1.0, 0.05, [0.0, 0.0, 0.0], 0.02)
    _assert(weak["holds"] is False, weak)


def main() -> None:
    test_records_and_split()
    test_curve_rules()
    test_nested_and_bootstrap_and_bar()
    print("test_i2b_protocol passed")


if __name__ == "__main__":
    main()
