"""Unit tests for the I2 Procrustes map. No model downloads.

Run: python interp/test_procrustes.py
"""

from __future__ import annotations

import os
import sys


import numpy as np

from procrustes import (
    apply_map,
    carve_validation,
    fit_procrustes,
    fit_procrustes_rank_k,
    layer_grid,
    orthogonality_error,
    random_orthogonal,
    rate_ci,
)
from stats import wilson_interval


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_orthogonality_and_recovery() -> None:
    rng = np.random.default_rng(0)
    n, d = 200, 32
    Q = random_orthogonal(d, d, rng)
    _assert(orthogonality_error(Q) < 1e-10, f"random Q not orthogonal: {orthogonality_error(Q)}")
    s_true = 1.7
    mu_A = rng.standard_normal(d)
    mu_B = rng.standard_normal(d)
    X = rng.standard_normal((n, d))
    Y = s_true * (X - mu_A) @ Q.T + mu_B
    fitted = fit_procrustes(X, Y)
    _assert(fitted["orthogonality_error"] < 1e-5, f"R not orthogonal to 1e-5: {fitted['orthogonality_error']}")
    _assert(abs(fitted["s"] - s_true) < 1e-8, f"scale {fitted['s']} != {s_true}")
    rec = apply_map(X, fitted)
    _assert(float(np.max(np.abs(rec - Y))) < 1e-8, "mapped keys do not recover Y")
    # Rotation recovery up to the Procrustes solution: apply R to centered X.
    _assert(float(np.max(np.abs(fitted["R"] - Q))) < 1e-8, f"R not recovered, max abs {np.max(np.abs(fitted['R'] - Q))}")


def test_rectangular() -> None:
    rng = np.random.default_rng(1)
    n, d_a, d_b = 120, 16, 40
    Q = random_orthogonal(d_b, d_a, rng)
    _assert(orthogonality_error(Q) < 1e-10, "rectangular Q not semi-orthogonal")
    s_true = 0.4
    mu_A = rng.standard_normal(d_a)
    mu_B = rng.standard_normal(d_b)
    X = rng.standard_normal((n, d_a))
    Y = s_true * (X - mu_A) @ Q.T + mu_B
    fitted = fit_procrustes(X, Y)
    _assert(fitted["R"].shape == (d_b, d_a), fitted["R"].shape)
    _assert(fitted["orthogonality_error"] < 1e-5, fitted["orthogonality_error"])
    _assert(abs(fitted["s"] - s_true) < 1e-8, fitted["s"])
    rec = apply_map(X, fitted)
    _assert(float(np.max(np.abs(rec - Y))) < 1e-8, "rectangular recovery failed")
    _assert(float(np.max(np.abs(fitted["R"] - Q))) < 1e-8, "rectangular R not recovered")


def test_rank_k_full_matches() -> None:
    rng = np.random.default_rng(2)
    X = rng.standard_normal((80, 24))
    Q = random_orthogonal(24, 24, rng)
    Y = 1.1 * (X - X.mean(0)) @ Q.T + rng.standard_normal(24)
    full = fit_procrustes(X, Y)
    as_k = fit_procrustes_rank_k(X, Y, k=256)
    _assert(as_k["k_used"] == min(80, 24), as_k["k_used"])
    rec_full = apply_map(X, full)
    rec_k = apply_map(X, as_k)
    _assert(float(np.max(np.abs(rec_full - rec_k))) < 1e-8, "k=full should match the untruncated map")


def test_layer_grid_includes_zero_and_last() -> None:
    g = layer_grid(28, 10)
    _assert(g[0] == 0, g)
    _assert(g[-1] == 27, g)
    _assert(len(g) <= 10, g)
    g24 = layer_grid(24, 10)
    _assert(g24[0] == 0 and g24[-1] == 23, g24)
    _assert(layer_grid(8, 10) == list(range(8)), layer_grid(8, 10))


def test_carve_and_wilson() -> None:
    fit = [f"s{i}" for i in range(71)]
    carved = carve_validation(fit, seed=1, fraction=0.2)
    _assert(len(carved["validation_subjects"]) == 14, len(carved["validation_subjects"]))
    _assert(len(carved["map_fit_subjects"]) == 57, len(carved["map_fit_subjects"]))
    _assert(set(carved["validation_subjects"]).isdisjoint(carved["map_fit_subjects"]), "overlap")
    _assert(set(carved["validation_subjects"]) | set(carved["map_fit_subjects"]) == set(fit), "missing")
    p, lo, hi = wilson_interval(8, 10)
    _assert(p == 0.8, p)
    _assert(lo is not None and hi is not None and lo < 0.8 < hi, (lo, hi))
    payload = rate_ci([True, True, False])
    _assert(payload["k"] == 2 and payload["n"] == 3, payload)
    empty = wilson_interval(0, 0)
    _assert(empty == (None, None, None), empty)


def main() -> None:
    test_orthogonality_and_recovery()
    test_rectangular()
    test_rank_k_full_matches()
    test_layer_grid_includes_zero_and_last()
    test_carve_and_wilson()
    print("test_procrustes passed", flush=True)


if __name__ == "__main__":
    sys.exit(main())
