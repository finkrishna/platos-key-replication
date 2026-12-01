"""Small numeric helpers. No model calls."""

from __future__ import annotations

import math

import numpy as np


def rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks for ties, 1-based, mergesort for stability."""
    x = np.asarray(values, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        average = 0.5 * ((i + 1) + (j + 1))
        ranks[order[i : j + 1]] = average
        i = j + 1
    return ranks


def spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    """Spearman rank correlation, or None when either side has no variation."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape or a.size < 2:
        return None
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    if float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    ra = rankdata(a)
    rb = rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = math.sqrt(float((ra * ra).sum()) * float((rb * rb).sum()))
    if denom == 0.0:
        return None
    return float((ra * rb).sum() / denom)


def strictly_first(scores: np.ndarray, index: int) -> bool:
    """True when `index` is the unique maximum."""
    scores = np.asarray(scores, dtype=np.float64)
    best = float(np.max(scores))
    if not math.isfinite(best):
        return False
    return float(scores[index]) == best and int(np.sum(scores == best)) == 1


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None, float | None]:
    """Wilson score interval for a binomial proportion. `z` defaults to ~1.96 (95%)."""
    if n <= 0:
        return None, None, None
    if k < 0 or k > n:
        raise ValueError(f"k={k} outside [0, n={n}]")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    return float(p), float(lo), float(hi)


def tied_first(scores: np.ndarray, index: int) -> bool:
    """True when nothing is strictly greater than `index`."""
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores[index]):
        return False
    return bool(np.sum(scores > scores[index]) == 0)
