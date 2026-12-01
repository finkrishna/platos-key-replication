"""Orthogonal Procrustes (plus one scale) for cross-model residual keys.

Matrices are stored with one row per item. The rotation R is (d_B, d_A) so that
mapped = s * R @ (z_A - mu_A) + mu_B. SVD and the map live in float64.
"""

from __future__ import annotations

import numpy as np

from stats import wilson_interval


def layer_grid(n_layers: int, n_points: int = 10) -> list[int]:
    """About `n_points` evenly spaced decoder indices, always including 0 and the last layer."""
    if n_layers <= 0:
        raise ValueError("n_layers must be positive")
    n_points = max(1, min(int(n_points), n_layers))
    raw = np.round(np.linspace(0, n_layers - 1, n_points)).astype(int)
    return [int(i) for i in dict.fromkeys(raw.tolist())]


def layer_label(index: int, n_layers: int) -> str:
    return f"index {index} (block {index + 1}), depth {(index + 1) / n_layers:.6g}"


def orthogonality_error(R: np.ndarray) -> float:
    """Max abs deviation of R from a (semi-)orthogonal matrix.

    If d_B >= d_A, columns are orthonormal (R.T @ R ~ I). Otherwise rows are.
    """
    R = np.asarray(R, dtype=np.float64)
    d_b, d_a = R.shape
    if d_a <= d_b:
        gram = R.T @ R
        ident = np.eye(d_a, dtype=np.float64)
    else:
        gram = R @ R.T
        ident = np.eye(d_b, dtype=np.float64)
    return float(np.max(np.abs(gram - ident)))


def random_orthogonal(d_out: int, d_in: int, rng: np.random.Generator) -> np.ndarray:
    """Thin SVD of a Gaussian matrix: a Haar-like (semi-)orthogonal (d_out, d_in) map."""
    G = rng.standard_normal((d_out, d_in)).astype(np.float64)
    U, _s, Vt = np.linalg.svd(G, full_matrices=False)
    return U @ Vt


def fit_procrustes(Z_A: np.ndarray, Z_B: np.ndarray) -> dict:
    """Center, take R = U V^T from the thin SVD of Z_B^T Z_A, s = ||Z̃_B||_F / ||Z̃_A||_F."""
    A = np.asarray(Z_A, dtype=np.float64)
    B = np.asarray(Z_B, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("Z_A and Z_B must be 2-D")
    if A.shape[0] != B.shape[0]:
        raise ValueError(f"row counts differ: {A.shape[0]} vs {B.shape[0]}")
    if A.shape[0] < 1:
        raise ValueError("need at least one row to fit")
    mu_A = A.mean(axis=0)
    mu_B = B.mean(axis=0)
    Ac = A - mu_A
    Bc = B - mu_B
    U, singular, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    norm_A = float(np.linalg.norm(Ac, ord="fro"))
    norm_B = float(np.linalg.norm(Bc, ord="fro"))
    s = 0.0 if norm_A == 0.0 else norm_B / norm_A
    return {
        "R": R,
        "s": float(s),
        "mu_A": mu_A,
        "mu_B": mu_B,
        "singular_values": singular,
        "n": int(A.shape[0]),
        "d_A": int(A.shape[1]),
        "d_B": int(B.shape[1]),
        "norm_A": norm_A,
        "norm_B": norm_B,
        "orthogonality_error": orthogonality_error(R),
    }


def apply_map(Z_A: np.ndarray, fitted: dict) -> np.ndarray:
    A = np.asarray(Z_A, dtype=np.float64)
    one = A.ndim == 1
    if one:
        A = A.reshape(1, -1)
    mapped = fitted["s"] * (A - fitted["mu_A"]) @ fitted["R"].T + fitted["mu_B"]
    return mapped.reshape(-1) if one else mapped


def fit_procrustes_rank_k(Z_A: np.ndarray, Z_B: np.ndarray, k: int | None) -> dict:
    """PCA-truncate the source keys to top-k, then Procrustes into B.

    `k is None` or `k >= min(n, d_A)` is the full map. The effective source
    dimension is stored as `k_used`.
    """
    A = np.asarray(Z_A, dtype=np.float64)
    B = np.asarray(Z_B, dtype=np.float64)
    n, d_A = A.shape
    rank_cap = min(n, d_A)
    if k is None or k >= rank_cap:
        fitted = fit_procrustes(A, B)
        fitted["k_requested"] = None if k is None else int(k)
        fitted["k_used"] = int(rank_cap)
        fitted["source_basis"] = None
        return fitted
    if k < 1:
        raise ValueError("k must be >= 1")
    mu_A = A.mean(axis=0)
    Ac = A - mu_A
    _U, _S, Vt = np.linalg.svd(Ac, full_matrices=False)
    basis = Vt[:k].T  # d_A × k
    A_k = Ac @ basis
    inner = fit_procrustes(A_k, B)
    R_full = inner["R"] @ basis.T  # d_B × d_A
    fitted = {
        "R": R_full,
        "s": inner["s"],
        "mu_A": mu_A,
        "mu_B": inner["mu_B"],
        "singular_values": inner["singular_values"],
        "n": inner["n"],
        "d_A": int(d_A),
        "d_B": inner["d_B"],
        "norm_A": inner["norm_A"],
        "norm_B": inner["norm_B"],
        "orthogonality_error": orthogonality_error(inner["R"]),
        "k_requested": int(k),
        "k_used": int(k),
        "source_basis": basis,
    }
    return fitted


def carve_validation(fit_subjects: list[str], seed: int = 1, fraction: float = 0.2) -> dict:
    """Hold out a validation slice from I1's fit subjects. Test subjects stay put."""
    subjects = list(fit_subjects)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(subjects))
    shuffled = [subjects[int(i)] for i in order]
    n_val = int(round(fraction * len(shuffled)))
    n_val = min(max(n_val, 1), len(shuffled) - 1)
    validation = shuffled[:n_val]
    map_fit = shuffled[n_val:]
    return {
        "seed": int(seed),
        "fraction": float(fraction),
        "method": (
            "From I1 fit_subjects (split.json order), shuffle with numpy Generator(seed), "
            "assign the first round(fraction * n) subjects to validation and the rest to "
            "map-fit. I1 test subjects are unused for fitting or layer selection."
        ),
        "map_fit_subjects": map_fit,
        "validation_subjects": validation,
    }


def rate_ci(hits: list[bool] | np.ndarray) -> dict:
    flags = [bool(x) for x in hits]
    n = len(flags)
    k = int(sum(flags))
    p, lo, hi = wilson_interval(k, n)
    return {
        "n": n,
        "k": k,
        "rate": p,
        "wilson95_low": lo,
        "wilson95_high": hi,
    }


def select_layer_cell(heatmap: np.ndarray, l_A: list[int], l_B: list[int]) -> dict:
    """Argmax of validation transfer. Ties: smaller l_B, then smaller l_A."""
    H = np.asarray(heatmap, dtype=np.float64)
    if H.size == 0 or not np.isfinite(H).any():
        return {"l_A": None, "l_B": None, "val_rate": None, "tied": []}
    best = float(np.nanmax(H))
    tied = []
    for i, a in enumerate(l_A):
        for j, b in enumerate(l_B):
            val = H[i, j]
            if np.isfinite(val) and val == best:
                tied.append((int(a), int(b)))
    tied.sort(key=lambda pair: (pair[1], pair[0]))
    chosen = tied[0]
    return {
        "l_A": chosen[0],
        "l_B": chosen[1],
        "val_rate": best,
        "tied": [{"l_A": a, "l_B": b} for a, b in tied],
        "tie_break": "smallest l_B, then smallest l_A",
    }


def same_answer_b(left: dict, right: dict) -> bool:
    """Exclude pairs that share B's answer token or the same answer string ignoring case."""
    if int(left["answer_id"]) == int(right["answer_id"]):
        return True
    return left["answer"].strip().casefold() == right["answer"].strip().casefold()


def build_relation_pairs(items: list[dict], max_pairs: int, seed: int) -> dict:
    """Seeded ordered pairs inside each relation, excluding same-answer pairs on B."""
    by_relation: dict[str, list[int]] = {}
    for index, item in enumerate(items):
        by_relation.setdefault(item["relation"], []).append(index)
    selector = np.random.default_rng(seed)
    pairs = []
    excluded = 0
    per_relation = {}
    for relation in sorted(by_relation):
        indexes = by_relation[relation]
        candidates = []
        for left in indexes:
            for right in indexes:
                if left == right:
                    continue
                if same_answer_b(items[left], items[right]):
                    excluded += 1
                    continue
                candidates.append((left, right))
        candidates.sort()
        n_cand = len(candidates)
        if n_cand > max_pairs:
            chosen = np.sort(selector.choice(n_cand, size=max_pairs, replace=False))
            candidates = [candidates[int(i)] for i in chosen]
        per_relation[relation] = {"n_candidates": n_cand, "n_kept": len(candidates)}
        for left, right in candidates:
            pairs.append({"a": left, "b": right, "relation": relation})
    return {
        "pairs": pairs,
        "n_same_answer_ordered_pairs_excluded": excluded,
        "max_pairs_per_relation": max_pairs,
        "pair_seed": seed,
        "per_relation": per_relation,
    }


def stratum_key(n_a: int, n_b: int) -> str:
    a = "single" if n_a == 1 else "multi"
    b = "single" if n_b == 1 else "multi"
    return f"A_{a}_B_{b}"


def random_same_norm(source: np.ndarray, seed: int, pair_index: int, layer: int) -> np.ndarray:
    generator = np.random.default_rng((seed + 17) * 1_000_003 + pair_index * 10_007 + layer)
    draw = generator.standard_normal(source.shape).astype(np.float64)
    draw_norm = float(np.linalg.norm(draw))
    source_norm = float(np.linalg.norm(np.asarray(source, dtype=np.float64)))
    if draw_norm == 0.0:
        return np.zeros_like(source, dtype=np.float64)
    return draw / draw_norm * source_norm


def ratio_or_none(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den == 0:
        return None
    return float(num) / float(den)


def nested_prefix_ids(ids: list[str], seed: int) -> list[str]:
    """Deterministic nested order: sort, then numpy Generator(seed) permutation.

    Prefixes of the returned list are the fit subsets n = 15, 30, ... .
    """
    ordered = sorted(ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ordered))
    return [ordered[int(i)] for i in perm]


def cluster_bootstrap_rates(
    pair_subjects: list[str],
    hit_sets: dict[str, list[bool]],
    n_resamples: int,
    seed: int,
) -> dict:
    """Resample source subjects with replacement and recompute rates.

    A pair follows its source subject. Subjects drawn twice contribute their
    pairs twice. Empty resamples are skipped. Intervals are percentile 2.5/97.5.
    """
    if not pair_subjects:
        return {"n_resamples": 0, "n_clusters": 0, "rates": {}}
    clusters: dict[str, list[int]] = {}
    for index, subject in enumerate(pair_subjects):
        clusters.setdefault(subject, []).append(index)
    subjects = sorted(clusters)
    rng = np.random.default_rng(seed)
    names = list(hit_sets)
    flags = {name: [bool(x) for x in hit_sets[name]] for name in names}
    for name, vals in flags.items():
        if len(vals) != len(pair_subjects):
            raise ValueError(f"{name} has {len(vals)} hits for {len(pair_subjects)} pairs")
    collected = {name: [] for name in names}
    diffs = []
    used = 0
    for _ in range(int(n_resamples)):
        draw = rng.choice(len(subjects), size=len(subjects), replace=True)
        indexes: list[int] = []
        for slot in draw:
            indexes.extend(clusters[subjects[int(slot)]])
        if not indexes:
            continue
        used += 1
        means = {}
        for name in names:
            vals = flags[name]
            means[name] = float(sum(vals[i] for i in indexes)) / float(len(indexes))
            collected[name].append(means[name])
        if "rotation" in means and "b_lex" in means:
            diffs.append(means["rotation"] - means["b_lex"])

    def _pct(values: list[float]) -> dict:
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            return {"n": 0, "low": None, "high": None, "mean": None}
        return {
            "n": int(arr.size),
            "low": float(np.percentile(arr, 2.5)),
            "high": float(np.percentile(arr, 97.5)),
            "mean": float(arr.mean()),
        }

    return {
        "n_resamples_requested": int(n_resamples),
        "n_resamples_used": used,
        "n_clusters": len(subjects),
        "cluster": "source_subject",
        "interval": "percentile_2.5_97.5",
        "rates": {name: _pct(vals) for name, vals in collected.items()},
        "rotation_minus_b_lex": _pct(diffs),
    }


def curve_ns(n_max: int, grid: tuple[int, ...] = (15, 30, 45, 100, 250, 500, 1000), compare_n: int = 90) -> list[int]:
    """Nested sizes up to n_max, always including compare_n when it is smaller than n_max."""
    if n_max < 1:
        return []
    points = [int(n) for n in grid if 0 < int(n) < int(n_max)]
    if 0 < int(compare_n) < int(n_max):
        points.append(int(compare_n))
    points.append(int(n_max))
    return sorted(set(points))


def transfer_rise(points: list[dict], n_compare: int = 90, margin: float = 0.10) -> dict:
    """True when validation transfer at max n exceeds the n=90 point by at least `margin`."""
    by_n = {}
    for row in points:
        rate = row.get("rate")
        if rate is None:
            continue
        by_n[int(row["n"])] = float(rate)
    n_max = max(by_n) if by_n else None
    if n_max is None or int(n_compare) not in by_n:
        return {
            "holds": False,
            "n_max": n_max,
            "n_compare": int(n_compare),
            "delta": None,
            "reason": "missing max n or the n=90 point",
        }
    delta = by_n[n_max] - by_n[int(n_compare)]
    return {
        "holds": bool(delta >= margin),
        "n_max": int(n_max),
        "n_compare": int(n_compare),
        "rate_max": by_n[n_max],
        "rate_compare": by_n[int(n_compare)],
        "delta": float(delta),
        "margin": float(margin),
    }


def saturation_label(points: list[dict], margin: float = 0.01) -> dict:
    """Unsaturated when the last step of the validation curve is still at least `margin`."""
    ordered = sorted(
        (row for row in points if row.get("rate") is not None),
        key=lambda row: int(row["n"]),
    )
    if len(ordered) < 2:
        return {"unsaturated": False, "last_step": None, "reason": "fewer than two curve points"}
    step = float(ordered[-1]["rate"]) - float(ordered[-2]["rate"])
    return {
        "unsaturated": bool(step >= margin),
        "last_step": step,
        "from_n": int(ordered[-2]["n"]),
        "to_n": int(ordered[-1]["n"]),
        "margin": float(margin),
    }


def shared_key_checks(
    rotation: float | None,
    self_swap: float | None,
    b_lex: float | None,
    control_rates: list[float | None],
    bootstrap_diff_low: float | None,
) -> dict:
    """I2 thresholds, plus the clustered-bootstrap lower bound on rotation - B-lex > 0."""
    ratio = ratio_or_none(rotation, self_swap)
    gap = None if rotation is None or b_lex is None else float(rotation) - float(b_lex)
    ratio_ok = ratio is not None and ratio >= 0.40
    gap_ok = gap is not None and gap >= 0.10
    boot_ok = bootstrap_diff_low is not None and float(bootstrap_diff_low) > 0.0
    controls_ok = len(control_rates) > 0 and all(rate is not None and rate <= 0.05 for rate in control_rates)
    return {
        "rotation": rotation,
        "self_swap": self_swap,
        "b_lex": b_lex,
        "rotation_over_self_swap": ratio,
        "rotation_minus_b_lex": gap,
        "ratio_ge_0.40": bool(ratio_ok),
        "gap_ge_0.10": bool(gap_ok),
        "bootstrap_low_gt_0": bool(boot_ok),
        "controls_all_le_5pct": bool(controls_ok),
        "holds": bool(ratio_ok and gap_ok and boot_ok and controls_ok),
    }
