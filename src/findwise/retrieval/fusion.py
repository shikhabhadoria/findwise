"""Score and rank fusion algorithms: Weighted RRF, DBSF (Z-score), and CombMNZ."""

from __future__ import annotations

import numpy as np


def _min_max(scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def weighted_rrf(
    score_map: dict[str, np.ndarray],
    weights: dict[str, float],
    k_rrf: int = 60,
) -> np.ndarray:
    """Weighted Reciprocal Rank Fusion: sum_m w_m / (k_rrf + rank_m(d))."""
    if not score_map:
        return np.zeros(0, dtype=np.float32)
    n = len(next(iter(score_map.values())))
    fused = np.zeros(n, dtype=np.float32)
    if n == 0:
        return fused

    for name, raw in score_map.items():
        w = float(weights.get(name, 1.0))
        if w <= 0.0:
            continue
        arr = np.asarray(raw, dtype=np.float32)
        if np.allclose(arr, arr[0]):
            continue
        ranks = np.empty(n, dtype=np.int32)
        ranks[np.argsort(-arr, kind="stable")] = np.arange(1, n + 1, dtype=np.int32)
        fused += (w / (k_rrf + ranks)).astype(np.float32)
    return fused


def dbsf_fusion(
    score_map: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    """Distribution-Based Score Fusion (DBSF): Z-score normalized onto [0, 1] using 3-sigma clipping."""
    if not score_map:
        return np.zeros(0, dtype=np.float32)
    n = len(next(iter(score_map.values())))
    fused = np.zeros(n, dtype=np.float32)
    total_w = 0.0
    if n == 0:
        return fused

    for name, raw in score_map.items():
        w = float(weights.get(name, 1.0))
        if w <= 0.0:
            continue
        arr = np.asarray(raw, dtype=np.float32)
        std = float(arr.std())
        if std < 1e-8:
            continue
        mean = float(arr.mean())
        # Map [mean - 3*std, mean + 3*std] -> [0, 1]
        norm = np.clip((arr - (mean - 3.0 * std)) / (6.0 * std), 0.0, 1.0)
        fused += (w * norm).astype(np.float32)
        total_w += w

    return fused / max(total_w, 1e-6)


def comb_mnz(
    score_map: dict[str, np.ndarray],
    weights: dict[str, float],
    top_pool: int = 20,
) -> np.ndarray:
    """CombMNZ: Weighted sum of min-max normalized scores amplified by retriever agreement count."""
    if not score_map:
        return np.zeros(0, dtype=np.float32)
    n = len(next(iter(score_map.values())))
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    weighted_sum = np.zeros(n, dtype=np.float32)
    hits = np.zeros(n, dtype=np.float32)
    pool = min(top_pool, n)

    for name, raw in score_map.items():
        w = float(weights.get(name, 1.0))
        if w <= 0.0:
            continue
        norm = _min_max(raw)
        if np.max(norm) <= 0.0:
            continue
        weighted_sum += w * norm
        top_idx = np.argsort(-norm, kind="stable")[:pool]
        hits[top_idx] += 1.0

    # Mildly dampened CombMNZ (1 + log(1 + hits)) prevents over-penalizing single-signal exact matches
    return weighted_sum * (1.0 + np.log1p(hits)).astype(np.float32)


def fuse_scores(
    score_map: dict[str, np.ndarray],
    weights: dict[str, float],
    method: str = "rrf",
) -> np.ndarray:
    if method == "dbsf":
        return dbsf_fusion(score_map, weights)
    if method == "comb_mnz":
        return comb_mnz(score_map, weights)
    return weighted_rrf(score_map, weights)
