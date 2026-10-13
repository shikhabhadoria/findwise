"""Information retrieval and RAG grounding evaluation metrics (Recall@k, MRR, NDCG@k)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from findwise.core.text import word_overlap


def passage_is_relevant(reference_answer: str, passage_text: str, threshold: float = 0.45) -> bool:
    ov = word_overlap(reference_answer, passage_text)
    return ov is not None and ov >= threshold


def compute_ir_metrics(
    reference_answer: str,
    passages: list[dict[str, Any]],
    ks: tuple[int, ...] = (1, 3, 5, 8),
    threshold: float = 0.45,
) -> dict[str, float]:
    """Compute cumulative Recall@k, MRR, and binary NDCG@k against a reference answer."""
    rels = [1.0 if passage_is_relevant(reference_answer, p["text"], threshold) else 0.0 for p in passages]
    out: dict[str, float] = {}

    for k in ks:
        combined = " ".join(p["text"] for p in passages[:k])
        ov = word_overlap(reference_answer, combined)
        out[f"recall@{k}"] = 1.0 if (ov is not None and ov >= threshold) else 0.0

    # Mean Reciprocal Rank (first passage individually crossing threshold)
    mrr = 0.0
    for rank, r in enumerate(rels, start=1):
        if r > 0:
            mrr = 1.0 / rank
            break
    out["mrr"] = mrr

    # NDCG@max_k
    max_k = max(ks)
    top_rels = rels[:max_k]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(top_rels))
    ideal = sorted(top_rels, reverse=True)
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    out[f"ndcg@{max_k}"] = (dcg / idcg) if idcg > 0 else 0.0
    return out


def aggregate_metrics(records: list[dict[str, float]]) -> dict[str, float]:
    if not records:
        return {}
    keys = records[0].keys()
    return {k: round(float(np.mean([r[k] for r in records])), 4) for k in keys}
