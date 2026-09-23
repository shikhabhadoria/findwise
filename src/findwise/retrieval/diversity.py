"""Maximal Marginal Relevance (MMR) for relevance-diversity balanced evidence selection."""

from __future__ import annotations

import numpy as np


def mmr_select(
    candidate_indices: list[int],
    relevance_scores: np.ndarray,
    similarity_matrix: np.ndarray,
    k: int,
    lambda_mult: float = 0.72,
) -> list[int]:
    """Greedily pick k diverse passages maximizing lambda * rel(d) - (1-lambda) * max_sim(d, S).

    Prevents returning near-duplicate reviews saying the same thing so the LLM sees
    both product specifications and diverse customer perspectives (pros + caveats).
    """
    n = len(candidate_indices)
    if n <= k:
        return list(candidate_indices)

    rel = np.asarray(relevance_scores, dtype=np.float32)
    r_floor = min(0.0, float(rel.min()))
    r_max = float(rel.max())
    norm_rel = (rel - r_floor) / (r_max - r_floor) if (r_max - r_floor) > 1e-8 else np.ones(n, dtype=np.float32)

    selected_pos: list[int] = [int(np.argmax(norm_rel))]
    remaining = set(range(n)) - {selected_pos[0]}

    while len(selected_pos) < k and remaining:
        best_pos = -1
        best_val = -1e9
        for pos in remaining:
            max_sim = float(np.max(similarity_matrix[pos, selected_pos]))
            val = lambda_mult * float(norm_rel[pos]) - (1.0 - lambda_mult) * max_sim
            if val > best_val:
                best_val = val
                best_pos = pos
        if best_pos < 0:
            break
        selected_pos.append(best_pos)
        remaining.remove(best_pos)

    return [candidate_indices[p] for p in selected_pos]
