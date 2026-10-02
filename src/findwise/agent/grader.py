"""CRAG (Corrective RAG) evidence sufficiency grader."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from findwise.core.schemas import SufficiencyGrade
from findwise.core.text import extract_entities, tokenize


@dataclass
class EvidenceAssessment:
    grade: SufficiencyGrade
    score: float
    entity_coverage: float
    top_dense: float
    top_lexical_overlap: float
    should_retry: bool
    reason: str


def grade_evidence(question: str, passages: list[dict[str, Any]]) -> EvidenceAssessment:
    """Assess whether retrieved passages contain enough signal to answer reliably.

    If AMBIGUOUS or INSUFFICIENT on Pass 1, the Agentic Orchestrator triggers
    a Corrective Hop-2 using HyDE + domain lexical expansion.
    """
    if not passages:
        return EvidenceAssessment("INSUFFICIENT", 0.0, 0.0, 0.0, 0.0, True, "No evidence retrieved.")

    q_terms = set(tokenize(question))
    q_entities = extract_entities(question)
    top5 = passages[:5]

    best_dense = max((p.get("scores", {}).get("dense", 0.0) for p in top5), default=0.0)
    best_overlap = 0.0
    matched_entities: set[str] = set()

    for p in top5:
        p_terms = set(tokenize(p["text"]))
        if q_terms:
            ov = len(q_terms & p_terms) / len(q_terms)
            if ov > best_overlap:
                best_overlap = ov
        if q_entities:
            matched_entities.update(q_entities & extract_entities(p["text"]))

    ent_cov = len(matched_entities) / len(q_entities) if q_entities else min(1.0, best_overlap + 0.2)

    # Composite confidence score blending dense similarity, lexical match, and entity coverage
    if best_dense > 0.0:
        composite = 0.45 * min(best_dense / 0.78, 1.0) + 0.30 * best_overlap + 0.25 * ent_cov
    else:
        composite = 0.55 * best_overlap + 0.45 * ent_cov
    composite = round(min(max(composite, 0.0), 1.0), 3)

    if composite >= 0.56 and (not q_entities or ent_cov >= 0.5 or best_dense >= 0.68):
        return EvidenceAssessment(
            "STRONG", composite, round(ent_cov, 3), round(best_dense, 3), round(best_overlap, 3),
            False, "High entity/semantic coverage in top evidence passages.",
        )
    if composite >= 0.34:
        return EvidenceAssessment(
            "AMBIGUOUS", composite, round(ent_cov, 3), round(best_dense, 3), round(best_overlap, 3),
            True, "Moderate evidence signal; triggering corrective Hop-2 (HyDE + query expansion).",
        )
    return EvidenceAssessment(
        "INSUFFICIENT", composite, round(ent_cov, 3), round(best_dense, 3), round(best_overlap, 3),
        True, "Weak Pass-1 evidence overlap; triggering corrective Hop-2 retrieval.",
    )
