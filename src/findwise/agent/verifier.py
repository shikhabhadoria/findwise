"""Self-RAG post-generation citation & faithfulness verifier."""

from __future__ import annotations

import re
from typing import Any

from findwise.agent.prompts import GENERAL_PREFIX
from findwise.core.schemas import VerificationReport
from findwise.core.text import content_words, extract_entities

INLINE_CITE_RE = re.compile(r"\[(\d+)\]")


def verify_grounding(
    answer: str,
    cited_sources: list[int],
    passages: list[dict[str, Any]],
    not_sure: bool,
    question: str,
) -> tuple[list[int], VerificationReport]:
    """Verify inline/structured citations and factual entity grounding against evidence.

    Runs deterministically in <1ms so every production response gets an auditable
    grounding score without doubling LLM latency or token costs.
    """
    max_idx = len(passages)
    inline_nums = [int(m) for m in INLINE_CITE_RE.findall(answer or "")]
    raw_all = list(dict.fromkeys([*cited_sources, *inline_nums]))
    valid_sources = [s for s in raw_all if 1 <= s <= max_idx]
    dropped = [s for s in raw_all if s < 1 or s > max_idx]

    if not passages:
        return [], VerificationReport(
            grounding_score=0.0,
            citation_coverage=0.0,
            entity_grounding=0.0,
            invalid_citations_dropped=dropped,
            verdict="BYPASSED",
            notes="No evidence passages supplied (no-retrieval baseline).",
        )

    if not_sure or answer.startswith(GENERAL_PREFIX):
        return valid_sources, VerificationReport(
            grounding_score=1.0 if not_sure and not answer.startswith(GENERAL_PREFIX) else 0.5,
            citation_coverage=1.0 if valid_sources else 0.0,
            entity_grounding=1.0,
            invalid_citations_dropped=dropped,
            verdict="ABSTAINED",
            notes="Model transparently abstained or labelled general guidance outside product KB.",
        )

    # Compare answer claims against cited passages (falling back to all retrieved passages if citations omitted)
    by_n = {p["n"]: p["text"] for p in passages}
    cited_text = " ".join(by_n[s] for s in valid_sources if s in by_n)
    all_text = " ".join(p["text"] for p in passages)
    ref_text = cited_text if cited_text.strip() else all_text

    # Lexical grounding ratio (excluding words already copied from the user's question)
    q_words = set(content_words(question))
    ans_words = set(content_words(answer))
    ref_words = set(content_words(ref_text))
    novel_ans = ans_words - q_words
    if novel_ans:
        lexical_ground = len(novel_ans & ref_words) / len(novel_ans)
    elif ans_words:
        lexical_ground = len(ans_words & ref_words) / len(ans_words)
    else:
        lexical_ground = 1.0

    # Entity grounding: any model/voltage/carrier mentioned in answer must appear in evidence or question
    ans_entities = extract_entities(answer)
    allowed_entities = extract_entities(ref_text) | extract_entities(question)
    unsupported = sorted(ans_entities - allowed_entities)
    entity_ground = 1.0 if not ans_entities else (len(ans_entities) - len(unsupported)) / len(ans_entities)

    citation_cov = 1.0 if valid_sources else 0.0
    score = round(min(max(0.45 * lexical_ground + 0.35 * entity_ground + 0.20 * citation_cov, 0.0), 1.0), 3)

    if unsupported:
        verdict = "UNVERIFIED" if entity_ground < 0.5 else "PARTIALLY_GROUNDED"
        notes = f"Detected entities not present in cited evidence: {', '.join(unsupported[:4])}."
    elif not valid_sources:
        verdict = "PARTIALLY_GROUNDED"
        notes = "Answer aligns with retrieved text but omitted explicit passage citations."
    elif score >= 0.62:
        verdict = "VERIFIED"
        notes = f"Grounded across {len(valid_sources)} cited passage(s) with no unsupported technical entities."
    else:
        verdict = "PARTIALLY_GROUNDED"
        notes = "Moderate lexical alignment with cited passages; inspect highlighted evidence."

    return valid_sources, VerificationReport(
        grounding_score=score,
        citation_coverage=round(citation_cov, 3),
        entity_grounding=round(entity_ground, 3),
        unsupported_entities=unsupported,
        invalid_citations_dropped=dropped,
        verdict=verdict,
        notes=notes,
    )
