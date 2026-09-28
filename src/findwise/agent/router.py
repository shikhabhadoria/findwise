"""Deterministic low-latency query intent router for adaptive retrieval weighting."""

from __future__ import annotations

import re
from dataclasses import dataclass

from findwise.core.schemas import IntentType
from findwise.core.text import extract_entities

COMPAT_RE = re.compile(
    r"\b(?:fit|fits|work|works|working|compatible|compatibility|charge|charges|charging|"
    r"support|supports|connect|pair|sync|carrier|verizon|at&t|sprint|t-mobile|gsm|cdma|unlocked)\b",
    re.I,
)
FACT_RE = re.compile(
    r"\b(?:dimension|dimensions|size|weight|length|width|thick|thickness|volt|voltage|amp|amps|watt|"
    r"mah|capacity|material|waterproof|water\s*resistant|warranty|included|come\s+with|comes\s+with|"
    r"how\s+long|how\s+many|how\s+much|does\s+it\s+have|is\s+there|color|led|light)\b",
    re.I,
)
OPINION_RE = re.compile(
    r"\b(?:worth|durable|durability|quality|reliable|last|lasts|break|breaks|pros|cons|"
    r"recommend|good|bad|better|best|worst|complaints|issues|problems|review|reviews|feel|bulky|slippery)\b",
    re.I,
)
MULTI_HOP_RE = re.compile(
    r"\b(?:and\s+also|as\s+well\s+as|both\b.*\band\b|compared\s+to|vs\.?|versus|difference\s+between)\b",
    re.I,
)


@dataclass
class RoutePlan:
    intent: IntentType
    recommended_mmr_lambda: float
    prefer_decomposition: bool
    prefer_hyde_on_retry: bool
    rationale: str


def route_query(question: str) -> RoutePlan:
    """Classify shopper query intent and tune retrieval hyperparameters dynamically."""
    entities = extract_entities(question)
    has_compat = bool(COMPAT_RE.search(question))
    has_fact = bool(FACT_RE.search(question))
    has_opinion = bool(OPINION_RE.search(question))
    has_multi = bool(MULTI_HOP_RE.search(question)) or (question.count("?") >= 2)

    if has_multi or (has_compat and has_opinion and len(question.split()) >= 11):
        return RoutePlan(
            intent="comparative_multi_hop",
            recommended_mmr_lambda=0.68,
            prefer_decomposition=True,
            prefer_hyde_on_retry=True,
            rationale="Multi-constraint question detected; enabling sub-query decomposition and balanced fusion.",
        )
    if has_compat and (entities or "case" in question.lower() or "phone" in question.lower()):
        return RoutePlan(
            intent="compatibility",
            recommended_mmr_lambda=0.78,
            prefer_decomposition=False,
            prefer_hyde_on_retry=True,
            rationale="Compatibility query with specific device/spec entities; boosting exact lexical & char-ngram signals.",
        )
    if has_opinion and not has_fact:
        return RoutePlan(
            intent="opinion_consensus",
            recommended_mmr_lambda=0.58,
            prefer_decomposition=False,
            prefer_hyde_on_retry=True,
            rationale="Subjective quality/durability query; boosting dense semantics and stronger MMR diversity.",
        )
    if has_fact or entities:
        return RoutePlan(
            intent="fact_lookup",
            recommended_mmr_lambda=0.76,
            prefer_decomposition=False,
            prefer_hyde_on_retry=True,
            rationale="Specific feature/spec lookup; elevating official product info authority and phrase TF-IDF.",
        )
    return RoutePlan(
        intent="general_product",
        recommended_mmr_lambda=0.72,
        prefer_decomposition=False,
        prefer_hyde_on_retry=True,
        rationale="General product inquiry; balanced hybrid retrieval across all 6 algorithms.",
    )
