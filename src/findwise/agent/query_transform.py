"""Query optimization: normalization, sub-query decomposition, lexical expansion, and HyDE."""

from __future__ import annotations

import re

from findwise.agent.prompts import HYDE_PROMPT
from findwise.core.text import extract_entities, normalize_query
from findwise.llm.client import GeminiClient

SPLIT_CONJUNCTIONS_RE = re.compile(
    r"\?\s+|\s+(?:and\s+also|and\s+does|and\s+will|and\s+can|and\s+is|as\s+well\s+as|plus)\s+",
    re.I,
)

DOMAIN_SYNONYMS: dict[str, list[str]] = {
    "charge": ["charging", "charger", "power", "amp"],
    "fit": ["fits", "compatible", "case", "size"],
    "waterproof": ["water resistant", "submerged", "rain", "splash"],
    "battery": ["mah", "power", "charge", "life"],
    "fast": ["quick", "rapid", "speed", "2.1a", "2a"],
    "cable": ["cord", "wire", "usb", "length"],
    "screen": ["display", "glass", "protector", "touch"],
    "light": ["led", "indicator", "glow", "bright"],
    "bluetooth": ["wireless", "pair", "pairing", "sync"],
}


def decompose_query(normalized_question: str) -> list[str]:
    """Split multi-part shopper questions into atomic sub-queries for multi-hop retrieval."""
    parts = [p.strip(" ?.,;") for p in SPLIT_CONJUNCTIONS_RE.split(normalized_question) if p.strip(" ?.,;")]
    clean_parts = [p for p in parts if len(p.split()) >= 3]
    if len(clean_parts) <= 1:
        return [normalized_question]
    # Keep original full question first, followed by up to 2 atomic sub-queries
    deduped = [normalized_question]
    for p in clean_parts[:2]:
        if p.lower() != normalized_question.lower():
            deduped.append(p)
    return deduped


def expand_query_lexically(normalized_question: str) -> str:
    """Create a domain-expanded lexical query for corrective Hop-2 retrieval."""
    low = normalized_question.lower()
    extras: list[str] = []
    for root, syns in DOMAIN_SYNONYMS.items():
        if root in low:
            matched = [s for s in syns if s not in low and s not in extras]
            extras.extend(matched[:2])
    entities = sorted(extract_entities(normalized_question))
    merged = " ".join([normalized_question] + extras[:6] + entities[:2])
    return merged.strip()


def generate_hyde_passage(
    client: GeminiClient | None,
    model: str,
    title: str,
    question: str,
) -> tuple[str | None, int]:
    """Generate a short hypothetical product spec/review snippet for HyDE dense retrieval."""
    if client is None:
        return None, 0
    try:
        prompt = HYDE_PROMPT.format(title=title, question=question)
        out = client.generate(model=model, prompt=prompt, thinking_level="low", temperature=0.2)
        usage = out.get("usage", {})
        tokens = int(usage.get("promptTokenCount", 0) + usage.get("candidatesTokenCount", 0))
        text = out.get("text", "").strip()
        return (text[:450] if text else None), tokens
    except Exception:
        return None, 0


def prepare_queries(raw_question: str, prefer_decomposition: bool) -> tuple[str, list[str]]:
    norm = normalize_query(raw_question)
    if prefer_decomposition:
        return norm, decompose_query(norm)
    return norm, [norm]
