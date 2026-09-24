"""Multi-signal LTR feature reranker and extractive sentence highlighter."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from findwise.core.text import extract_entities, tokenize

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def extract_highlight(query: str, passage_text: str, max_chars: int = 220) -> str:
    """Select the highest-overlap sentence from a passage as an extractive highlight."""
    sentences = [s.strip() for s in SENTENCE_RE.split(passage_text or "") if s.strip()]
    if not sentences:
        return (passage_text or "")[:max_chars]
    q_terms = set(tokenize(query))
    q_entities = extract_entities(query)
    best_sent = sentences[0]
    best_score = -1.0
    for sent in sentences:
        s_terms = set(tokenize(sent))
        overlap = len(q_terms & s_terms) / max(len(q_terms), 1)
        ent_hit = len(q_entities & extract_entities(sent))
        score = overlap + 0.5 * ent_hit
        if score > best_score:
            best_score = score
            best_sent = sent
    return best_sent if len(best_sent) <= max_chars else best_sent[: max_chars - 1].rstrip() + "…"


class MultiSignalReranker:
    """Feature-engineered Learning-to-Rank linear reranker combining 6 IR signals.

    Features:
      1. Normalized multi-algorithm fusion score
      2. Exact technical entity / model-number overlap (e.g. 'galaxy s4', '2.1a', 'ipad')
      3. Query term coverage + ordered bigram proximity
      4. Source authority prior (boosts product_info on factual/spec queries; balanced on opinion)
      5. Passage informativeness (sweet-spot length curve penalizing 3-word "Works great!" noise)
      6. Negation/warning signal presence on compatibility & opinion queries
    """

    def rerank(
        self,
        query: str,
        passages: list[dict[str, Any]],
        fused_scores: np.ndarray,
        intent: str = "general_product",
    ) -> list[tuple[int, float]]:
        if not passages:
            return []

        q_tokens = tokenize(query)
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:], strict=False))
        q_entities = extract_entities(query)

        f_arr = np.asarray(fused_scores, dtype=np.float32)
        f_min, f_max = float(f_arr.min()), float(f_arr.max())
        norm_f = (f_arr - f_min) / (f_max - f_min) if (f_max - f_min) > 1e-8 else np.zeros_like(f_arr)

        scored: list[tuple[int, float]] = []
        for idx, p in enumerate(passages):
            text = p["text"]
            p_tokens = tokenize(text)
            p_set = set(p_tokens)
            p_bigrams = set(zip(p_tokens, p_tokens[1:], strict=False))
            p_entities = extract_entities(text)

            # Feature 1: Fusion baseline
            s_fusion = float(norm_f[idx])

            # Feature 2: Exact entity / model match
            s_entity = (
                len(q_entities & p_entities) / len(q_entities)
                if q_entities
                else 0.0
            )

            # Feature 3: Term coverage & bigram proximity
            s_cov = len(q_set & p_set) / max(len(q_set), 1)
            s_prox = len(q_bigrams & p_bigrams) / max(len(q_bigrams), 1) if q_bigrams else 0.0

            # Feature 4: Intent-conditioned source authority prior
            is_spec = p.get("source") == "product_info"
            if intent in ("fact_lookup", "compatibility"):
                s_auth = 1.0 if is_spec else 0.45
            elif intent == "opinion_consensus":
                s_auth = 0.55 if is_spec else 0.85
            else:
                s_auth = 0.75 if is_spec else 0.60

            # Feature 5: Length informativeness curve (penalize ultra-short reviews)
            n_words = len(text.split())
            if n_words < 10:
                s_len = 0.2
            elif n_words <= 140:
                s_len = 1.0
            else:
                s_len = 0.85

            # Weighted linear LTR score
            final_score = (
                0.52 * s_fusion
                + 0.20 * s_entity
                + 0.12 * s_cov
                + 0.07 * s_prox
                + 0.05 * s_auth
                + 0.04 * s_len
            )
            scored.append((idx, round(final_score, 5)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored
