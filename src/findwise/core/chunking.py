"""Sentence-aware overlapping document chunker for product specs and reviews."""

from __future__ import annotations

import re

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def chunk_text(text: str, chunk_words: int = 120, overlap_words: int = 24) -> list[str]:
    """Split text into sentence-aligned windows with controlled word overlap.

    Avoids mid-sentence truncation whenever sentence boundaries exist while
    guaranteeing hard upper bounds on very long run-on reviews.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    words = cleaned.split()
    if chunk_words <= 0 or len(words) <= chunk_words:
        return [cleaned]

    overlap = min(max(overlap_words, 0), max(chunk_words // 2, 1))
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]

    # Fallback to fixed sliding window if the text has no sentence breaks (single giant block)
    if len(sentences) <= 1:
        return _sliding_window(words, chunk_words, overlap)

    chunks: list[str] = []
    current_sents: list[str] = []
    current_len = 0

    for sent in sentences:
        sent_words = sent.split()
        if len(sent_words) > chunk_words:
            # Flush existing buffer first
            if current_sents:
                chunks.append(" ".join(current_sents))
                current_sents = []
                current_len = 0
            chunks.extend(_sliding_window(sent_words, chunk_words, overlap))
            continue

        if current_len + len(sent_words) <= chunk_words:
            current_sents.append(sent)
            current_len += len(sent_words)
        else:
            if current_sents:
                chunks.append(" ".join(current_sents))
            # Carry trailing sentences up to overlap word budget
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(current_sents):
                pw = len(prev.split())
                if carry_len + pw <= overlap:
                    carry.insert(0, prev)
                    carry_len += pw
                else:
                    break
            current_sents = carry + [sent]
            current_len = carry_len + len(sent_words)

    if current_sents:
        final = " ".join(current_sents)
        if not chunks or chunks[-1] != final:
            chunks.append(final)
    return chunks


def _sliding_window(words: list[str], chunk_words: int, overlap: int) -> list[str]:
    step = max(chunk_words - overlap, 1)
    chunks: list[str] = []
    start = 0
    n = len(words)
    while start < n:
        end = min(start + chunk_words, n)
        chunks.append(" ".join(words[start:end]))
        if end >= n:
            break
        start += step
    return chunks
