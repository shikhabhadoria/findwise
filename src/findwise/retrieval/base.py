"""Shared retrieval data structures and protocol definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalTrace:
    """Rich retrieval result containing per-algorithm scores and telemetry."""

    passages: list[dict[str, Any]]
    algorithms_used: list[str]
    fusion_method: str
    mmr_enabled: bool
    reranker_enabled: bool
    retrieval_ms: float
    fallback_note: str | None = None
    query_vector: Any = field(default=None, repr=False)
