"""Dense vector retrieval and HyDE (Hypothetical Document Embeddings) scoring."""

from __future__ import annotations

from typing import Any

import numpy as np

from findwise.llm.embeddings import GeminiEmbedder


class DenseSemanticRetriever:
    """Computes cosine similarity against Gemini document embeddings with bounded RAM LRU."""

    def __init__(self, embedder: GeminiEmbedder) -> None:
        self.embedder = embedder

    def get_product_vectors(self, asin: str, passages: list[dict[str, Any]]) -> np.ndarray:
        cached = self.embedder.cache.get_product_matrix(asin)
        if cached is not None and cached.shape[0] == len(passages):
            return cached
        texts = [p["text"] for p in passages]
        mat = self.embedder.embed(texts, task="RETRIEVAL_DOCUMENT")
        self.embedder.cache.put_product_matrix(asin, mat)
        return mat

    def embed_query(self, query: str) -> np.ndarray:
        return self.embedder.embed([query], task="RETRIEVAL_QUERY")[0]

    def score(
        self,
        asin: str,
        passages: list[dict[str, Any]],
        query: str,
        query_vector: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not passages:
            empty = np.zeros(0, dtype=np.float32)
            return empty, np.zeros(self.embedder.dimensions, dtype=np.float32)
        mat = self.get_product_vectors(asin, passages)
        q_vec = query_vector if query_vector is not None else self.embed_query(query)
        scores = (mat @ q_vec).astype(np.float32)
        return scores, q_vec

    def score_hyde(
        self,
        asin: str,
        passages: list[dict[str, Any]],
        hypothetical_doc: str,
    ) -> np.ndarray:
        """Embed a hypothetical review/spec passage in DOCUMENT space for HyDE matching."""
        if not passages or not hypothetical_doc.strip():
            return np.zeros(len(passages), dtype=np.float32)
        mat = self.get_product_vectors(asin, passages)
        h_vec = self.embedder.embed([hypothetical_doc], task="RETRIEVAL_DOCUMENT")[0]
        return (mat @ h_vec).astype(np.float32)
