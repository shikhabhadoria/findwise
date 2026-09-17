"""Baseline BM25Okapi lexical retriever."""
import numpy as np
from rank_bm25 import BM25Okapi
from findwise.core.text import tokenize

class LexicalIndexBundle:
    def __init__(self, passages):
        self.count = len(passages)
        self.bm25_okapi = BM25Okapi([tokenize(p["text"]) or ["_"] for p in passages])
    def score_bm25(self, query: str) -> np.ndarray:
        q = tokenize(query)
        return np.asarray(self.bm25_okapi.get_scores(q), dtype=np.float32) if q else np.zeros(self.count, dtype=np.float32)
