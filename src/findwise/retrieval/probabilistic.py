"""Query-Likelihood Language Model with Dirichlet Prior Smoothing (QLM-Dirichlet)."""

from __future__ import annotations

import math
import threading
from collections import Counter, OrderedDict
from typing import Any

import numpy as np

from findwise.core.text import tokenize


class DirichletQLMIndex:
    """Statistical IR scorer: log P(q | d) = sum_{w in q} log((c(w, d) + mu * P(w | C)) / (|d| + mu)).

    Provides Bayesian smoothing against the product collection background model,
    complementing BM25 on short queries and variable-length customer reviews.
    """

    def __init__(self, passages: list[dict[str, Any]], mu: float = 250.0) -> None:
        self.mu = mu
        self.count = len(passages)
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        collection_tf: Counter[str] = Counter()
        total_terms = 0

        for p in passages:
            toks = tokenize(p["text"])
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            collection_tf.update(tf)
            total_terms += len(toks)

        self.total_terms = max(total_terms, 1)
        self.bg_prob: dict[str, float] = {
            w: c / self.total_terms for w, c in collection_tf.items()
        }
        self.min_bg = 0.5 / self.total_terms

    def score(self, query: str) -> np.ndarray:
        if self.count == 0:
            return np.zeros(0, dtype=np.float32)
        q_terms = tokenize(query)
        if not q_terms:
            return np.zeros(self.count, dtype=np.float32)

        scores = np.zeros(self.count, dtype=np.float32)
        mu = self.mu
        for idx in range(self.count):
            tf = self.doc_tfs[idx]
            d_len = self.doc_lens[idx]
            denom = d_len + mu
            ll = 0.0
            for term in q_terms:
                p_bg = self.bg_prob.get(term, self.min_bg)
                num = tf.get(term, 0) + mu * p_bg
                # Shift relative to pure background probability so non-matching docs score 0
                ll += math.log(num / denom) - math.log(p_bg)
            scores[idx] = ll
        return scores


class DirichletQLMPool:
    """Bounded LRU cache of DirichletQLMIndex objects per product ASIN."""

    def __init__(self, max_cached_products: int = 240, mu: float = 250.0) -> None:
        self.max_cached_products = max_cached_products
        self.mu = mu
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, DirichletQLMIndex] = OrderedDict()

    def get_or_build(self, asin: str, passages: list[dict[str, Any]]) -> DirichletQLMIndex:
        with self._lock:
            idx = self._cache.get(asin)
            if idx is not None and idx.count == len(passages):
                self._cache.move_to_end(asin)
                return idx

        idx = DirichletQLMIndex(passages, mu=self.mu)
        with self._lock:
            self._cache[asin] = idx
            self._cache.move_to_end(asin)
            while len(self._cache) > self.max_cached_products:
                self._cache.popitem(last=False)
        return idx
