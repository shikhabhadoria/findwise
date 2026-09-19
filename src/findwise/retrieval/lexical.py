"""Lexical retrieval suite: BM25Okapi, BM25+, Word Bigram TF-IDF, and Char N-gram TF-IDF."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi, BM25Plus
from sklearn.feature_extraction.text import TfidfVectorizer

from findwise.core.text import tokenize, tokenize_with_specs


class LexicalIndexBundle:
    """Per-product pre-built lexical indexes for sub-millisecond multi-algorithm scoring."""

    def __init__(self, passages: list[dict[str, Any]]) -> None:
        texts = [p["text"] for p in passages]
        self.count = len(texts)

        # 1. BM25Okapi on clean lowercase tokens (great for exact model numbers)
        tokens_okapi = [tokenize(t) or ["_"] for t in texts]
        self.bm25_okapi = BM25Okapi(tokens_okapi)

        # 2. BM25+ with spec-aware tokenization (lower-bounded TF helps long descriptions/reviews)
        tokens_plus = [tokenize_with_specs(t) or ["_"] for t in texts]
        self.bm25_plus = BM25Plus(tokens_plus)

        # 3. Word Unigram + Bigram TF-IDF with sublinear TF scaling (captures phrases like "fast charging")
        self.word_vec = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-z0-9][a-z0-9.\-]*\b",
            max_features=12000,
        )
        try:
            self.word_mat = self.word_vec.fit_transform(texts)
        except ValueError:
            self.word_mat = None

        # 4. Character N-gram TF-IDF (char_wb 3-5) — typo-resilient subword retrieval!
        self.char_vec = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            max_features=20000,
        )
        try:
            self.char_mat = self.char_vec.fit_transform(texts)
        except ValueError:
            self.char_mat = None

    def score_bm25(self, query: str) -> np.ndarray:
        if self.count == 0:
            return np.zeros(0, dtype=np.float32)
        q_tok = tokenize(query)
        if not q_tok:
            return np.zeros(self.count, dtype=np.float32)
        return np.asarray(self.bm25_okapi.get_scores(q_tok), dtype=np.float32)

    def score_bm25_plus(self, query: str) -> np.ndarray:
        if self.count == 0:
            return np.zeros(0, dtype=np.float32)
        q_tok = tokenize_with_specs(query)
        if not q_tok:
            return np.zeros(self.count, dtype=np.float32)
        return np.asarray(self.bm25_plus.get_scores(q_tok), dtype=np.float32)

    def score_phrase_tfidf(self, query: str) -> np.ndarray:
        if self.count == 0 or self.word_mat is None:
            return np.zeros(self.count, dtype=np.float32)
        q_vec = self.word_vec.transform([query])
        scores = (self.word_mat @ q_vec.T).toarray().ravel()
        return scores.astype(np.float32)

    def score_char_ngram(self, query: str) -> np.ndarray:
        if self.count == 0 or self.char_mat is None:
            return np.zeros(self.count, dtype=np.float32)
        q_vec = self.char_vec.transform([query])
        scores = (self.char_mat @ q_vec.T).toarray().ravel()
        return scores.astype(np.float32)

    def pairwise_similarity(self, indices: list[int]) -> np.ndarray:
        """Compute dense cosine similarity submatrix over candidate indices for MMR."""
        n = len(indices)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float32)
        if self.word_mat is None:
            return np.eye(n, dtype=np.float32)
        sub = self.word_mat[indices]
        return (sub @ sub.T).toarray().astype(np.float32)


class LexicalRetrieverPool:
    """Bounded LRU cache of LexicalIndexBundle objects keyed by product ASIN."""

    def __init__(self, max_cached_products: int = 240) -> None:
        self.max_cached_products = max_cached_products
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, LexicalIndexBundle] = OrderedDict()

    def get_or_build(self, asin: str, passages: list[dict[str, Any]]) -> LexicalIndexBundle:
        with self._lock:
            bundle = self._cache.get(asin)
            if bundle is not None and bundle.count == len(passages):
                self._cache.move_to_end(asin)
                return bundle

        bundle = LexicalIndexBundle(passages)
        with self._lock:
            self._cache[asin] = bundle
            self._cache.move_to_end(asin)
            while len(self._cache) > self.max_cached_products:
                self._cache.popitem(last=False)
        return bundle
