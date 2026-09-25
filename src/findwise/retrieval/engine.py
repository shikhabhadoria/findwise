"""Unified HybridRetrievalEngine orchestrating 6 IR algorithms, 3 fusion modes, MMR, and LTR reranking."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from findwise.retrieval.base import RetrievalTrace
from findwise.retrieval.dense import DenseSemanticRetriever
from findwise.retrieval.diversity import mmr_select
from findwise.retrieval.fusion import fuse_scores
from findwise.retrieval.lexical import LexicalRetrieverPool
from findwise.retrieval.probabilistic import DirichletQLMPool
from findwise.retrieval.reranker import MultiSignalReranker, extract_highlight
from findwise.storage.catalog import ProductCatalog

INTENT_WEIGHTS: dict[str, dict[str, float]] = {
    "compatibility": {
        "bm25": 1.35, "bm25_plus": 1.25, "phrase_tfidf": 1.20,
        "char_ngram": 1.05, "qlm_dirichlet": 0.90, "dense": 1.15, "hyde_dense": 0.90,
    },
    "fact_lookup": {
        "bm25": 1.30, "bm25_plus": 1.25, "phrase_tfidf": 1.25,
        "char_ngram": 0.95, "qlm_dirichlet": 1.00, "dense": 1.15, "hyde_dense": 0.95,
    },
    "opinion_consensus": {
        "bm25": 0.85, "bm25_plus": 0.95, "phrase_tfidf": 0.90,
        "char_ngram": 0.80, "qlm_dirichlet": 1.00, "dense": 1.45, "hyde_dense": 1.15,
    },
    "comparative_multi_hop": {
        "bm25": 1.10, "bm25_plus": 1.10, "phrase_tfidf": 1.10,
        "char_ngram": 0.90, "qlm_dirichlet": 0.95, "dense": 1.35, "hyde_dense": 1.10,
    },
    "general_product": {
        "bm25": 1.10, "bm25_plus": 1.05, "phrase_tfidf": 1.00,
        "char_ngram": 0.90, "qlm_dirichlet": 0.95, "dense": 1.30, "hyde_dense": 1.00,
    },
}


class HybridRetrievalEngine:
    """Multi-stage retrieval engine supporting S0..S5 presets and custom algorithm tuning."""

    def __init__(
        self,
        catalog: ProductCatalog,
        dense_retriever: DenseSemanticRetriever | None = None,
        max_cached_products: int = 240,
    ) -> None:
        self.catalog = catalog
        self.lexical_pool = LexicalRetrieverPool(max_cached_products=max_cached_products)
        self.qlm_pool = DirichletQLMPool(max_cached_products=max_cached_products)
        self.dense = dense_retriever
        self.reranker = MultiSignalReranker()

    def _collect_scores(
        self,
        asin: str,
        passages: list[dict[str, Any]],
        queries: list[str],
        strategy: str,
        hyde_doc: str | None,
        query_vector: np.ndarray | None,
    ) -> tuple[dict[str, np.ndarray], list[str], Any, str | None, Any]:
        lex = self.lexical_pool.get_or_build(asin, passages)
        score_map: dict[str, np.ndarray] = {}
        algos: list[str] = []
        fallback_note: str | None = None
        q_vec_out = query_vector

        def _multi_q(fn: Any) -> np.ndarray:
            arrs = [fn(q) for q in queries]
            return np.max(np.stack(arrs, axis=0), axis=0) if len(arrs) > 1 else arrs[0]

        if strategy in ("S1_bm25", "S3_hybrid_rrf", "S4_multi_algo_mmr", "S5_agentic_crag"):
            score_map["bm25"] = _multi_q(lex.score_bm25)
            algos.append("BM25Okapi")

        if strategy in ("S4_multi_algo_mmr", "S5_agentic_crag"):
            score_map["bm25_plus"] = _multi_q(lex.score_bm25_plus)
            score_map["phrase_tfidf"] = _multi_q(lex.score_phrase_tfidf)
            score_map["char_ngram"] = _multi_q(lex.score_char_ngram)
            qlm = self.qlm_pool.get_or_build(asin, passages)
            score_map["qlm_dirichlet"] = _multi_q(qlm.score)
            algos.extend(["BM25+", "Phrase-TFIDF", "Char-Ngram", "QLM-Dirichlet"])

        if strategy in ("S2_dense", "S3_hybrid_rrf", "S4_multi_algo_mmr", "S5_agentic_crag"):
            if self.dense is not None:
                try:
                    d_scores, q_vec_out = self.dense.score(asin, passages, queries[0], query_vector=query_vector)
                    for extra_q in queries[1:3]:
                        extra_s, _ = self.dense.score(asin, passages, extra_q)
                        d_scores = np.maximum(d_scores, extra_s)
                    score_map["dense"] = d_scores
                    algos.append("Dense-Gemini")
                    if hyde_doc and strategy == "S5_agentic_crag":
                        score_map["hyde_dense"] = self.dense.score_hyde(asin, passages, hyde_doc)
                        algos.append("HyDE-Dense")
                except Exception as exc:
                    fallback_note = f"Dense retrieval degraded to lexical fallback ({type(exc).__name__})"
                    if "bm25" not in score_map:
                        score_map["bm25"] = _multi_q(lex.score_bm25)
                        algos.append("BM25Okapi-Fallback")
            else:
                fallback_note = "Dense embedder disabled; using lexical suite"
                if "bm25" not in score_map:
                    score_map["bm25"] = _multi_q(lex.score_bm25)
                    algos.append("BM25Okapi")

        return score_map, algos, lex, fallback_note, q_vec_out

    def retrieve(
        self,
        asin: str,
        queries: list[str],
        strategy: str = "S5_agentic_crag",
        top_k: int = 8,
        fusion: str = "rrf",
        use_mmr: bool = True,
        mmr_lambda: float = 0.72,
        use_reranker: bool = True,
        intent: str = "general_product",
        hyde_doc: str | None = None,
        query_vector: np.ndarray | None = None,
    ) -> RetrievalTrace:
        t0 = time.perf_counter()
        if strategy == "S0_none" or not queries:
            return RetrievalTrace([], [], fusion, False, False, 0.0)

        passages = self.catalog.get_passages(asin)
        if not passages:
            return RetrievalTrace([], [], fusion, False, False, 0.0)

        n = len(passages)
        primary_q = queries[0]
        weights = dict(INTENT_WEIGHTS.get(intent, INTENT_WEIGHTS["general_product"]))
        score_map, algos, lex, fallback_note, q_vec_out = self._collect_scores(
            asin, passages, queries, strategy, hyde_doc, query_vector
        )

        fused = next(iter(score_map.values())).copy() if len(score_map) == 1 else fuse_scores(score_map, weights, method=fusion)
        pool_size = min(max(top_k * 3, 18), n)
        pool_indices = np.argsort(-fused, kind="stable")[:pool_size].tolist()

        apply_mmr = use_mmr and strategy in ("S4_multi_algo_mmr", "S5_agentic_crag") and len(pool_indices) > top_k
        if apply_mmr:
            sim_mat = lex.pairwise_similarity(pool_indices)
            selected_indices = mmr_select(
                pool_indices, fused[pool_indices], sim_mat,
                k=min(top_k + 4, len(pool_indices)), lambda_mult=mmr_lambda,
            )
        else:
            selected_indices = pool_indices[: min(top_k + 2, len(pool_indices))]

        apply_rerank = use_reranker and strategy in ("S4_multi_algo_mmr", "S5_agentic_crag")
        rerank_scores: dict[int, float] = {}
        if apply_rerank:
            cand_passages = [passages[i] for i in selected_indices]
            reranked = self.reranker.rerank(primary_q, cand_passages, fused[selected_indices], intent=intent)
            final_indices = [selected_indices[pos] for pos, _ in reranked[:top_k]]
            for pos, r_score in reranked[:top_k]:
                rerank_scores[selected_indices[pos]] = r_score
        else:
            final_indices = selected_indices[:top_k]

        hits: list[dict[str, Any]] = []
        for rank, idx in enumerate(final_indices, start=1):
            p = passages[idx]
            f_val = float(fused[idx])
            r_val = float(rerank_scores.get(idx, f_val))
            hits.append(
                {
                    **p,
                    "n": rank,
                    "score": round(r_val, 5),
                    "highlight": extract_highlight(primary_q, p["text"]),
                    "scores": {
                        "bm25": round(float(score_map["bm25"][idx]), 4) if "bm25" in score_map else 0.0,
                        "bm25_plus": round(float(score_map["bm25_plus"][idx]), 4) if "bm25_plus" in score_map else 0.0,
                        "phrase_tfidf": round(float(score_map["phrase_tfidf"][idx]), 4) if "phrase_tfidf" in score_map else 0.0,
                        "char_ngram": round(float(score_map["char_ngram"][idx]), 4) if "char_ngram" in score_map else 0.0,
                        "qlm_dirichlet": round(float(score_map["qlm_dirichlet"][idx]), 4) if "qlm_dirichlet" in score_map else 0.0,
                        "dense": round(float(score_map["dense"][idx]), 4) if "dense" in score_map else 0.0,
                        "hyde_dense": round(float(score_map["hyde_dense"][idx]), 4) if "hyde_dense" in score_map else 0.0,
                        "fused": round(f_val, 5),
                        "rerank": round(r_val, 5),
                    },
                }
            )

        return RetrievalTrace(
            passages=hits,
            algorithms_used=algos,
            fusion_method=fusion,
            mmr_enabled=apply_mmr,
            reranker_enabled=apply_rerank,
            retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            fallback_note=fallback_note,
            query_vector=q_vec_out,
        )
