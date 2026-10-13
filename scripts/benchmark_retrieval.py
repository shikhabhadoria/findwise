#!/usr/bin/env python3
"""Offline retrieval benchmark comparing BM25, Dense, Hybrid RRF, and Multi-Algo+MMR+Rerank."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from findwise.agent.router import route_query
from findwise.config import get_settings
from findwise.evaluation.metrics import aggregate_metrics, compute_ir_metrics
from findwise.evaluation.perturb import add_typos
from findwise.llm.embeddings import GeminiEmbedder
from findwise.retrieval.dense import DenseSemanticRetriever
from findwise.retrieval.engine import HybridRetrievalEngine
from findwise.storage.catalog import ProductCatalog
from findwise.storage.vector_cache import VectorCache


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Findwise retrieval strategies.")
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--typos", action="store_true", help="Evaluate under 18% typo perturbation.")
    parser.add_argument("--no-dense", action="store_true", help="Benchmark lexical/probabilistic only.")
    args = parser.parse_args()

    cfg = get_settings()
    catalog = ProductCatalog(cfg.processed_data_dir, cfg.default_chunk_words, cfg.default_chunk_overlap)
    dense = None
    if not args.no_dense and cfg.gemini_api_key:
        vcache = VectorCache(cfg.embedding_cache_path)
        dense = DenseSemanticRetriever(GeminiEmbedder(cfg.gemini_api_key, vcache, cfg.embedding_model, cfg.embedding_dim))
    engine = HybridRetrievalEngine(catalog, dense_retriever=dense)

    df = pd.read_csv(cfg.processed_data_dir / "test.csv")
    df = df[df["answer_kb_overlap"] >= 0.5].sample(n=min(args.samples, len(df)), random_state=42)

    strategies = ["S1_bm25", "S4_multi_algo_mmr"] if args.no_dense else ["S1_bm25", "S2_dense", "S3_hybrid_rrf", "S4_multi_algo_mmr"]
    report = {}
    for strat in strategies:
        rows = []
        for row in df.itertuples(index=False):
            q = add_typos(str(row.question), seed=42) if args.typos else str(row.question)
            intent = route_query(q).intent
            res = engine.retrieve(str(row.asin), [q], strategy=strat, top_k=8, intent=intent)
            rows.append(compute_ir_metrics(str(row.answer), res.passages, ks=(1, 3, 5, 8)))
        report[strat] = aggregate_metrics(rows)

    print(json.dumps({"samples": len(df), "typos": args.typos, "results": report}, indent=2))


if __name__ == "__main__":
    main()
