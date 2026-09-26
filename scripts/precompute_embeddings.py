#!/usr/bin/env python3
"""Precompute and persist Gemini passage embeddings for top featured products."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from findwise.config import get_settings
from findwise.llm.embeddings import GeminiEmbedder
from findwise.storage.catalog import ProductCatalog
from findwise.storage.vector_cache import VectorCache


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute embeddings for featured catalog products.")
    parser.add_argument("--limit", type=int, default=60, help="Number of featured products to pre-warm.")
    args = parser.parse_args()

    cfg = get_settings()
    catalog = ProductCatalog(cfg.processed_data_dir, cfg.default_chunk_words, cfg.default_chunk_overlap)
    vcache = VectorCache(cfg.embedding_cache_path, max_ram_products=cfg.max_cached_products)
    embedder = GeminiEmbedder(cfg.gemini_api_key, vcache, cfg.embedding_model, cfg.embedding_dim)

    asins = catalog.featured[: args.limit]
    t0 = time.perf_counter()
    total_chunks = 0
    for idx, asin in enumerate(asins, start=1):
        passages = catalog.get_passages(asin)
        texts = [p["text"] for p in passages]
        embedder.embed(texts, task="RETRIEVAL_DOCUMENT")
        total_chunks += len(texts)
        if idx % 10 == 0 or idx == len(asins):
            print(f"[{idx}/{len(asins)}] cached {total_chunks} passages ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
