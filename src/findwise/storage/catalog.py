"""Thread-safe product catalog and bounded-LRU per-product passage store."""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pandas as pd

from findwise.core.chunking import chunk_text


class ProductCatalog:
    """Loads processed Parquet KB and serves bounded-memory per-product chunks."""

    def __init__(
        self,
        processed_dir: Path,
        chunk_words: int = 120,
        chunk_overlap: int = 24,
        max_cached_products: int = 10000,
    ) -> None:
        self.processed_dir = processed_dir
        self.chunk_words = chunk_words
        self.chunk_overlap = chunk_overlap
        self.max_cached_products = max_cached_products
        self._lock = threading.Lock()
        self._chunk_cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

        kb_path = processed_dir / "knowledge_base.parquet"
        if not kb_path.exists():
            raise FileNotFoundError(
                f"Knowledge base not found at {kb_path}. Run `python scripts/ingest_dataset.py` first."
            )

        self._kb = pd.read_parquet(kb_path)
        self._by_asin_indices: dict[str, list[int]] = {}
        for idx, asin in enumerate(self._kb["asin"].tolist()):
            self._by_asin_indices.setdefault(asin, []).append(idx)

        self.products: dict[str, dict[str, Any]] = {}
        self.featured: list[str] = []
        self._build_catalogue()

    def _build_catalogue(self) -> None:
        info_df = self._kb[self._kb["source"] == "product_info"]
        rev_df = self._kb[self._kb["source"] == "review"]
        rev_counts = rev_df.groupby("asin").size().to_dict()
        rev_ratings = rev_df.groupby("asin")["rating"].mean().to_dict()

        examples: dict[str, list[str]] = {}
        test_csv = self.processed_dir / "test.csv"
        if test_csv.exists():
            test_df = pd.read_csv(test_csv)
            for asin, grp in test_df.groupby("asin"):
                examples[str(asin)] = grp["question"].head(5).tolist()

        for row in info_df.itertuples(index=False):
            asin = str(row.asin)
            lines = str(row.text).split("\n")
            title = lines[0].removeprefix("Product: ").strip() if lines else asin
            meta = dict(line.split(": ", 1) for line in lines[1:] if ": " in line)
            avg_r = rev_ratings.get(asin)
            self.products[asin] = {
                "asin": asin,
                "title": title,
                "brand": meta.get("Brand", ""),
                "price": meta.get("Price", ""),
                "reviews": int(rev_counts.get(asin, 0)),
                "avg_rating": round(float(avg_r), 2) if avg_r is not None and pd.notna(avg_r) else None,
                "examples": examples.get(asin, []),
            }

        # Prioritize unseen test-split products with rich review coverage
        test_asins = [a for a in examples if a in self.products]
        test_asins.sort(key=lambda a: self.products[a]["reviews"], reverse=True)
        other_asins = [a for a in self.products if a not in examples]
        self.featured = (test_asins + other_asins)[:500]

    def has_product(self, asin: str) -> bool:
        return asin in self.products

    def get_product(self, asin: str) -> dict[str, Any] | None:
        return self.products.get(asin)

    def get_title(self, asin: str) -> str:
        prod = self.products.get(asin)
        return prod["title"] if prod else "this product"

    def search_products(self, query: str = "", limit: int = 25) -> list[dict[str, Any]]:
        words = query.lower().split()
        if not words:
            return [self.products[a] for a in self.featured[:limit]]
        matches: list[dict[str, Any]] = []
        for prod in self.products.values():
            haystack = f"{prod['title']} {prod['brand']} {prod['asin']}".lower()
            if all(w in haystack for w in words):
                matches.append(prod)
                if len(matches) >= limit * 3:
                    break
        matches.sort(key=lambda p: (len(p["examples"]) > 0, p["reviews"]), reverse=True)
        return matches[:limit]

    def get_passages(self, asin: str) -> list[dict[str, Any]]:
        """Return sentence-aware chunks for one product, backed by a bounded LRU cache."""
        with self._lock:
            cached = self._chunk_cache.get(asin)
            if cached is not None:
                self._chunk_cache.move_to_end(asin)
                return cached

        indices = self._by_asin_indices.get(asin, [])
        if not indices:
            return []

        sub = self._kb.iloc[indices]
        passages: list[dict[str, Any]] = []
        for doc in sub.itertuples(index=False):
            rating = None if pd.isna(doc.rating) else float(doc.rating)
            pieces = chunk_text(str(doc.text), self.chunk_words, self.chunk_overlap)
            for idx, piece in enumerate(pieces):
                passages.append(
                    {
                        "chunk_id": f"{doc.doc_id}#{idx}",
                        "doc_id": str(doc.doc_id),
                        "asin": str(doc.asin),
                        "source": str(doc.source),
                        "rating": rating,
                        "text": piece,
                    }
                )

        with self._lock:
            self._chunk_cache[asin] = passages
            self._chunk_cache.move_to_end(asin)
            while len(self._chunk_cache) > self.max_cached_products:
                self._chunk_cache.popitem(last=False)
        return passages

    def stats(self) -> dict[str, int]:
        with self._lock:
            cached = len(self._chunk_cache)
        return {
            "total_products": len(self.products),
            "total_documents": len(self._kb),
            "cached_product_indexes": cached,
        }
