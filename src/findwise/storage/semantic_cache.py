"""Two-tier exact + dense semantic response cache scoped per product & config."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np


class SemanticResponseCache:
    """Short-circuits repeated and semantically equivalent shopper queries.

    Tier 1: Exact normalized hash lookup (<1ms).
    Tier 2: Per-product cosine similarity over query embeddings (>= threshold).
    """

    def __init__(
        self,
        db_path: Path,
        similarity_threshold: float = 0.96,
        ttl_seconds: int = 86400,
        max_entries_per_product: int = 64,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries_per_product = max_entries_per_product
        self._lock = threading.Lock()

        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS semantic_cache (
                cache_key TEXT PRIMARY KEY,
                asin TEXT NOT NULL,
                config_sig TEXT NOT NULL,
                normalized_q TEXT NOT NULL,
                embedding BLOB,
                response_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_semcache_asin_cfg ON semantic_cache(asin, config_sig)"
        )
        self._conn.commit()

    @staticmethod
    def exact_key(asin: str, config_sig: str, normalized_q: str) -> str:
        raw = f"{asin}|{config_sig}|{normalized_q.lower().strip()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def lookup(
        self,
        asin: str,
        config_sig: str,
        normalized_q: str,
        query_vec: np.ndarray | None = None,
    ) -> tuple[dict[str, Any] | None, str, float | None]:
        """Return (payload, status ['miss'|'exact'|'semantic'], similarity)."""
        now = time.time()
        cutoff = now - self.ttl_seconds
        key = self.exact_key(asin, config_sig, normalized_q)

        with self._lock:
            row = self._conn.execute(
                "SELECT response_json, created_at FROM semantic_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row and row[1] >= cutoff:
                return json.loads(row[0]), "exact", 1.0

            if query_vec is None:
                return None, "miss", None

            candidates = self._conn.execute(
                """
                SELECT embedding, response_json, created_at
                FROM semantic_cache
                WHERE asin = ? AND config_sig = ? AND embedding IS NOT NULL AND created_at >= ?
                ORDER BY created_at DESC LIMIT ?
                """,
                (asin, config_sig, cutoff, self.max_entries_per_product),
            ).fetchall()

        best_sim = -1.0
        best_json: str | None = None
        q_norm = query_vec.astype(np.float32)
        for blob, payload_json, _ in candidates:
            vec = np.frombuffer(blob, dtype=np.float32)
            if vec.shape == q_norm.shape:
                sim = float(np.dot(q_norm, vec))
                if sim > best_sim:
                    best_sim = sim
                    best_json = payload_json

        if best_json is not None and best_sim >= self.similarity_threshold:
            return json.loads(best_json), "semantic", round(best_sim, 4)
        return None, "miss", None

    def store(
        self,
        asin: str,
        config_sig: str,
        normalized_q: str,
        response_payload: dict[str, Any],
        query_vec: np.ndarray | None = None,
    ) -> None:
        key = self.exact_key(asin, config_sig, normalized_q)
        blob = query_vec.astype(np.float32).tobytes() if query_vec is not None else None
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO semantic_cache
                (cache_key, asin, config_sig, normalized_q, embedding, response_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (key, asin, config_sig, normalized_q, blob, json.dumps(response_payload), now),
            )
            self._conn.commit()

    def prune_expired(self) -> int:
        cutoff = time.time() - self.ttl_seconds
        with self._lock:
            cur = self._conn.execute("DELETE FROM semantic_cache WHERE created_at < ?", (cutoff,))
            self._conn.commit()
            return cur.rowcount
