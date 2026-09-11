"""Persistent WAL-mode SQLite embedding cache with bounded in-memory LRU."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np


class VectorCache:
    """Stores unit-normalized float32 embeddings on disk and keeps hot products in LRU RAM."""

    def __init__(self, db_path: Path, max_ram_products: int = 240) -> None:
        self.db_path = db_path
        self.max_ram_products = max_ram_products
        self._lock = threading.Lock()
        self._ram_products: OrderedDict[str, np.ndarray] = OrderedDict()

        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings ("
            "key TEXT PRIMARY KEY, dim INTEGER NOT NULL, vec BLOB NOT NULL)"
        )
        self._conn.commit()

    @staticmethod
    def make_key(model: str, task: str, text: str) -> str:
        return hashlib.sha256(f"{model}|{task}|{text}".encode("utf-8")).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        if not keys:
            return {}
        found: dict[str, np.ndarray] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                batch = keys[i : i + 500]
                placeholders = ",".join("?" * len(batch))
                rows = self._conn.execute(
                    f"SELECT key, vec FROM embeddings WHERE key IN ({placeholders})", batch
                ).fetchall()
                for k, blob in rows:
                    found[k] = np.frombuffer(blob, dtype=np.float32).copy()
        return found

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        if not items:
            return
        rows = [(k, int(v.shape[0]), v.astype(np.float32).tobytes()) for k, v in items.items()]
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO embeddings (key, dim, vec) VALUES (?, ?, ?)", rows
            )
            self._conn.commit()

    def get_product_matrix(self, asin: str) -> np.ndarray | None:
        with self._lock:
            mat = self._ram_products.get(asin)
            if mat is not None:
                self._ram_products.move_to_end(asin)
            return mat

    def put_product_matrix(self, asin: str, matrix: np.ndarray) -> None:
        with self._lock:
            self._ram_products[asin] = matrix
            self._ram_products.move_to_end(asin)
            while len(self._ram_products) > self.max_ram_products:
                self._ram_products.popitem(last=False)

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()
        return int(row[0]) if row else 0
