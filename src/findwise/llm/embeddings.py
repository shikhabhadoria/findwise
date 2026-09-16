"""Batched Gemini embedding client with header auth, circuit breaker, and SQLite cache."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from findwise.llm.circuit_breaker import CircuitBreaker, CircuitBreakerOpenError
from findwise.logging_config import redact_secrets
from findwise.storage.vector_cache import VectorCache

EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
MAX_BATCH = 100
MAX_WORDS = 1000


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails."""


class GeminiEmbedder:
    """Produces unit-normalized float32 embeddings backed by persistent VectorCache."""

    def __init__(
        self,
        api_key: str,
        vector_cache: VectorCache,
        model: str = "gemini-embedding-001",
        dimensions: int = 768,
        workers: int = 3,
        timeout: float = 20.0,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self.cache = vector_cache
        self.model = model
        self.dimensions = dimensions
        self.workers = workers
        self.timeout = timeout
        self.breaker = circuit_breaker or CircuitBreaker("gemini_embed", failure_threshold=4, recovery_timeout=30.0)
        self._session = requests.Session()

    def embed(self, texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)

        keys = [VectorCache.make_key(self.model, task, t) for t in texts]
        found = self.cache.get_many(keys)
        missing_idx = [i for i, k in enumerate(keys) if k not in found]

        if missing_idx:
            if not self._api_key:
                raise EmbeddingError("GEMINI_API_KEY is not configured")
            if not self.breaker.allow_request():
                raise CircuitBreakerOpenError("Gemini embedding circuit breaker is OPEN")

            batches = [missing_idx[i : i + MAX_BATCH] for i in range(0, len(missing_idx), MAX_BATCH)]
            if len(batches) == 1:
                vecs = self._call_batch([texts[i] for i in batches[0]], task)
                new_items = {keys[i]: v for i, v in zip(batches[0], vecs, strict=True)}
                self.cache.put_many(new_items)
                found.update(new_items)
            else:
                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    results = list(pool.map(lambda b: self._call_batch([texts[i] for i in b], task), batches))
                new_items: dict[str, np.ndarray] = {}
                for b, vecs in zip(batches, results, strict=True):
                    for i, v in zip(b, vecs, strict=True):
                        new_items[keys[i]] = v
                self.cache.put_many(new_items)
                found.update(new_items)

        return np.stack([found[k] for k in keys]).astype(np.float32)

    def _call_batch(self, texts: list[str], task: str, retries: int = 3) -> np.ndarray:
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        body = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "taskType": task,
                    "outputDimensionality": self.dimensions,
                    "content": {"parts": [{"text": " ".join(t.split()[:MAX_WORDS]) or "-"}]},
                }
                for t in texts
            ]
        }
        url = EMBED_URL.format(model=self.model)
        last_err = "unknown embedding error"

        for attempt in range(retries + 1):
            try:
                resp = self._session.post(url, headers=headers, json=body, timeout=self.timeout)
                if resp.status_code == 200:
                    raw = np.array([e["values"] for e in resp.json()["embeddings"]], dtype=np.float32)
                    norms = np.linalg.norm(raw, axis=1, keepdims=True)
                    norms = np.where(norms == 0.0, 1.0, norms)
                    self.breaker.record_success()
                    return raw / norms
                last_err = redact_secrets(f"HTTP {resp.status_code}: {resp.text[:200]}")
                if resp.status_code not in (429, 500, 502, 503, 504):
                    break
            except (requests.Timeout, requests.ConnectionError, KeyError, ValueError) as exc:
                last_err = redact_secrets(f"{type(exc).__name__}: {exc}")
            if attempt < retries:
                time.sleep(min(2**attempt, 8))

        self.breaker.record_failure()
        raise EmbeddingError(last_err)
