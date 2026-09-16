"""Production Gemini API client with header auth, retries, caching, and circuit breaker."""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import requests

from findwise.llm.circuit_breaker import CircuitBreaker, CircuitBreakerOpenError
from findwise.logging_config import redact_secrets

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RETRYABLE = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when Gemini generation fails after retries or breaker trips."""


class GeminiClient:
    """Thread-safe Gemini REST client using x-goog-api-key header authentication."""

    def __init__(
        self,
        api_key: str,
        cache_path: Path | None = None,
        timeout: float = 22.0,
        max_retries: int = 2,
        use_cache: bool = True,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self.timeout = timeout
        self.max_retries = max_retries
        self.use_cache = use_cache and cache_path is not None
        self.breaker = circuit_breaker or CircuitBreaker("gemini_llm")
        self._session = requests.Session()
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

        if self.use_cache and cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(cache_path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, value TEXT)")
            self._conn.commit()

    def generate(
        self,
        model: str,
        prompt: str,
        schema: dict[str, Any] | None = None,
        thinking_level: str = "low",
        system: str | None = None,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        gen_cfg: dict[str, Any] = {"temperature": temperature}
        if thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
        if schema:
            gen_cfg["responseMimeType"] = "application/json"
            gen_cfg["responseSchema"] = schema

        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}

        cache_key = hashlib.sha256(json.dumps([model, body], sort_keys=True).encode()).hexdigest()
        if self.use_cache:
            hit = self._cache_get(cache_key)
            if hit is not None:
                return {**hit, "cached": True}

        if not self._api_key:
            raise LLMError("GEMINI_API_KEY is not configured")
        if not self.breaker.allow_request():
            raise CircuitBreakerOpenError("Gemini LLM circuit breaker is OPEN")

        result = self._call_with_retries(model, body)
        if schema:
            try:
                result["json"] = json.loads(result["text"])
            except json.JSONDecodeError as exc:
                self.breaker.record_failure()
                raise LLMError(f"Malformed JSON from Gemini: {exc}") from exc

        if self.use_cache:
            self._cache_put(cache_key, result)
        return {**result, "cached": False}

    def _call_with_retries(self, model: str, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._api_key}
        url = GEMINI_URL.format(model=model)
        last_error = "unknown error"

        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                resp = self._session.post(url, headers=headers, json=body, timeout=self.timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    parts = data["candidates"][0]["content"].get("parts", [])
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    usage = data.get("usageMetadata", {})
                    self.breaker.record_success()
                    return {
                        "text": text,
                        "usage": {
                            "promptTokenCount": int(usage.get("promptTokenCount", 0)),
                            "candidatesTokenCount": int(usage.get("candidatesTokenCount", 0)),
                            "thoughtsTokenCount": int(usage.get("thoughtsTokenCount", 0)),
                        },
                        "latency_ms": round((time.perf_counter() - start) * 1000.0, 1),
                    }
                last_error = redact_secrets(f"HTTP {resp.status_code}: {resp.text[:220]}")
                if resp.status_code not in RETRYABLE:
                    break
            except (requests.Timeout, requests.ConnectionError, KeyError, IndexError, ValueError) as exc:
                last_error = redact_secrets(f"{type(exc).__name__}: {exc}")
            if attempt < self.max_retries:
                time.sleep(min(2**attempt, 8) + random.uniform(0.05, 0.35))

        self.breaker.record_failure()
        raise LLMError(last_error)

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if self._conn is None:
            return None
        with self._lock:
            row = self._conn.execute("SELECT value FROM llm_cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def _cache_put(self, key: str, value: dict[str, Any]) -> None:
        if self._conn is None:
            return
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO llm_cache VALUES (?, ?)", (key, json.dumps(value)))
            self._conn.commit()
