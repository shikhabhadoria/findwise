"""Shared pytest fixtures building an offline catalog and deterministic mock LLM/embedder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from findwise.api.main import create_app
from findwise.api.service import RAGApplicationService
from findwise.config import Settings
from findwise.llm.circuit_breaker import CircuitBreaker
from findwise.retrieval.dense import DenseSemanticRetriever
from findwise.storage.catalog import ProductCatalog
from findwise.storage.vector_cache import VectorCache


class FakeEmbedder:
    """Deterministic hash-projection embedder (zero external API calls)."""

    def __init__(self, cache: VectorCache, dim: int = 64) -> None:
        self.cache = cache
        self.dimensions = dim
        self.breaker = CircuitBreaker("fake_embed")

    def embed(self, texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        vecs = []
        for t in texts:
            v = np.zeros(self.dimensions, dtype=np.float32)
            for tok in t.lower().split():
                h = int(hashlib.sha256(tok.encode()).hexdigest()[:8], 16)
                v[h % self.dimensions] += 1.0
            norm = float(np.linalg.norm(v))
            vecs.append(v / norm if norm > 0 else np.ones(self.dimensions, dtype=np.float32) / np.sqrt(self.dimensions))
        return np.stack(vecs) if vecs else np.zeros((0, self.dimensions), dtype=np.float32)


class FakeLLMClient:
    """Deterministic Gemini client stub for unit & API integration tests."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0
        self.breaker = CircuitBreaker("fake_llm")

    def generate(self, model: str, prompt: str, schema: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        if self.fail:
            from findwise.llm.client import LLMError
            raise LLMError("Simulated HTTP 503 outage")
        if schema is None:
            return {
                "text": "Dual USB car charger with 2.1A output charges iPad and Galaxy S4 with soft blue LED.",
                "usage": {"promptTokenCount": 40, "candidatesTokenCount": 20, "thoughtsTokenCount": 0},
                "latency_ms": 12.0,
                "cached": False,
            }
        reply = {
            "answer": "Yes, this dual USB car charger delivers 2.1A and charges an iPad reliably [1].",
            "yes_no": "yes",
            "not_sure": False,
            "confidence": 0.91,
            "consensus": "Product spec and 2 reviews confirm 2.1A iPad charging.",
            "sources": [1, 2, 99],
        }
        return {
            "text": json.dumps(reply),
            "json": reply,
            "usage": {"promptTokenCount": 140, "candidatesTokenCount": 28, "thoughtsTokenCount": 0},
            "latency_ms": 18.5,
            "cached": False,
        }


@pytest.fixture()
def sample_processed_dir(tmp_path: Path) -> Path:
    processed = tmp_path / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    kb = pd.DataFrame([
        {
            "doc_id": "TESTCHARGER_info", "asin": "TESTCHARGER", "source": "product_info", "rating": np.nan,
            "text": "Product: PowerDrive Dual USB Car Charger 2.1A\nBrand: Anker\nPrice: $11.99\n"
                    "Description: Compact dual port 5V 2.1A USB car charger compatible with iPad, iPhone 6, "
                    "and Samsung Galaxy S4. Features soft blue LED power indicator light and surge protection.",
            "split": "test",
        },
        {"doc_id": "TESTCHARGER_review_0", "asin": "TESTCHARGER", "source": "review", "rating": 5.0,
         "text": "Fast iPad charging! Charges my iPad Air and Galaxy S4 together without overheating.", "split": "test"},
        {"doc_id": "TESTCHARGER_review_1", "asin": "TESTCHARGER", "source": "review", "rating": 4.0,
         "text": "Fits tightly in my Honda Civic lighter socket. Blue LED is gentle at night.", "split": "test"},
        {"doc_id": "TESTCHARGER_review_2", "asin": "TESTCHARGER", "source": "review", "rating": 2.0,
         "text": "Stopped working after three months on bumpy roads, replaced by support.", "split": "test"},
        {"doc_id": "TESTCHARGER_review_3", "asin": "TESTCHARGER", "source": "review", "rating": 5.0,
         "text": "Great compact adapter. Does NOT include a lightning cable, bring your own USB cable.", "split": "test"},
    ])
    kb.to_parquet(processed / "knowledge_base.parquet", index=False)
    pd.DataFrame([{
        "qid": "q00001", "asin": "TESTCHARGER", "product_title": "PowerDrive Dual USB Car Charger 2.1A",
        "question_type": "yes/no", "answer_type": "Yes", "question": "Can it charge an iPad?",
        "answer": "Yes, the 2.1A port charges an iPad.", "answer_kb_overlap": 1.0, "answer_time": 1700000000,
    }]).to_csv(processed / "test.csv", index=False)
    return processed


@pytest.fixture()
def test_service(tmp_path: Path, sample_processed_dir: Path) -> RAGApplicationService:
    settings = Settings(
        data_dir=str(tmp_path), cache_dir=str(tmp_path / "cache"),
        db_path=str(tmp_path / "cache" / "telemetry.sqlite"),
        gemini_api_key="test-key", rate_limit_per_minute=10, rate_limit_burst=5, global_daily_llm_calls=50,
    )
    catalog = ProductCatalog(sample_processed_dir, chunk_words=120, chunk_overlap=24)
    dense = DenseSemanticRetriever(FakeEmbedder(VectorCache(tmp_path / "cache" / "emb.sqlite"), dim=64))  # type: ignore[arg-type]
    return RAGApplicationService(settings=settings, catalog=catalog, llm_client=FakeLLMClient(), dense_retriever=dense)  # type: ignore[arg-type]


@pytest.fixture()
def test_app(test_service: RAGApplicationService):
    return create_app(settings=test_service.settings, service=test_service, skip_warmup=True)
