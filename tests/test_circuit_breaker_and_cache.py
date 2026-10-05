"""Tests for CircuitBreaker state transitions and two-tier SemanticResponseCache."""

from pathlib import Path

import numpy as np

from findwise.llm.circuit_breaker import CircuitBreaker
from findwise.storage.semantic_cache import SemanticResponseCache


def test_circuit_breaker_lifecycle():
    cb = CircuitBreaker("test", failure_threshold=2, recovery_timeout=0.05)
    assert cb.state == "CLOSED" and cb.allow_request()
    cb.record_failure()
    assert cb.state == "CLOSED"
    cb.record_failure()
    assert cb.state == "OPEN" and not cb.allow_request()
    import time
    time.sleep(0.06)
    assert cb.state == "HALF_OPEN" and cb.allow_request()
    cb.record_success()
    assert cb.state == "CLOSED"


def test_semantic_response_cache_exact_and_cosine_hit(tmp_path: Path):
    cache = SemanticResponseCache(tmp_path / "sem.sqlite", similarity_threshold=0.95)
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.99, 0.141, 0.0], dtype=np.float32)
    v2 /= np.linalg.norm(v2)
    v_far = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    cache.store("A1", "cfg1", "can it charge an ipad", {"answer": "Yes"}, query_vec=v1)
    hit, status, sim = cache.lookup("A1", "cfg1", "can it charge an ipad", query_vec=v1)
    assert hit == {"answer": "Yes"} and status == "exact" and sim == 1.0

    hit2, status2, sim2 = cache.lookup("A1", "cfg1", "will this charge my ipad", query_vec=v2)
    assert hit2 == {"answer": "Yes"} and status2 == "semantic" and sim2 is not None and sim2 >= 0.95

    miss, status3, _ = cache.lookup("A1", "cfg1", "is it waterproof", query_vec=v_far)
    assert miss is None and status3 == "miss"
