# System Architecture

Findwise separates HTTP transport, abuse control, storage, information retrieval, LLM fault tolerance, and agentic orchestration into clean, independently testable packages under `src/findwise/`.

## Package Layout

- `core/`: Pydantic v2 API contracts, HTML/PII text hygiene, technical entity extractor, sentence-aware overlapping chunker, and deterministic Amazon dataset ETL (`ingestion.py`).
- `storage/`:
  - `catalog.py`: Loads `knowledge_base.parquet` once and builds per-product chunks on demand inside a bounded LRU (`MAX_CACHED_PRODUCTS=240`) to keep RSS flat on small VMs.
  - `vector_cache.py`: Persistent WAL SQLite blob store for unit-normalized `float32` embeddings with an in-RAM LRU matrix cache.
  - `semantic_cache.py`: Exact hash + per-product cosine similarity (`>= 0.96`) response cache that short-circuits paraphrased shopper queries in under 30 ms.
  - `sqlite_store.py`: Indexed WAL SQLite telemetry replacing full-file JSONL scans; tracks rolling latency percentiles, grounding scores, deduplicated feedback, and persistent daily LLM budgets.
- `llm/`:
  - `circuit_breaker.py`: Thread-safe `CLOSED -> OPEN -> HALF_OPEN` state machine isolating Gemini outages.
  - `client.py` & `embeddings.py`: Send API keys exclusively via `x-goog-api-key` headers (never URL query strings), enforce timeouts + jittered backoff, and redact keys from all error strings.
- `retrieval/`: Six distinct retrieval scorers, three fusion operators, MMR diversification, and a 6-feature LTR reranker.
- `agent/`: Intent router, query decomposer/expander/HyDE, CRAG sufficiency grader, grounded prompts, Self-RAG verifier, and SSE-capable state-machine orchestrator.
- `security/`: Prompt-injection heuristics, trusted-proxy IP resolution, multi-tier token bucket + sliding-window rate limiter, body-size limits, and security headers.
- `api/`: FastAPI routers, single-flight request coalescing (`_inflight` future table), bounded concurrency semaphore, and Prometheus exporter.

## Memory & Concurrency Design

1. **Bounded RAM**: All per-product caches (`ProductCatalog`, `LexicalRetrieverPool`, `DirichletQLMPool`, `VectorCache`) use strict `OrderedDict` LRU eviction.
2. **Single-Flight Coalescing**: Concurrent identical `/ask` requests share a single in-flight execution future rather than issuing duplicate Gemini calls.
3. **Bounded Thread Pool**: `/compare` and concurrent requests share a bounded `BoundedSemaphore(MAX_CONCURRENT_LLM_CALLS)` instead of spawning unbounded pools per HTTP request.
