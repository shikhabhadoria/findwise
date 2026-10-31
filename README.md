# Findwise — Production Agentic Hybrid RAG Platform

[![CI](https://github.com/shikhabhadoria/findwise/actions/workflows/ci.yml/badge.svg)](https://github.com/shikhabhadoria/findwise/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-3.8_Flash_%2B_Embedding_001-4285F4)

**Findwise** is an industry-grade, public-ready **Agentic Hybrid Retrieval-Augmented Generation** system built for grounded e-commerce product intelligence over **3,614 Amazon products** and **108,788 specifications & customer reviews**.

**Live Deployments:**
- Primary Workbench: `https://ragsystem.shikhabhadoria.online`
- Mirror Workbench: `https://ragsystem.yashgoyal.site`
- Live SRE Telemetry: `/monitor` · Interactive OpenAPI: `/docs` · Prometheus Metrics: `/metrics`

---

## Why Findwise Is Not a Toy RAG

| Layer | Production Capability |
|---|---|
| **6-Algorithm Retrieval** | Parallel `BM25Okapi`, `BM25+`, `Word Bigram TF-IDF`, `Char N-gram TF-IDF (3-5g)` for typo immunity, `Query-Likelihood Language Model (Dirichlet smoothing)`, and `Gemini Dense Embeddings (768d)` + `HyDE` |
| **3 Fusion Modes** | Intent-adaptive **Weighted RRF**, **DBSF (3-Sigma Z-Score)**, and **CombMNZ** (selectable live per query) |
| **Diversity & Reranking** | **Maximal Marginal Relevance (MMR)** to eliminate redundant review clusters + **6-feature LTR Multi-Signal Reranker** (fusion, entity overlap, bigram proximity, source authority prior, length curve) |
| **Agentic CRAG + Self-RAG** | Deterministic Intent Router -> Query Decomposition -> 2-Tier Semantic Cache (`cos >= 0.96`) -> CRAG Evidence Sufficiency Grader -> **Adaptive Hop-2 Corrective Retrieval (HyDE + Lexical Expansion)** -> Grounded Citation Synthesis -> **Self-RAG Faithfulness & Entity Verifier** |
| **Real-Time SSE Streaming** | `POST /api/v1/agent/stream` streams every agent graph node transition and millisecond latency to the browser |
| **Public Abuse Protection** | Trusted-proxy IP extraction (Caddy/Cloudflare safe), 4-window token-bucket rate limiter (burst/min/hr/day), endpoint cost weighting, persistent SQLite **global daily LLM token/call circuit breaker**, prompt-injection guardrails, single-flight coalescing, header-only Gemini auth, and secret-redacting JSON logs |
| **Low-Memory Architecture** | Bounded LRU per-product lexical/vector caches + WAL-mode SQLite persistence runs smoothly inside a **768 MB Docker memory cap** |

---

## Architecture Overview

```
Client Browser / API Caller
        │  HTTPS (Caddy Reverse Proxy, X-Forwarded-For)
        ▼
FastAPI Gateway (SecurityHeaders · BodyCap 32KB · RequestID · CORS)
        │
        ├──► Trusted-Proxy Multi-Tier Rate Limiter (Burst/Min/Hr/Day + Endpoint Cost Weights)
        ├──► Persistent Global Daily Budget Guard (SQLite WAL) + Single-Flight Coalescer
        │
        ▼
AgenticRAGOrchestrator (SSE Streaming / Sync)
   1. Input Guardrails & PII Masker (blocks prompt injection, spam, redacts email/phone/card)
   2. Intent Router (compatibility | fact_lookup | opinion_consensus | comparative_multi_hop)
   3. Two-Tier Semantic Cache (Exact hash + per-product cosine >= 0.96 -> <30ms, $0)
   4. HybridRetrievalEngine
        ├── BM25Okapi + BM25+ + Phrase TF-IDF (1-2g) + Char N-gram (3-5g)
        ├── QLM-Dirichlet (Bayesian background smoothing, mu=250)
        ├── Dense Cosine (gemini-embedding-001) + HyDE Document-Space Matching
        └── Fusion (wRRF / DBSF / CombMNZ) -> MMR Diversification -> LTR Reranker
   5. CRAG Evidence Grader -> Triggers Hop-2 Corrective Retrieval if AMBIGUOUS / INSUFFICIENT
   6. Gemini 3.8 Flash Synthesis (x-goog-api-key header, Circuit Breaker, Structured JSON)
   7. Self-RAG Citation & Entity Grounding Verifier (drops invalid cites, computes grounding %)
```

---

## Quick Start

```bash
# 1. Install
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # set GEMINI_API_KEY

# 2. Ingest & build leakage-free Parquet knowledge base (~1 min)
python scripts/ingest_dataset.py

# 3. Pre-warm featured product embeddings (optional, accelerates dense retrieval)
python scripts/precompute_embeddings.py --limit 60

# 4. Run test suite (zero network calls)
pytest -v

# 5. Launch API + Interactive Workbench
uvicorn findwise.api.main:app --host 0.0.0.0 --port 6060
```

Or run with Docker:
```bash
docker compose up -d --build
```

---

## API Reference

| Method | Endpoint | Cost | Description |
|---|---|---|---|
| `POST` | `/api/v1/agent/stream` | 1.25 | SSE stream of live agent graph steps + grounded final answer |
| `POST` | `/api/v1/ask` | 1.00 | Synchronous agentic RAG query with verification report & score breakdown |
| `POST` | `/api/v1/retrieve` | 0.50 | Zero-LLM-cost 6-algorithm retrieval & score inspection |
| `POST` | `/api/v1/compare` | 2.0–3.0 | Side-by-side comparison across up to 4 strategies |
| `GET` | `/api/v1/products` | 0.00 | Search 3,614 products by title, brand, or ASIN |
| `POST` | `/api/v1/feedback` | 0.00 | Deduplicated per-client thumbs up/down linked to verified `request_id` |
| `GET` | `/api/v1/limits` | 0.00 | Real-time client quota and global daily budget status |
| `GET` | `/api/v1/metrics` | 0.00 | Live SRE telemetry JSON powering `/monitor` |
| `GET` | `/metrics` | 0.00 | Prometheus scrape endpoint |

---

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [Retrieval Algorithms & Fusion Math](docs/RETRIEVAL_ALGORITHMS.md)
- [Agentic CRAG & Self-RAG Pipeline](docs/AGENTIC_PIPELINE.md)
- [Security, Guardrails & Public Rate Limiting](docs/SECURITY_AND_RATE_LIMITING.md)
- [Production Deployment Guide](docs/DEPLOYMENT.md)
