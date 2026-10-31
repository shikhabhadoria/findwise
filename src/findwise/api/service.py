"""Application service wiring catalog, retrieval, agent orchestrator, rate limiting, and single-flight coalescing."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from findwise.agent.orchestrator import AgenticRAGOrchestrator
from findwise.agent.query_transform import prepare_queries
from findwise.agent.router import route_query
from findwise.config import Settings
from findwise.core.schemas import (
    AlgorithmScores,
    AskRequest,
    AskResponse,
    CompareRequest,
    PassageHit,
    RetrieveRequest,
    RetrieveResponse,
)
from findwise.core.text import mask_pii
from findwise.llm.client import GeminiClient
from findwise.llm.embeddings import GeminiEmbedder
from findwise.retrieval.dense import DenseSemanticRetriever
from findwise.retrieval.engine import HybridRetrievalEngine
from findwise.security.auth import AuthManager
from findwise.security.guardrails import inspect_question
from findwise.security.rate_limiter import MultiTierRateLimiter
from findwise.storage.catalog import ProductCatalog
from findwise.storage.semantic_cache import SemanticResponseCache
from findwise.storage.sqlite_store import TelemetryStore
from findwise.storage.vector_cache import VectorCache

logger = logging.getLogger(__name__)


class RAGApplicationService:
    """Thread-safe production service layer with bounded concurrency & single-flight deduplication."""

    def __init__(
        self,
        settings: Settings,
        catalog: ProductCatalog | None = None,
        llm_client: GeminiClient | None = None,
        dense_retriever: DenseSemanticRetriever | None = None,
    ) -> None:
        self.settings = settings
        self.catalog = catalog or ProductCatalog(
            processed_dir=settings.processed_data_dir,
            chunk_words=settings.default_chunk_words,
            chunk_overlap=settings.default_chunk_overlap,
            max_cached_products=settings.max_cached_products,
        )
        self.telemetry = TelemetryStore(settings.telemetry_db_path)
        self.vector_cache = VectorCache(settings.embedding_cache_path, max_ram_products=settings.max_cached_products)
        self.semantic_cache = SemanticResponseCache(
            settings.semantic_cache_path,
            similarity_threshold=settings.semantic_cache_threshold,
            ttl_seconds=settings.semantic_cache_ttl_seconds,
        )
        self.llm = llm_client or GeminiClient(
            api_key=settings.gemini_api_key,
            cache_path=settings.llm_cache_path,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
        if dense_retriever is not None:
            self.dense = dense_retriever
            self.embedder = dense_retriever.embedder
        else:
            self.embedder = GeminiEmbedder(
                api_key=settings.gemini_api_key,
                vector_cache=self.vector_cache,
                model=settings.embedding_model,
                dimensions=settings.embedding_dim,
            )
            self.dense = DenseSemanticRetriever(self.embedder)

        self.engine = HybridRetrievalEngine(
            catalog=self.catalog,
            dense_retriever=self.dense,
            max_cached_products=settings.max_cached_products,
        )
        self.orchestrator = AgenticRAGOrchestrator(
            retrieval_engine=self.engine,
            llm_client=self.llm,
            semantic_cache=self.semantic_cache,
            generator_model=settings.generator_model,
            hyde_model=settings.hyde_model,
            thinking_level=settings.thinking_level,
            max_question_chars=settings.max_question_chars,
        )
        self.rate_limiter = MultiTierRateLimiter(
            telemetry=self.telemetry,
            per_minute=settings.rate_limit_per_minute,
            per_hour=settings.rate_limit_per_hour,
            per_day=settings.rate_limit_per_day,
            burst=settings.rate_limit_burst,
            global_daily_calls=settings.global_daily_llm_calls,
            global_daily_tokens=settings.global_daily_token_budget,
            admin_api_key=settings.admin_api_key,
        )
        self.auth = AuthManager(
            store=self.telemetry,
            secret=settings.auth_secret,
            default_hourly_limit=settings.account_hourly_limit,
            default_daily_limit=settings.account_daily_limit,
        )
        self._pool = ThreadPoolExecutor(max_workers=settings.max_concurrent_llm_calls)
        self._llm_semaphore = threading.BoundedSemaphore(settings.max_concurrent_llm_calls)
        self._inflight_lock = threading.Lock()
        self._inflight: dict[str, Future[AskResponse]] = {}

    def warm_up(self) -> None:
        """Warm featured product chunk indexes without crashing if Gemini API is unreachable."""
        for asin in self.catalog.featured[:10]:
            self.catalog.get_passages(asin)
        try:
            self.embedder.embed(["warm up"], task="RETRIEVAL_QUERY")
            logger.info("Embedding API warm-up succeeded.")
        except Exception as exc:
            logger.warning("Embedding API warm-up failed (%s); lexical fallback active.", exc)

    def _log_response(self, resp: AskResponse, client_ip: str) -> None:
        if resp.kind == "blocked":
            self.telemetry.record_security_event(blocked=1)
        if resp.cache_status == "miss" and not resp.degraded and resp.kind != "blocked":
            self.telemetry.record_llm_usage(calls=resp.crag_hops, tokens=resp.tokens)
        self.telemetry.record_request(
            {
                "request_id": resp.request_id,
                "asin": resp.asin,
                "strategy": resp.strategy,
                "intent": resp.intent,
                "sufficiency": resp.sufficiency,
                "crag_hops": resp.crag_hops,
                "question_masked": mask_pii(resp.question),
                "kind": resp.kind,
                "grounding_score": resp.verification.grounding_score if resp.verification else None,
                "latency_ms": resp.latency_ms,
                "retrieval_ms": resp.retrieval_ms,
                "llm_ms": resp.llm_ms,
                "cache_status": resp.cache_status,
                "tokens": resp.tokens,
                "degraded": resp.degraded,
                "client_hash": self.rate_limiter.hash_client(client_ip),
            }
        )

    def ask(self, req: AskRequest, client_ip: str, budget_degraded: bool = False) -> AskResponse:
        """Execute ask with single-flight coalescing so identical concurrent queries share 1 LLM call."""
        flight_key = f"{req.asin}|{req.strategy}|{req.fusion}|{req.top_k}|{req.question.strip().lower()}"
        owner = False
        with self._inflight_lock:
            fut = self._inflight.get(flight_key)
            if fut is None:
                fut = Future()
                self._inflight[flight_key] = fut
                owner = True

        if not owner:
            return fut.result(timeout=45.0)

        try:
            with self._llm_semaphore:
                resp = self.orchestrator.run(req, budget_degraded=budget_degraded)
            self._log_response(resp, client_ip)
            fut.set_result(resp)
            return resp
        except Exception as exc:
            fut.set_exception(exc)
            raise
        finally:
            with self._inflight_lock:
                self._inflight.pop(flight_key, None)

    def stream_ask(self, req: AskRequest, client_ip: str, budget_degraded: bool = False):
        """Stream agentic steps as (event_type, payload) tuples for SSE."""
        with self._llm_semaphore:
            for ev_type, payload in self.orchestrator.stream(req, budget_degraded=budget_degraded):
                if ev_type == "final":
                    self._log_response(payload, client_ip)
                yield ev_type, payload

    def retrieve_only(self, req: RetrieveRequest) -> RetrieveResponse:
        guard = inspect_question(req.question, max_chars=self.settings.max_question_chars)
        q_clean = guard.sanitized_question or req.question.strip()
        plan = route_query(q_clean)
        norm_q, sub_qs = prepare_queries(q_clean, prefer_decomposition=plan.prefer_decomposition)
        ret = self.engine.retrieve(
            asin=req.asin, queries=sub_qs, strategy=req.strategy, top_k=req.top_k,
            fusion=req.fusion, use_mmr=req.use_mmr, mmr_lambda=req.mmr_lambda,
            use_reranker=req.use_reranker, intent=plan.intent,
        )
        hits = [
            PassageHit(
                n=p["n"], chunk_id=p["chunk_id"], doc_id=p["doc_id"], asin=p["asin"],
                source=p["source"], rating=p.get("rating"), text=p["text"],
                highlight=p.get("highlight", ""), score=p["score"],
                scores=AlgorithmScores(**p.get("scores", {})),
            )
            for p in ret.passages
        ]
        return RetrieveResponse(
            asin=req.asin, product_title=self.catalog.get_title(req.asin), question=q_clean,
            normalized_question=norm_q, strategy=req.strategy, intent=plan.intent, fusion=req.fusion,
            mmr_enabled=ret.mmr_enabled, reranker_enabled=ret.reranker_enabled,
            algorithms_used=ret.algorithms_used, retrieval_ms=ret.retrieval_ms,
            passages=hits, fallback_note=ret.fallback_note,
        )

    def compare(self, req: CompareRequest, client_ip: str, budget_degraded: bool = False) -> dict[str, AskResponse]:
        def _run_one(strat: Any) -> tuple[str, AskResponse]:
            sub = AskRequest(asin=req.asin, question=req.question, strategy=strat, top_k=req.top_k, fusion=req.fusion)
            return strat, self.ask(sub, client_ip=client_ip, budget_degraded=budget_degraded)

        futs = [self._pool.submit(_run_one, s) for s in req.strategies]
        return dict(f.result(timeout=60.0) for f in futs)

    def system_status(self) -> dict[str, Any]:
        return {
            "catalog": self.catalog.stats(),
            "cached_embeddings": self.vector_cache.count(),
            "circuit_breakers": {
                "llm": self.llm.breaker.status(),
                "embeddings": self.embedder.breaker.status(),
            },
        }
