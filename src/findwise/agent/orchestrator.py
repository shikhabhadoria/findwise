"""Agentic RAG state-machine orchestrator supporting sync execution and live SSE event streaming."""

from __future__ import annotations

import time
import uuid
from collections.abc import Generator
from typing import Any

from findwise.agent.grader import grade_evidence
from findwise.agent.prompts import GENERAL_PREFIX, SYNTHESIS_SCHEMA, SYSTEM_GUARD, build_synthesis_prompt
from findwise.agent.query_transform import expand_query_lexically, generate_hyde_passage, prepare_queries
from findwise.agent.router import route_query
from findwise.agent.verifier import verify_grounding
from findwise.core.schemas import (
    AgentStep,
    AlgorithmScores,
    AnswerKind,
    AskRequest,
    AskResponse,
    PassageHit,
)
from findwise.llm.circuit_breaker import CircuitBreakerOpenError
from findwise.llm.client import GeminiClient, LLMError
from findwise.retrieval.engine import HybridRetrievalEngine
from findwise.security.guardrails import inspect_question
from findwise.storage.semantic_cache import SemanticResponseCache

FALLBACK_MSG = (
    "Live LLM synthesis is temporarily degraded or at daily budget capacity. "
    "Showing the highest-ranked product specs and customer reviews directly."
)


def _classify_kind(degraded: bool, passages: list[dict[str, Any]], not_sure: bool, answer: str) -> AnswerKind:
    if degraded:
        return "fallback"
    if not passages:
        return "no_evidence"
    if not not_sure:
        return "grounded"
    if answer.startswith(GENERAL_PREFIX):
        return "general"
    return "not_sure"


class AgenticRAGOrchestrator:
    """Executes the full 8-stage Findwise agentic graph with live telemetry traces."""

    def __init__(
        self,
        retrieval_engine: HybridRetrievalEngine,
        llm_client: GeminiClient,
        semantic_cache: SemanticResponseCache | None = None,
        generator_model: str = "gemini-3.8-flash",
        hyde_model: str = "gemini-2.5-flash",
        thinking_level: str = "low",
        max_question_chars: int = 500,
    ) -> None:
        self.engine = retrieval_engine
        self.llm = llm_client
        self.semantic_cache = semantic_cache
        self.generator_model = generator_model
        self.hyde_model = hyde_model
        self.thinking_level = thinking_level
        self.max_question_chars = max_question_chars

    @staticmethod
    def _config_sig(req: AskRequest) -> str:
        return f"{req.strategy}|k={req.top_k}|f={req.fusion}|mmr={int(req.use_mmr)}:{req.mmr_lambda:.2f}|rr={int(req.use_reranker)}"

    @staticmethod
    def _to_passage_hits(passages: list[dict[str, Any]], cited: set[int]) -> list[PassageHit]:
        return [
            PassageHit(
                n=p["n"],
                chunk_id=p["chunk_id"],
                doc_id=p["doc_id"],
                asin=p["asin"],
                source=p["source"],
                rating=p.get("rating"),
                text=p["text"],
                highlight=p.get("highlight", ""),
                score=p.get("score", 0.0),
                cited=(p["n"] in cited),
                scores=AlgorithmScores(**p.get("scores", {})),
            )
            for p in passages
        ]

    def run(self, req: AskRequest, budget_degraded: bool = False) -> AskResponse:
        final: AskResponse | None = None
        for event_type, payload in self.stream(req, budget_degraded=budget_degraded):
            if event_type == "final":
                final = payload
        assert final is not None
        return final

    def _synthesize(
        self,
        norm_q: str,
        title: str,
        passages: list[dict[str, Any]],
        intent: str,
        sufficiency: str,
        budget_degraded: bool,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if budget_degraded:
            return {
                "degraded": True,
                "answer": FALLBACK_MSG,
                "yes_no": "none",
                "not_sure": True,
                "confidence": 0.0,
                "consensus": "",
                "raw_sources": [p["n"] for p in passages[:3]],
                "llm_ms": None,
                "tokens": 0,
                "fallback_note": "Daily global Gemini budget reached; serving retrieval-only fallback.",
                "step": AgentStep(
                    step="grounded_synthesis",
                    status="degraded",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                    detail="Global daily LLM budget cap reached; returning ranked evidence excerpts.",
                ),
            }

        prompt = build_synthesis_prompt(norm_q, title, passages, intent, sufficiency)
        try:
            out = self.llm.generate(
                model=self.generator_model,
                prompt=prompt,
                schema=SYNTHESIS_SCHEMA,
                thinking_level=self.thinking_level,
                system=SYSTEM_GUARD,
            )
            reply = out["json"]
            u = out.get("usage", {})
            tokens = int(u.get("promptTokenCount", 0) + u.get("candidatesTokenCount", 0))
            conf = round(min(max(float(reply.get("confidence", 0.7)), 0.0), 1.0), 3)
            llm_ms = out.get("latency_ms") or round((time.perf_counter() - t0) * 1000, 2)
            return {
                "degraded": False,
                "answer": str(reply["answer"]).strip(),
                "yes_no": reply["yes_no"],
                "not_sure": bool(reply["not_sure"]),
                "confidence": conf,
                "consensus": str(reply.get("consensus", "")).strip(),
                "raw_sources": [int(s) for s in reply.get("sources", []) if isinstance(s, int)],
                "llm_ms": llm_ms,
                "tokens": tokens,
                "fallback_note": None,
                "step": AgentStep(
                    step="grounded_synthesis",
                    status="completed",
                    latency_ms=llm_ms,
                    detail=f"Synthesized structured answer via {self.generator_model} ({tokens} tokens, conf={conf}).",
                    metadata={"model": self.generator_model, "tokens": tokens, "confidence": conf},
                ),
            }
        except (LLMError, CircuitBreakerOpenError, ValueError, KeyError) as exc:
            return {
                "degraded": True,
                "answer": FALLBACK_MSG if passages else "Service temporarily unavailable. Please retry shortly.",
                "yes_no": "none",
                "not_sure": True,
                "confidence": 0.0,
                "consensus": "",
                "raw_sources": [p["n"] for p in passages[:3]],
                "llm_ms": None,
                "tokens": 0,
                "fallback_note": f"Synthesis fallback: {str(exc)[:140]}",
                "step": AgentStep(
                    step="grounded_synthesis",
                    status="degraded",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                    detail=f"LLM unavailable ({type(exc).__name__}); falling back to ranked evidence passages.",
                ),
            }

    def _run_crag_hop2(
        self,
        req: AskRequest,
        norm_q: str,
        sub_queries: list[str],
        title: str,
        intent: str,
        eff_lambda: float,
        q_vec: Any,
        prev_score: float,
        budget_degraded: bool,
    ) -> tuple[list[dict[str, Any]] | None, str | None, float, int, AgentStep]:
        t_hop = time.perf_counter()
        hyde_doc, extra_tokens = (None, 0)
        if req.enable_hyde and not budget_degraded:
            hyde_doc, extra_tokens = generate_hyde_passage(self.llm, self.hyde_model, title, norm_q)
        hop2_q = list(dict.fromkeys([norm_q, expand_query_lexically(norm_q), *sub_queries[1:]]))
        ret2 = self.engine.retrieve(
            asin=req.asin, queries=hop2_q, strategy=req.strategy, top_k=req.top_k,
            fusion=req.fusion, use_mmr=req.use_mmr, mmr_lambda=eff_lambda,
            use_reranker=req.use_reranker, intent=intent, hyde_doc=hyde_doc, query_vector=q_vec,
        )
        assess2 = grade_evidence(norm_q, ret2.passages)
        improved = assess2.score >= prev_score
        step = AgentStep(
            step="crag_corrective_hop",
            status="triggered",
            latency_ms=round((time.perf_counter() - t_hop) * 1000, 2),
            detail=f"Hop-2 finished (HyDE={'on' if hyde_doc else 'off'}, expanded query) -> Grade={assess2.grade} (score={assess2.score}).",
            metadata={"hyde_used": bool(hyde_doc), "new_grade": assess2.grade, "new_score": assess2.score},
        )
        return (ret2.passages if improved else None), (assess2.grade if improved else None), ret2.retrieval_ms, extra_tokens, step

    def _lookup_cache(
        self, req: AskRequest, cfg_sig: str, norm_q: str
    ) -> tuple[dict[str, Any] | None, str, float | None, Any, AgentStep]:
        t0 = time.perf_counter()
        q_vec = None
        if self.engine.dense is not None and req.strategy != "S0_none":
            try:
                q_vec = self.engine.dense.embed_query(norm_q)
            except Exception:
                q_vec = None
        assert self.semantic_cache is not None
        hit, status, sim = self.semantic_cache.lookup(req.asin, cfg_sig, norm_q, query_vec=q_vec)
        ms = round((time.perf_counter() - t0) * 1000, 2)
        if hit is not None:
            step = AgentStep(
                step="semantic_cache", status="triggered", latency_ms=ms,
                detail=f"Cache hit ({status}, sim={sim:.3f}); bypassing LLM synthesis.",
                metadata={"cache_status": status, "similarity": sim},
            )
            return hit, status, sim, q_vec, step
        return None, "miss", None, q_vec, AgentStep(
            step="semantic_cache", status="completed", latency_ms=ms,
            detail="Cache miss; executing live retrieval and synthesis pipeline.",
        )

    def _finalize(
        self, req: AskRequest, request_id: str, title: str, guard_q: str, norm_q: str,
        sub_queries: list[str], intent: str, sufficiency: str, crag_hops: int,
        passages: list[dict[str, Any]], syn: dict[str, Any], extra_tokens: int,
        total_ret_ms: float, total_start: float, fallback_note: str | None,
        trace: list[AgentStep], cfg_sig: str, q_vec: Any,
    ) -> tuple[AskResponse, AgentStep | None]:
        t0 = time.perf_counter()
        verification = None
        verify_step: AgentStep | None = None
        valid_sources = [s for s in syn["raw_sources"] if 1 <= s <= len(passages)]
        if req.enable_verification and not syn["degraded"]:
            valid_sources, verification = verify_grounding(
                syn["answer"], syn["raw_sources"], passages, syn["not_sure"], norm_q
            )
            verify_step = AgentStep(
                step="self_rag_verifier", status="completed",
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=f"Verdict={verification.verdict} (grounding={verification.grounding_score:.0%}). {verification.notes}",
            )
            trace.append(verify_step)

        kind = _classify_kind(syn["degraded"], passages, syn["not_sure"], syn["answer"])
        resp = AskResponse(
            request_id=request_id, asin=req.asin, product_title=title,
            question=guard_q, normalized_question=norm_q, strategy=req.strategy,
            intent=intent, sufficiency=sufficiency, crag_hops=crag_hops, kind=kind,  # type: ignore[arg-type]
            answer=syn["answer"], yes_no=syn["yes_no"], confidence=syn["confidence"],  # type: ignore[arg-type]
            consensus=syn["consensus"], sources=valid_sources,
            passages=self._to_passage_hits(passages, set(valid_sources)),
            verification=verification, trace=trace, sub_queries=sub_queries,
            latency_ms=round((time.perf_counter() - total_start) * 1000, 2),
            retrieval_ms=total_ret_ms, llm_ms=syn["llm_ms"], cache_status="miss",
            tokens=syn["tokens"] + extra_tokens, degraded=syn["degraded"],
            fallback_note=syn["fallback_note"] or fallback_note,
        )
        if self.semantic_cache is not None and not syn["degraded"] and kind != "blocked":
            self.semantic_cache.store(req.asin, cfg_sig, norm_q, resp.model_dump(), query_vec=q_vec)
        return resp, verify_step

    def stream(
        self, req: AskRequest, budget_degraded: bool = False
    ) -> Generator[tuple[str, Any], None, None]:
        """Yield ('step', AgentStep) events in real time, ending with ('final', AskResponse)."""
        total_start = time.perf_counter()
        request_id = uuid.uuid4().hex[:14]
        title = self.engine.catalog.get_title(req.asin)
        trace: list[AgentStep] = []

        def emit(step: AgentStep) -> tuple[str, AgentStep]:
            trace.append(step)
            return ("step", step)

        t0 = time.perf_counter()
        guard = inspect_question(req.question, max_chars=self.max_question_chars)
        if not guard.allowed:
            yield emit(AgentStep(
                step="guardrail_check", status="blocked",
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=guard.reason or "Blocked by input guardrails", metadata={"rule": guard.rule},
            ))
            yield ("final", AskResponse(
                request_id=request_id, asin=req.asin, product_title=title,
                question=guard.pii_masked_question or req.question[:120],
                normalized_question="", strategy=req.strategy, intent="blocked_injection",
                sufficiency="SKIPPED", crag_hops=0, kind="blocked",
                answer=guard.reason or "Request blocked by security guardrails.",
                latency_ms=round((time.perf_counter() - total_start) * 1000, 2),
                retrieval_ms=0.0, trace=trace,
            ))
            return
        yield emit(AgentStep(
            step="guardrail_check", status="completed",
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            detail="Input sanitized; zero prompt-injection signatures detected.",
        ))

        t0 = time.perf_counter()
        plan = route_query(guard.sanitized_question)
        norm_q, sub_queries = prepare_queries(
            guard.sanitized_question, prefer_decomposition=(plan.prefer_decomposition and req.strategy == "S5_agentic_crag")
        )
        eff_lambda = plan.recommended_mmr_lambda if req.strategy == "S5_agentic_crag" else req.mmr_lambda
        yield emit(AgentStep(
            step="intent_routing", status="completed",
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            detail=f"Intent='{plan.intent}' | {plan.rationale}",
            metadata={"intent": plan.intent, "sub_queries": sub_queries, "mmr_lambda": eff_lambda},
        ))

        cfg_sig, q_vec = self._config_sig(req), None
        if self.semantic_cache is not None:
            hit, c_status, c_sim, q_vec, c_step = self._lookup_cache(req, cfg_sig, norm_q)
            yield emit(c_step)
            if hit is not None:
                yield ("final", AskResponse(**{
                    **hit, "request_id": request_id, "question": guard.sanitized_question,
                    "cache_status": c_status, "cache_similarity": c_sim,
                    "latency_ms": round((time.perf_counter() - total_start) * 1000, 2),
                    "trace": [s.model_dump() for s in trace],
                }))
                return

        ret = self.engine.retrieve(
            asin=req.asin, queries=sub_queries, strategy=req.strategy, top_k=req.top_k,
            fusion=req.fusion, use_mmr=req.use_mmr, mmr_lambda=eff_lambda,
            use_reranker=req.use_reranker, intent=plan.intent, query_vector=q_vec,
        )
        total_ret_ms = ret.retrieval_ms
        q_vec = ret.query_vector if ret.query_vector is not None else q_vec
        yield emit(AgentStep(
            step="multi_algo_retrieval", status="completed" if not ret.fallback_note else "degraded",
            latency_ms=ret.retrieval_ms,
            detail=f"Retrieved {len(ret.passages)} passages via {', '.join(ret.algorithms_used) or 'none'} (fusion={req.fusion}, mmr={ret.mmr_enabled}, rerank={ret.reranker_enabled}).",
        ))

        crag_hops, extra_tokens, sufficiency = 1, 0, "SKIPPED"
        passages, fallback_note = ret.passages, ret.fallback_note
        if req.strategy == "S5_agentic_crag" and passages:
            t0 = time.perf_counter()
            assess = grade_evidence(norm_q, passages)
            sufficiency = assess.grade
            yield emit(AgentStep(
                step="crag_grader", status="triggered" if assess.should_retry else "completed",
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=f"Grade={assess.grade} (score={assess.score}, ent_cov={assess.entity_coverage}). {assess.reason}",
            ))
            if assess.should_retry:
                crag_hops = 2
                p2, g2, ms2, extra_tokens, hop_step = self._run_crag_hop2(
                    req, norm_q, sub_queries, title, plan.intent, eff_lambda, q_vec, assess.score, budget_degraded
                )
                total_ret_ms = round(total_ret_ms + ms2, 2)
                if p2 is not None and g2 is not None:
                    passages, sufficiency = p2, g2
                yield emit(hop_step)

        syn = self._synthesize(norm_q, title, passages, plan.intent, sufficiency, budget_degraded)
        yield emit(syn["step"])
        final_resp, verify_step = self._finalize(
            req, request_id, title, guard.sanitized_question, norm_q, sub_queries, plan.intent,
            sufficiency, crag_hops, passages, syn, extra_tokens, total_ret_ms, total_start,
            fallback_note, trace, cfg_sig, q_vec,
        )
        if verify_step is not None:
            yield ("step", verify_step)
        yield ("final", final_resp)
