"""QA, Retrieval inspection, Strategy Comparison, and SSE Agent Streaming endpoints."""

from __future__ import annotations

import json
from collections.abc import Generator

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from findwise.core.schemas import AskRequest, CompareRequest, RetrieveRequest
from findwise.security.middleware import resolve_client_ip

router = APIRouter(prefix="/api/v1", tags=["Agentic RAG"])


def _enforce_rate_limit(request: Request, response: Response | None, cost: float, requires_llm: bool = True) -> tuple[str, bool]:
    svc = request.app.state.service
    client_ip = resolve_client_ip(request, svc.settings.trusted_proxy_list)
    api_key = request.headers.get("x-api-key")
    decision = svc.rate_limiter.evaluate(client_ip, cost=cost, api_key=api_key, requires_llm=requires_llm)

    headers = {
        "X-RateLimit-Limit": str(decision.limit),
        "X-RateLimit-Remaining": str(decision.remaining),
        "X-RateLimit-Reset": str(decision.reset_seconds),
    }
    if not decision.allowed:
        svc.telemetry.record_security_event(rate_limited=1)
        headers["Retry-After"] = str(decision.reset_seconds)
        raise HTTPException(status_code=429, detail=decision.reason or "Rate limit exceeded.", headers=headers)
    if response is not None:
        for k, v in headers.items():
            response.headers[k] = v
    return client_ip, decision.budget_degraded


@router.post("/ask")
def ask_question(req: AskRequest, request: Request, response: Response):
    svc = request.app.state.service
    if not svc.catalog.has_product(req.asin):
        raise HTTPException(status_code=404, detail="Unknown product ASIN.")
    client_ip, budget_degraded = _enforce_rate_limit(request, response, cost=1.0, requires_llm=True)
    return svc.ask(req, client_ip=client_ip, budget_degraded=budget_degraded)


@router.post("/agent/stream")
def stream_agent(req: AskRequest, request: Request):
    """Server-Sent Events stream emitting live agentic node transitions and final grounded answer."""
    svc = request.app.state.service
    if not svc.catalog.has_product(req.asin):
        raise HTTPException(status_code=404, detail="Unknown product ASIN.")
    client_ip, budget_degraded = _enforce_rate_limit(request, None, cost=1.25, requires_llm=True)

    def event_stream() -> Generator[str, None, None]:
        for ev_type, payload in svc.stream_ask(req, client_ip=client_ip, budget_degraded=budget_degraded):
            data = payload.model_dump() if hasattr(payload, "model_dump") else payload
            yield f"event: {ev_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/retrieve")
def retrieve_passages(req: RetrieveRequest, request: Request, response: Response):
    """Zero-LLM-cost multi-algorithm retrieval inspection endpoint."""
    svc = request.app.state.service
    if not svc.catalog.has_product(req.asin):
        raise HTTPException(status_code=404, detail="Unknown product ASIN.")
    _enforce_rate_limit(request, response, cost=0.5, requires_llm=False)
    return svc.retrieve_only(req)


@router.post("/compare")
def compare_strategies(req: CompareRequest, request: Request, response: Response):
    """Compare up to 4 retrieval/agent strategies side-by-side (weighted rate-limit cost)."""
    svc = request.app.state.service
    if not svc.catalog.has_product(req.asin):
        raise HTTPException(status_code=404, detail="Unknown product ASIN.")
    cost = max(2.0, 0.75 * len(req.strategies))
    client_ip, budget_degraded = _enforce_rate_limit(request, response, cost=cost, requires_llm=True)
    return svc.compare(req, client_ip=client_ip, budget_degraded=budget_degraded)
