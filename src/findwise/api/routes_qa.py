"""QA, Retrieval inspection, Strategy Comparison, and SSE Agent Streaming endpoints."""

from __future__ import annotations

import json
from collections.abc import Generator

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from findwise.core.schemas import AskRequest, CompareRequest, RetrieveRequest
from findwise.security.middleware import resolve_client_ip

router = APIRouter(prefix="/api/v1", tags=["Agentic RAG"])


def _enforce_rate_limit(request: Request, response: Response | None, cost: float, requires_llm: bool = True, acct_cost: float = 1.0) -> tuple[str, bool]:
    svc = request.app.state.service
    client_ip = resolve_client_ip(request, svc.settings.trusted_proxy_list)
    api_key = request.headers.get("x-api-key")
    is_admin = svc.rate_limiter.is_admin(api_key)

    user = None if is_admin else svc.auth.current_user(request)
    if not is_admin and user is None:
        raise HTTPException(status_code=401, detail="Please sign in to run queries.")

    # Per-account sliding hourly (10/hr) & daily (200/day) persisted SQLite quota
    acct_headers: dict[str, str] = {}
    if user is not None:
        ok, snap, reason, reset_s = svc.telemetry.consume_account_quota(
            user.user_id, user.hourly_limit, user.daily_limit, cost=acct_cost, endpoint=request.url.path
        )
        acct_headers = {
            "X-Account-Limit-Hour": str(snap["hourly"]["limit"]),
            "X-Account-Remaining-Hour": str(snap["hourly"]["remaining"]),
            "X-Account-Limit-Day": str(snap["daily"]["limit"]),
            "X-Account-Remaining-Day": str(snap["daily"]["remaining"]),
        }
        if not ok:
            svc.telemetry.record_security_event(rate_limited=1)
            acct_headers["Retry-After"] = str(reset_s)
            raise HTTPException(status_code=429, detail=reason or "Account quota exceeded.", headers=acct_headers)

    decision = svc.rate_limiter.evaluate(client_ip, cost=cost, api_key=api_key, requires_llm=requires_llm)
    headers = {
        **acct_headers,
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
