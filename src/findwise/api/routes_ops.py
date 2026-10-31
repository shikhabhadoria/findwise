"""Health, SRE metrics, Prometheus export, feedback, and client quota endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import PlainTextResponse

from findwise import __version__
from findwise.core.schemas import FeedbackRequest
from findwise.security.middleware import resolve_client_ip

router = APIRouter(tags=["Operations"])


@router.get("/api/v1/health")
@router.get("/api/health")
def health(request: Request):
    svc = request.app.state.service
    cfg = svc.settings
    status = svc.system_status()
    return {
        "status": "ok",
        "version": __version__,
        "models": {
            "generator": cfg.generator_model,
            "hyde": cfg.hyde_model,
            "judge": cfg.judge_model,
            "embeddings": cfg.embedding_model,
        },
        **status,
    }


@router.get("/api/v1/limits")
def quota_limits(request: Request):
    svc = request.app.state.service
    ip = resolve_client_ip(request, svc.settings.trusted_proxy_list)
    snap = svc.rate_limiter.client_quota_snapshot(ip)
    user = svc.auth.current_user(request)
    if user is not None:
        snap["account"] = {
            "user_id": user.user_id,
            "email": user.email,
            "display_name": user.display_name,
            "role": user.role,
            **svc.telemetry.get_account_quota(user.user_id, user.hourly_limit, user.daily_limit),
        }
    return snap


@router.post("/api/v1/feedback")
@router.post("/api/feedback")
def submit_feedback(req: FeedbackRequest, request: Request):
    svc = request.app.state.service
    ip = resolve_client_ip(request, svc.settings.trusted_proxy_list)
    client_hash = svc.rate_limiter.hash_client(ip)
    ok = svc.telemetry.record_feedback(req.request_id, client_hash, req.helpful, req.comment)
    if not ok:
        raise HTTPException(status_code=404, detail="Unknown request_id for feedback.")
    return {"ok": True, "request_id": req.request_id}


@router.get("/api/v1/metrics")
@router.get("/api/metrics")
def metrics_json(request: Request):
    svc = request.app.state.service
    snap = svc.telemetry.snapshot_metrics()
    snap["system"] = svc.system_status()
    snap["budgets"] = {
        "global_daily_calls_limit": svc.settings.global_daily_llm_calls,
        "global_daily_tokens_limit": svc.settings.global_daily_token_budget,
    }
    return snap


@router.get("/metrics", response_class=PlainTextResponse)
def metrics_prometheus(request: Request):
    svc = request.app.state.service
    m = svc.telemetry.snapshot_metrics()
    daily = m["daily_usage"]
    lines = [
        "# HELP findwise_requests_total Recent tracked QA requests",
        "# TYPE findwise_requests_total gauge",
        f"findwise_requests_total {m['requests']}",
        "# HELP findwise_latency_p50_ms Live P50 latency in ms",
        "# TYPE findwise_latency_p50_ms gauge",
        f"findwise_latency_p50_ms {m['latency_p50_ms'] or 0}",
        "# HELP findwise_latency_p95_ms Live P95 latency in ms",
        "# TYPE findwise_latency_p95_ms gauge",
        f"findwise_latency_p95_ms {m['latency_p95_ms'] or 0}",
        "# HELP findwise_daily_llm_calls Daily Gemini LLM calls",
        "# TYPE findwise_daily_llm_calls counter",
        f"findwise_daily_llm_calls {daily['llm_calls']}",
        "# HELP findwise_daily_tokens_used Daily Gemini tokens used",
        "# TYPE findwise_daily_tokens_used counter",
        f"findwise_daily_tokens_used {daily['tokens_used']}",
        "# HELP findwise_daily_rate_limited Daily HTTP 429 count",
        "# TYPE findwise_daily_rate_limited counter",
        f"findwise_daily_rate_limited {daily['rate_limited']}",
        "# HELP findwise_daily_blocked_requests Daily guardrail-blocked requests",
        "# TYPE findwise_daily_blocked_requests counter",
        f"findwise_daily_blocked_requests {daily['blocked_requests']}",
    ]
    return "\n".join(lines) + "\n"
