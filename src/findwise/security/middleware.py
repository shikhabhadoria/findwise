"""Trusted-proxy client IP extraction, payload size caps, request IDs, and security headers."""

from __future__ import annotations

import ipaddress
import time
import uuid
from typing import Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware


def _parse_networks(entries: list[str]) -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for raw in entries:
        try:
            nets.append(ipaddress.ip_network(raw, strict=False))
        except ValueError:
            continue
    return nets


def resolve_client_ip(request: Request, trusted_proxies: list[str]) -> str:
    """Extract real client IP only when direct peer is a trusted reverse proxy (e.g., Caddy)."""
    peer = request.client.host if request.client else "127.0.0.1"
    try:
        peer_ip = ipaddress.ip_address(peer)
    except ValueError:
        return peer

    nets = _parse_networks(trusted_proxies)
    is_trusted = any(peer_ip in net for net in nets)
    if not is_trusted:
        return peer

    for header in ("cf-connecting-ip", "x-real-ip", "x-forwarded-for"):
        val = request.headers.get(header)
        if not val:
            continue
        # Rightmost non-trusted IP in X-Forwarded-For prevents client-side spoofing
        parts = [p.strip() for p in val.split(",") if p.strip()]
        for candidate in reversed(parts):
            try:
                cand_ip = ipaddress.ip_address(candidate)
            except ValueError:
                continue
            if not any(cand_ip in net for net in nets):
                return candidate
        if parts:
            return parts[0]
    return peer


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach hardened security headers, request IDs, and body size enforcement."""

    def __init__(self, app: Callable, max_body_bytes: int = 32768) -> None:
        super().__init__(app)
        self.max_body_bytes = max_body_bytes

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = req_id

        content_len = request.headers.get("content-length")
        if content_len:
            try:
                if int(content_len) > self.max_body_bytes:
                    return JSONResponse(
                        {"error": f"Request body exceeds {self.max_body_bytes} byte limit."},
                        status_code=413,
                        headers={"X-Request-ID": req_id},
                    )
            except ValueError:
                pass

        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        return response
