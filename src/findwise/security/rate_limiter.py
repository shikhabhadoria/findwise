"""Multi-tier rate limiter (burst + minute + hour + day) with endpoint costs & global budget cap."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass

from findwise.storage.sqlite_store import TelemetryStore


@dataclass
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int
    reason: str | None = None
    budget_degraded: bool = False


class _ClientState:
    __slots__ = ("tokens", "last_refill", "minute_hits", "hour_hits", "day_hits")

    def __init__(self, burst: float, now: float) -> None:
        self.tokens = burst
        self.last_refill = now
        self.minute_hits: deque[tuple[float, float]] = deque()
        self.hour_hits: deque[tuple[float, float]] = deque()
        self.day_hits: deque[tuple[float, float]] = deque()


class MultiTierRateLimiter:
    """Bounded-memory per-client limiter + persistent global Gemini budget guard."""

    def __init__(
        self,
        telemetry: TelemetryStore,
        per_minute: int = 12,
        per_hour: int = 60,
        per_day: int = 180,
        burst: int = 6,
        global_daily_calls: int = 2000,
        global_daily_tokens: int = 3_000_000,
        max_tracked_clients: int = 10_000,
        admin_api_key: str = "",
    ) -> None:
        self.telemetry = telemetry
        self.per_minute = float(per_minute)
        self.per_hour = float(per_hour)
        self.per_day = float(per_day)
        self.burst = float(burst)
        self.refill_rate = self.per_minute / 60.0
        self.global_daily_calls = global_daily_calls
        self.global_daily_tokens = global_daily_tokens
        self.max_tracked_clients = max_tracked_clients
        self.admin_api_key = admin_api_key.strip()
        self._lock = threading.Lock()
        self._clients: OrderedDict[str, _ClientState] = OrderedDict()

    @staticmethod
    def hash_client(client_ip: str) -> str:
        return hashlib.sha256(f"findwise-client:{client_ip}".encode()).hexdigest()[:16]

    def is_admin(self, api_key: str | None) -> bool:
        return bool(self.admin_api_key and api_key and api_key.strip() == self.admin_api_key)

    def check_global_budget(self) -> tuple[bool, dict[str, int]]:
        u = self.telemetry.get_daily_usage()
        return (u["llm_calls"] < self.global_daily_calls and u["tokens_used"] < self.global_daily_tokens), u

    @staticmethod
    def _prune_all(st: _ClientState, now: float) -> tuple[float, float, float]:
        for win, span in ((st.minute_hits, 60.0), (st.hour_hits, 3600.0), (st.day_hits, 86400.0)):
            cutoff = now - span
            while win and win[0][0] < cutoff:
                win.popleft()
        return (
            sum(c for _, c in st.minute_hits),
            sum(c for _, c in st.hour_hits),
            sum(c for _, c in st.day_hits),
        )

    def evaluate(
        self, client_ip: str, cost: float = 1.0, api_key: str | None = None, requires_llm: bool = True
    ) -> RateLimitDecision:
        if self.is_admin(api_key):
            return RateLimitDecision(True, int(self.per_minute), int(self.per_minute), 60)

        now = time.monotonic()
        budget_degraded = not self.check_global_budget()[0] if requires_llm else False

        with self._lock:
            st = self._clients.get(client_ip)
            if st is None:
                st = _ClientState(self.burst, now)
                self._clients[client_ip] = st
            else:
                self._clients.move_to_end(client_ip)
            while len(self._clients) > self.max_tracked_clients:
                self._clients.popitem(last=False)

            st.tokens = min(self.burst, st.tokens + max(0.0, now - st.last_refill) * self.refill_rate)
            st.last_refill = now
            m_u, h_u, d_u = self._prune_all(st, now)

            if d_u + cost > self.per_day:
                return RateLimitDecision(False, int(self.per_day), 0, 3600, "Daily per-IP quota exceeded.")
            if h_u + cost > self.per_hour:
                return RateLimitDecision(False, int(self.per_hour), 0, 600, "Hourly per-IP quota exceeded.")
            if m_u + cost > self.per_minute:
                rst = int(max(1, 60 - (now - st.minute_hits[0][0]))) if st.minute_hits else 15
                return RateLimitDecision(False, int(self.per_minute), 0, rst, "Per-minute rate limit exceeded.")
            if st.tokens < cost:
                rst = int(max(1, (cost - st.tokens) / max(self.refill_rate, 1e-6)))
                return RateLimitDecision(False, int(self.per_minute), 0, rst, "Burst limit exceeded. Please pause briefly.")

            st.tokens -= cost
            st.minute_hits.append((now, cost))
            st.hour_hits.append((now, cost))
            st.day_hits.append((now, cost))
            rem = max(0, int(self.per_minute - (m_u + cost)))
            return RateLimitDecision(True, int(self.per_minute), rem, 60, budget_degraded=budget_degraded)

    def client_quota_snapshot(self, client_ip: str) -> dict[str, object]:
        now = time.monotonic()
        with self._lock:
            st = self._clients.get(client_ip)
            m_u, h_u, d_u = self._prune_all(st, now) if st is not None else (0.0, 0.0, 0.0)
        within, u = self.check_global_budget()
        return {
            "per_minute": {"used": round(m_u, 1), "limit": int(self.per_minute)},
            "per_hour": {"used": round(h_u, 1), "limit": int(self.per_hour)},
            "per_day": {"used": round(d_u, 1), "limit": int(self.per_day)},
            "global_daily_calls": {"used": u["llm_calls"], "limit": self.global_daily_calls},
            "global_daily_tokens": {"used": u["tokens_used"], "limit": self.global_daily_tokens},
            "global_budget_healthy": within,
        }
