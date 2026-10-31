"""WAL-mode SQLite telemetry, feedback deduplication, and persistent daily quota store."""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class TelemetryStore:
    """Indexed WAL SQLite store for observability metrics, feedback, and daily budgets."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self.started_at = time.time()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS requests (
                    request_id TEXT PRIMARY KEY, ts TEXT NOT NULL, epoch REAL NOT NULL,
                    asin TEXT NOT NULL, strategy TEXT NOT NULL, intent TEXT NOT NULL,
                    sufficiency TEXT NOT NULL, crag_hops INTEGER NOT NULL,
                    question_masked TEXT NOT NULL, kind TEXT NOT NULL, grounding_score REAL,
                    latency_ms REAL NOT NULL, retrieval_ms REAL NOT NULL, llm_ms REAL,
                    cache_status TEXT NOT NULL, tokens INTEGER NOT NULL,
                    degraded INTEGER NOT NULL, client_hash TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_req_epoch ON requests(epoch DESC);
                CREATE TABLE IF NOT EXISTS feedback (
                    request_id TEXT NOT NULL, client_hash TEXT NOT NULL, helpful INTEGER NOT NULL,
                    comment TEXT NOT NULL DEFAULT '', ts TEXT NOT NULL,
                    PRIMARY KEY (request_id, client_hash)
                );
                CREATE TABLE IF NOT EXISTS errors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, epoch REAL NOT NULL,
                    path TEXT NOT NULL, status INTEGER NOT NULL, detail TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS daily_budget (
                    day TEXT PRIMARY KEY, llm_calls INTEGER NOT NULL DEFAULT 0,
                    tokens_used INTEGER NOT NULL DEFAULT 0,
                    blocked_requests INTEGER NOT NULL DEFAULT 0,
                    rate_limited INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'member',
                    hourly_limit INTEGER NOT NULL DEFAULT 10,
                    daily_limit INTEGER NOT NULL DEFAULT 200,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS account_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    epoch REAL NOT NULL,
                    cost REAL NOT NULL DEFAULT 1.0,
                    endpoint TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_acct_usage_user_epoch ON account_usage(user_id, epoch DESC);
                """
            )
            self._conn.commit()

    def record_request(self, rec: dict[str, Any]) -> None:
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO requests VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    rec["request_id"], now_iso, time.time(), rec["asin"], rec["strategy"],
                    rec.get("intent", "general_product"), rec.get("sufficiency", "SKIPPED"),
                    int(rec.get("crag_hops", 1)), rec["question_masked"], rec["kind"],
                    rec.get("grounding_score"), float(rec["latency_ms"]), float(rec["retrieval_ms"]),
                    rec.get("llm_ms"), rec.get("cache_status", "miss"), int(rec.get("tokens", 0)),
                    1 if rec.get("degraded") else 0, rec.get("client_hash", "anon"),
                ),
            )
            self._conn.commit()

    def record_llm_usage(self, calls: int = 1, tokens: int = 0) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO daily_budget (day, llm_calls, tokens_used) VALUES (?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    llm_calls = llm_calls + excluded.llm_calls,
                    tokens_used = tokens_used + excluded.tokens_used""",
                (_utc_day(), int(calls), int(tokens)),
            )
            self._conn.commit()

    def record_security_event(self, blocked: int = 0, rate_limited: int = 0) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO daily_budget (day, blocked_requests, rate_limited) VALUES (?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    blocked_requests = blocked_requests + excluded.blocked_requests,
                    rate_limited = rate_limited + excluded.rate_limited""",
                (_utc_day(), int(blocked), int(rate_limited)),
            )
            self._conn.commit()

    def get_daily_usage(self) -> dict[str, int]:
        with self._lock:
            row = self._conn.execute(
                "SELECT llm_calls, tokens_used, blocked_requests, rate_limited FROM daily_budget WHERE day = ?",
                (_utc_day(),),
            ).fetchone()
        return dict(row) if row else {"llm_calls": 0, "tokens_used": 0, "blocked_requests": 0, "rate_limited": 0}

    def request_exists(self, request_id: str) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM requests WHERE request_id = ?", (request_id,)).fetchone() is not None

    def record_feedback(self, request_id: str, client_hash: str, helpful: bool, comment: str = "") -> bool:
        if not self.request_exists(request_id):
            return False
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO feedback VALUES (?, ?, ?, ?, ?)",
                (request_id, client_hash, 1 if helpful else 0, comment[:300], now_iso),
            )
            self._conn.commit()
        return True

    def record_error(self, path: str, status: int, detail: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            self._conn.execute(
                "INSERT INTO errors (ts, epoch, path, status, detail) VALUES (?, ?, ?, ?, ?)",
                (now_iso, time.time(), path[:200], int(status), str(detail)[:240]),
            )
            self._conn.commit()

    def create_user(
        self, user_id: str, email: str, display_name: str, password_hash: str,
        role: str, hourly_limit: int, daily_limit: int, created_at: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO users VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (user_id, email, display_name, password_hash, role, int(hourly_limit), int(daily_limit), created_at),
            )
            self._conn.commit()

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        return dict(row) if row else None

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return dict(row) if row else None

    def get_account_quota(self, user_id: str, hourly_limit: int, daily_limit: int) -> dict[str, Any]:
        now = time.time()
        hr_cut = now - 3600.0
        day_cut = now - 86400.0
        with self._lock:
            hr_row = self._conn.execute(
                "SELECT COALESCE(SUM(cost), 0) AS used, MIN(epoch) AS oldest FROM account_usage WHERE user_id = ? AND epoch >= ?",
                (user_id, hr_cut),
            ).fetchone()
            day_row = self._conn.execute(
                "SELECT COALESCE(SUM(cost), 0) AS used, MIN(epoch) AS oldest FROM account_usage WHERE user_id = ? AND epoch >= ?",
                (user_id, day_cut),
            ).fetchone()
        hr_used = float(hr_row["used"] or 0.0)
        day_used = float(day_row["used"] or 0.0)
        hr_reset = int(max(1, 3600 - (now - float(hr_row["oldest"])))) if hr_row["oldest"] else 3600
        day_reset = int(max(1, 86400 - (now - float(day_row["oldest"])))) if day_row["oldest"] else 86400
        return {
            "hourly": {"used": round(hr_used, 2), "remaining": max(0, int(hourly_limit - hr_used)), "limit": int(hourly_limit), "reset_seconds": hr_reset},
            "daily": {"used": round(day_used, 2), "remaining": max(0, int(daily_limit - day_used)), "limit": int(daily_limit), "reset_seconds": day_reset},
        }

    def consume_account_quota(
        self, user_id: str, hourly_limit: int, daily_limit: int, cost: float, endpoint: str
    ) -> tuple[bool, dict[str, Any], str | None, int]:
        now = time.time()
        hr_cut = now - 3600.0
        day_cut = now - 86400.0
        with self._lock:
            # Prune records older than 24h for this user
            self._conn.execute("DELETE FROM account_usage WHERE user_id = ? AND epoch < ?", (user_id, day_cut))
            hr_row = self._conn.execute(
                "SELECT COALESCE(SUM(cost), 0) AS used, MIN(epoch) AS oldest FROM account_usage WHERE user_id = ? AND epoch >= ?",
                (user_id, hr_cut),
            ).fetchone()
            day_row = self._conn.execute(
                "SELECT COALESCE(SUM(cost), 0) AS used, MIN(epoch) AS oldest FROM account_usage WHERE user_id = ? AND epoch >= ?",
                (user_id, day_cut),
            ).fetchone()
            hr_used = float(hr_row["used"] or 0.0)
            day_used = float(day_row["used"] or 0.0)
            hr_reset = int(max(1, 3600 - (now - float(hr_row["oldest"])))) if hr_row["oldest"] else 3600
            day_reset = int(max(1, 86400 - (now - float(day_row["oldest"])))) if day_row["oldest"] else 86400

            if day_used + cost > daily_limit:
                snap = {
                    "hourly": {"used": round(hr_used, 2), "remaining": max(0, int(hourly_limit - hr_used)), "limit": hourly_limit, "reset_seconds": hr_reset},
                    "daily": {"used": round(day_used, 2), "remaining": 0, "limit": daily_limit, "reset_seconds": day_reset},
                }
                return False, snap, f"Daily account limit reached ({daily_limit} requests/day). Please try again tomorrow.", day_reset
            if hr_used + cost > hourly_limit:
                snap = {
                    "hourly": {"used": round(hr_used, 2), "remaining": 0, "limit": hourly_limit, "reset_seconds": hr_reset},
                    "daily": {"used": round(day_used, 2), "remaining": max(0, int(daily_limit - day_used)), "limit": daily_limit, "reset_seconds": day_reset},
                }
                mins = max(1, hr_reset // 60)
                return False, snap, f"Hourly account limit reached ({hourly_limit} requests/hour). Resets in ~{mins} min.", hr_reset

            self._conn.execute(
                "INSERT INTO account_usage (user_id, epoch, cost, endpoint) VALUES (?, ?, ?, ?)",
                (user_id, now, float(cost), endpoint[:80]),
            )
            self._conn.commit()
            hr_after = hr_used + cost
            day_after = day_used + cost
            snap = {
                "hourly": {"used": round(hr_after, 2), "remaining": max(0, int(hourly_limit - hr_after)), "limit": hourly_limit, "reset_seconds": hr_reset},
                "daily": {"used": round(day_after, 2), "remaining": max(0, int(daily_limit - day_after)), "limit": daily_limit, "reset_seconds": day_reset},
            }
            return True, snap, None, hr_reset

    def snapshot_metrics(self, limit: int = 500) -> dict[str, Any]:
        with self._lock:
            rows = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM requests ORDER BY epoch DESC LIMIT ?", (limit,)
                ).fetchall()
            ]
            fb = self._conn.execute("SELECT COUNT(*) AS cnt, AVG(helpful) AS rate FROM feedback").fetchone()
            err_cnt = self._conn.execute("SELECT COUNT(*) FROM errors").fetchone()[0]
        daily = self.get_daily_usage()

        live_lat = [r["latency_ms"] for r in rows if r["cache_status"] == "miss"]
        ret_lat = [r["retrieval_ms"] for r in rows]
        g_vals = [r["grounding_score"] for r in rows if r["grounding_score"] is not None]

        def share(kind: str) -> float | None:
            return round(float(np.mean([r["kind"] == kind for r in rows])), 3) if rows else None

        by_strategy: dict[str, int] = {}
        by_intent: dict[str, int] = {}
        for r in rows:
            by_strategy[r["strategy"]] = by_strategy.get(r["strategy"], 0) + 1
            by_intent[r["intent"]] = by_intent.get(r["intent"], 0) + 1

        p95 = round(float(np.percentile(live_lat, 95)), 1) if live_lat else None
        alerts: list[str] = []
        if len(live_lat) >= 15 and p95 is not None and p95 > 5500:
            alerts.append(f"Live p95 latency ({p95} ms) exceeded 5500 ms SLO")
        recent = rows[:50]
        if len(recent) >= 15 and float(np.mean([r["kind"] == "fallback" for r in recent])) > 0.08:
            alerts.append("Fallback rate exceeded 8% over last 50 requests")

        return {
            "uptime_minutes": round((time.time() - self.started_at) / 60.0, 1),
            "requests": len(rows),
            "latency_p50_ms": round(float(np.percentile(live_lat, 50)), 1) if live_lat else None,
            "latency_p95_ms": p95,
            "retrieval_p50_ms": round(float(np.percentile(ret_lat, 50)), 1) if ret_lat else None,
            "cache_hit_rate": round(float(np.mean([r["cache_status"] != "miss" for r in rows])), 3) if rows else None,
            "semantic_cache_rate": round(float(np.mean([r["cache_status"] == "semantic" for r in rows])), 3) if rows else None,
            "crag_correction_rate": round(float(np.mean([r["crag_hops"] > 1 for r in rows])), 3) if rows else None,
            "avg_grounding_score": round(float(np.mean(g_vals)), 3) if g_vals else None,
            "grounded_rate": share("grounded"),
            "general_rate": share("general"),
            "not_sure_rate": share("not_sure"),
            "fallback_rate": share("fallback"),
            "blocked_rate": share("blocked"),
            "avg_tokens": round(float(np.mean([r["tokens"] for r in rows])), 0) if rows else None,
            "feedback_count": int(fb["cnt"]) if fb else 0,
            "helpful_rate": round(float(fb["rate"]), 3) if fb and fb["rate"] is not None else None,
            "client_errors": int(err_cnt),
            "daily_usage": daily,
            "by_strategy": by_strategy,
            "by_intent": by_intent,
            "alerts": alerts,
            "recent": [
                {
                    "time": r["ts"], "request_id": r["request_id"], "asin": r["asin"],
                    "strategy": r["strategy"], "intent": r["intent"], "question": r["question_masked"],
                    "kind": r["kind"], "grounding_score": r["grounding_score"], "crag_hops": r["crag_hops"],
                    "cache_status": r["cache_status"], "latency_ms": r["latency_ms"],
                }
                for r in rows[:15]
            ],
        }

