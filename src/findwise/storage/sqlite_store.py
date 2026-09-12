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

