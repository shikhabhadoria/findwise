"""Structured JSON logging with automatic API key and secret redaction."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any

SECRET_PATTERNS = [
    re.compile(r"(AIza[0-9A-Za-z_\-]{20,})"),
    re.compile(r"(AQ\.[0-9A-Za-z_\-\.]{20,})"),
    re.compile(r"(?i)(api[_-]?key|x-goog-api-key|authorization|bearer)([\"'\s:=]+)([^\s\"',}&]+)"),
]


def redact_secrets(text: str) -> str:
    """Scrub API keys and bearer tokens before emitting logs or error strings."""
    cleaned = text
    for pattern in SECRET_PATTERNS:
        if pattern.groups == 3:
            cleaned = pattern.sub(r"\1\2[REDACTED]", cleaned)
        else:
            cleaned = pattern.sub("[REDACTED_KEY]", cleaned)
    return cleaned


class SecretRedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a) if isinstance(a, str) else a for a in record.args
                )
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": redact_secrets(record.getMessage()),
        }
        for key in ("request_id", "client_ip", "path", "method", "status", "latency_ms", "asin", "strategy"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        if record.exc_info and record.exc_info[1]:
            payload["error"] = redact_secrets(str(record.exc_info[1]))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(SecretRedactingFilter())
    root.handlers.clear()
    root.addHandler(handler)
    # Silence noisy third-party loggers
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
