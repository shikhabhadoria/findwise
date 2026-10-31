"""PBKDF2 password hashing, signed HttpOnly session cookies, and demo account management."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from fastapi import Request, Response

from findwise.storage.sqlite_store import TelemetryStore

SESSION_COOKIE = "findwise_session"
SESSION_TTL_SECONDS = 7 * 86400
DEMO_EMAIL = "demo@findwise.dev"
DEMO_PASSWORD = "DemoUser@2026"
DEMO_NAME = "Demo User"


@dataclass
class AuthenticatedUser:
    user_id: str
    email: str
    display_name: str
    role: str
    hourly_limit: int
    daily_limit: int


def hash_password(password: str, salt: bytes | None = None) -> str:
    raw_salt = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), raw_salt, 120_000)
    return f"pbkdf2_sha256${base64.urlsafe_b64encode(raw_salt).decode()}${base64.urlsafe_b64encode(dk).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, b64_salt, b64_hash = stored.split("$", 2)
        if scheme != "pbkdf2_sha256":
            return False
        raw_salt = base64.urlsafe_b64decode(b64_salt.encode())
        expected = base64.urlsafe_b64decode(b64_hash.encode())
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), raw_salt, 120_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


class AuthManager:
    """Manages user accounts, seeded demo user, signed cookies, and session verification."""

    def __init__(
        self,
        store: TelemetryStore,
        secret: str,
        default_hourly_limit: int = 10,
        default_daily_limit: int = 200,
    ) -> None:
        self.store = store
        self._secret = (secret or "findwise-fallback-secret").encode("utf-8")
        self.default_hourly_limit = default_hourly_limit
        self.default_daily_limit = default_daily_limit
        self.ensure_demo_user()

    @staticmethod
    def _to_user(row: dict[str, Any]) -> AuthenticatedUser:
        return AuthenticatedUser(
            user_id=str(row["user_id"]),
            email=str(row["email"]),
            display_name=str(row["display_name"]),
            role=str(row["role"]),
            hourly_limit=int(row["hourly_limit"]),
            daily_limit=int(row["daily_limit"]),
        )

    def ensure_demo_user(self) -> AuthenticatedUser:
        existing = self.store.get_user_by_email(DEMO_EMAIL)
        if existing is not None:
            return self._to_user(existing)
        uid = "usr_demo_account"
        self.store.create_user(
            uid, DEMO_EMAIL, DEMO_NAME, hash_password(DEMO_PASSWORD), "demo",
            self.default_hourly_limit, self.default_daily_limit,
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        row = self.store.get_user_by_id(uid)
        assert row is not None
        return self._to_user(row)

    def register(self, email: str, password: str, display_name: str) -> AuthenticatedUser:
        norm = email.strip().lower()
        if self.store.get_user_by_email(norm) is not None:
            raise ValueError("An account with this email already exists.")
        uid = f"usr_{uuid.uuid4().hex[:12]}"
        name = display_name.strip() or norm.split("@")[0]
        self.store.create_user(
            uid, norm, name[:60], hash_password(password), "member",
            self.default_hourly_limit, self.default_daily_limit,
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        row = self.store.get_user_by_id(uid)
        assert row is not None
        return self._to_user(row)

    def authenticate(self, email: str, password: str) -> AuthenticatedUser | None:
        row = self.store.get_user_by_email(email.strip().lower())
        if row is None or not verify_password(password, str(row["password_hash"])):
            return None
        return self._to_user(row)

    def demo_user(self) -> AuthenticatedUser:
        return self.ensure_demo_user()

    def issue_token(self, user: AuthenticatedUser) -> str:
        payload = {"uid": user.user_id, "exp": int(time.time()) + SESSION_TTL_SECONDS}
        raw = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()
        sig = hmac.new(self._secret, raw.encode(), hashlib.sha256).hexdigest()
        return f"{raw}.{sig}"

    def verify_token(self, token: str | None) -> AuthenticatedUser | None:
        if not token or "." not in token:
            return None
        raw, sig = token.rsplit(".", 1)
        expected = hmac.new(self._secret, raw.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        try:
            payload = json.loads(base64.urlsafe_b64decode(raw.encode()).decode())
            if int(payload.get("exp", 0)) < int(time.time()):
                return None
            row = self.store.get_user_by_id(str(payload["uid"]))
            return self._to_user(row) if row else None
        except Exception:
            return None

    def set_session_cookie(self, response: Response, request: Request, user: AuthenticatedUser) -> None:
        is_https = request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https"
        response.set_cookie(
            key=SESSION_COOKIE, value=self.issue_token(user), max_age=SESSION_TTL_SECONDS,
            httponly=True, samesite="lax", secure=is_https, path="/",
        )

    @staticmethod
    def clear_session_cookie(response: Response) -> None:
        response.delete_cookie(key=SESSION_COOKIE, path="/")

    def current_user(self, request: Request) -> AuthenticatedUser | None:
        return self.verify_token(request.cookies.get(SESSION_COOKIE))
