"""Authentication & account quota endpoints (demo login, email login, signup, logout, me)."""

from __future__ import annotations

import re

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from findwise.security.auth import DEMO_EMAIL, AuthenticatedUser

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)


class RegisterRequest(BaseModel):
    display_name: str = Field(..., min_length=2, max_length=60)
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)


def _user_payload(svc, user: AuthenticatedUser) -> dict[str, object]:
    quota = svc.telemetry.get_account_quota(user.user_id, user.hourly_limit, user.daily_limit)
    return {
        "user": {
            "user_id": user.user_id,
            "email": user.email,
            "display_name": user.display_name,
            "role": user.role,
        },
        "quota": quota,
    }


@router.post("/demo")
def login_demo(request: Request, response: Response):
    """One-click Demo User sign-in with persisted 10/hour and 200/day account quotas."""
    svc = request.app.state.service
    user = svc.auth.demo_user()
    svc.auth.set_session_cookie(response, request, user)
    return _user_payload(svc, user)


@router.post("/login")
def login(req: LoginRequest, request: Request, response: Response):
    svc = request.app.state.service
    user = svc.auth.authenticate(req.email, req.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    svc.auth.set_session_cookie(response, request, user)
    return _user_payload(svc, user)


@router.post("/register")
def register(req: RegisterRequest, request: Request, response: Response):
    if not EMAIL_RE.match(req.email.strip()):
        raise HTTPException(status_code=422, detail="Please enter a valid email address.")
    svc = request.app.state.service
    try:
        user = svc.auth.register(req.email, req.password, req.display_name)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    svc.auth.set_session_cookie(response, request, user)
    return _user_payload(svc, user)


@router.post("/logout")
def logout(response: Response):
    from findwise.security.auth import AuthManager
    AuthManager.clear_session_cookie(response)
    return {"ok": True}


@router.get("/me")
def me(request: Request):
    svc = request.app.state.service
    user = svc.auth.current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    return _user_payload(svc, user)


@router.get("/demo-info")
def demo_info(request: Request):
    svc = request.app.state.service
    return {
        "email": DEMO_EMAIL,
        "hourly_limit": svc.settings.account_hourly_limit,
        "daily_limit": svc.settings.account_daily_limit,
    }
