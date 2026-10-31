"""Tests for demo login, email signup/login/logout, session cookies, and 10/hr + 200/day account quotas."""

from fastapi.testclient import TestClient


def test_unauthenticated_query_rejected_and_demo_login_succeeds(test_app):
    client = TestClient(test_app)
    r_unauth = client.post("/api/v1/ask", json={"asin": "TESTCHARGER", "question": "Can it charge an iPad?"})
    assert r_unauth.status_code == 401

    login = client.post("/api/v1/auth/demo")
    assert login.status_code == 200
    body = login.json()
    assert body["user"]["role"] == "demo"
    assert body["quota"]["hourly"]["limit"] == 10
    assert body["quota"]["daily"]["limit"] == 200

    me = client.get("/api/v1/auth/me")
    assert me.status_code == 200
    assert me.json()["user"]["email"] == "demo@findwise.dev"

    # Logout clears session
    assert client.post("/api/v1/auth/logout").status_code == 200
    assert client.get("/api/v1/auth/me").status_code == 401


def test_register_login_and_enforce_hourly_account_limit(test_app):
    # Raise per-IP burst/minute in test fixture so we specifically verify the 10/hr account cap
    svc = test_app.state.service
    svc.rate_limiter.per_minute = 50.0
    svc.rate_limiter.burst = 50.0

    client = TestClient(test_app)
    reg = client.post(
        "/api/v1/auth/register",
        json={"display_name": "Test Reviewer", "email": "reviewer@example.com", "password": "StrongPassword99"},
    )
    assert reg.status_code == 200
    assert reg.json()["quota"]["hourly"]["limit"] == 10
    assert reg.json()["quota"]["daily"]["limit"] == 200

    # Duplicate email fails cleanly with 409
    dup = client.post(
        "/api/v1/auth/register",
        json={"display_name": "Dup", "email": "reviewer@example.com", "password": "StrongPassword99"},
    )
    assert dup.status_code == 409

    # 10 queries succeed; 11th query hits the 10/hour account limit with HTTP 429
    for i in range(10):
        resp = client.post("/api/v1/retrieve", json={"asin": "TESTCHARGER", "question": f"blue LED query {i}"})
        assert resp.status_code == 200
        assert resp.headers["X-Account-Remaining-Hour"] == str(9 - i)

    blocked = client.post("/api/v1/retrieve", json={"asin": "TESTCHARGER", "question": "11th query"})
    assert blocked.status_code == 429
    assert "Hourly account limit reached" in blocked.json()["error"]
