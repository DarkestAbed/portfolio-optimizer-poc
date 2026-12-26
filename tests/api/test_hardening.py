import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.auth import parse_api_keys
from app.config import Settings
from app.errors import SolverFailureError
from app.idempotency import IdempotencyStore
from app.limits import ActiveWorkTracker, ConcurrencyLimiter
from app.main import SECURITY_HEADERS, create_app


def post(client, raw, risk="1.0", max_weight="0.15", path="/v1/optimize-portfolio", headers=None):
    return client.post(
        path,
        files={"file": ("returns.csv", raw, "text/csv")},
        data={"risk_level": risk, "max_weight": max_weight},
        headers=headers or {},
    )


def test_v1_and_legacy_routes_and_security_headers(fast_client, sample_csv_bytes):
    for path in ("/v1/optimize-portfolio", "/optimize-portfolio"):
        resp = post(fast_client, sample_csv_bytes, path=path)
        assert resp.status_code == 200
        assert "optimal_portfolio" in resp.json()
        assert resp.headers["X-API-Version"] == "v1"
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["X-Frame-Options"] == "DENY"
        assert resp.headers["Referrer-Policy"] == "no-referrer"
        assert "default-src 'none'" in resp.headers["Content-Security-Policy"]
        assert "geolocation=()" in resp.headers["Permissions-Policy"]
        assert resp.headers["X-RateLimit-Limit"]
        assert resp.headers["X-Quota-Limit"]
        assert resp.headers["X-Request-ID"]


def test_docs_pages_get_relaxed_csp_while_api_stays_strict(fast_client):
    for path in ("/docs", "/redoc"):
        resp = fast_client.get(path)
        assert resp.status_code == 200
        csp = resp.headers["Content-Security-Policy"]
        assert "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net" in csp
        assert "connect-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert resp.headers["X-Frame-Options"] == "DENY"
    strict_csp = SECURITY_HEADERS["Content-Security-Policy"]
    for path in ("/health", "/openapi.json"):
        resp = fast_client.get(path)
        assert resp.status_code == 200
        assert resp.headers["Content-Security-Policy"] == strict_csp


def test_security_headers_present_on_error(fast_client, sample_csv_bytes):
    resp = fast_client.post(
        "/v1/optimize-portfolio",
        files={"file": ("returns.txt", sample_csv_bytes, "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.15"},
    )
    assert resp.status_code == 415
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert resp.headers["X-API-Version"] == "v1"


def test_docs_enabled_by_default_and_can_be_disabled(fast_client):
    docs = fast_client.get("/docs")
    assert docs.status_code == 200
    assert "swagger" in docs.text.lower()
    openapi_response = fast_client.get("/openapi.json")
    assert openapi_response.status_code == 200
    openapi = openapi_response.json()
    assert "/v1/optimize-portfolio" in openapi["paths"]
    assert "/optimize-portfolio" in openapi["paths"]
    disabled = TestClient(create_app(replace(Settings(), docs_enabled=False)))
    assert disabled.get("/docs").status_code == 404
    assert disabled.get("/openapi.json").status_code == 404


def test_metrics_endpoint_and_counters(fast_client, sample_csv_bytes):
    initial = fast_client.get("/metrics")
    assert initial.status_code == 200
    assert initial.headers["content-type"].startswith("text/plain")
    assert post(fast_client, sample_csv_bytes).status_code == 200
    text = fast_client.get("/metrics").text
    assert (
        'portfolio_optimize_requests_total{method="POST",'
        'path="/v1/optimize-portfolio",status="200"}'
    ) in text
    assert "portfolio_optimize_request_duration_seconds_bucket" in text
    assert 'portfolio_optimize_outcomes_total{fallback="none",objective="cvar_ratio"}' in text
    disabled = TestClient(create_app(replace(Settings(), metrics_enabled=False)))
    assert disabled.get("/metrics").status_code == 404


def test_idempotency_replay_conflict_and_invalid_key(monkeypatch, fast_client, sample_csv_bytes):
    import app.api.routes as routes

    real = routes.optimize_portfolio
    calls = {"n": 0}

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr("app.api.routes.optimize_portfolio", counting)
    first_headers = {"Idempotency-Key": "idem-key-1"}
    r1 = post(fast_client, sample_csv_bytes, headers=first_headers)
    assert r1.status_code == 200
    assert r1.headers["Idempotency-Key"] == "idem-key-1"
    assert r1.headers["Idempotency-Replayed"] == "false"
    body1 = r1.json()
    r2 = post(fast_client, sample_csv_bytes, headers=first_headers)
    assert r2.status_code == 200
    assert r2.headers["Idempotency-Replayed"] == "true"
    assert r2.json() == body1
    assert calls["n"] == 1
    r3 = post(fast_client, sample_csv_bytes, risk="0.015", headers=first_headers)
    assert r3.status_code == 409
    assert r3.json()["detail"]["code"] == "idempotency_conflict"
    assert calls["n"] == 1
    r4 = post(fast_client, sample_csv_bytes, headers={"Idempotency-Key": "idem-key-2"})
    assert r4.status_code == 200
    assert r4.headers["Idempotency-Replayed"] == "false"
    assert calls["n"] == 2
    r5 = post(fast_client, sample_csv_bytes, headers={"Idempotency-Key": "x" * 129})
    assert r5.status_code == 422
    assert r5.json()["detail"]["code"] == "validation_error"
    assert calls["n"] == 2


def test_idempotency_store_expiry_conflict_and_capacity():
    now = [1000.0]
    store = IdempotencyStore(ttl_s=5.0, max_entries=2, clock=lambda: now[0])
    assert store.lookup("a", "fp").state == "miss"
    store.save("a", "fp", {"x": 1}, {"H": "v"})
    hit = store.lookup("a", "fp")
    assert hit.state == "hit" and hit.record is not None and hit.record.body == {"x": 1}
    assert store.lookup("a", "other").state == "conflict"
    now[0] = 1001.0
    store.save("b", "fp", {}, {})
    now[0] = 1002.0
    store.save("c", "fp", {}, {})
    assert store.lookup("a", "fp").state == "miss"
    assert store.lookup("b", "fp").state == "hit"
    assert store.lookup("c", "fp").state == "hit"
    now[0] = 1006.5
    assert store.lookup("b", "fp").state == "miss"
    assert store.lookup("c", "fp").state == "hit"


def test_rate_limit_api_headers_and_metrics():
    settings = replace(
        Settings(),
        default_min_observations=2,
        rate_limit_requests=2,
        rate_limit_window_s=60.0,
        daily_quota_requests=100,
    )
    client = TestClient(create_app(settings))
    raw = b"date,A,B\n2024-01-01,0.1,0.2\n2024-01-02,0.3,0.4\n"
    r1 = post(client, raw, risk="1.0", max_weight="1.0")
    r2 = post(client, raw, risk="1.0", max_weight="1.0")
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.headers["X-RateLimit-Limit"] == "2"
    assert r2.headers["X-RateLimit-Remaining"] == "0"
    r3 = post(client, raw, risk="1.0", max_weight="1.0")
    assert r3.status_code == 429
    assert r3.json()["detail"]["code"] == "rate_limited"
    assert r3.headers["X-RateLimit-Limit"] == "2"
    assert int(r3.headers["Retry-After"]) >= 1
    assert r3.headers["X-Request-ID"]
    metrics_text = client.get("/metrics").text
    assert 'portfolio_rate_limited_total{reason="rate_limited"}' in metrics_text


def test_quota_api():
    settings = replace(
        Settings(),
        default_min_observations=2,
        rate_limit_requests=100,
        daily_quota_requests=2,
    )
    client = TestClient(create_app(settings))
    raw = b"date,A,B\n2024-01-01,0.1,0.2\n2024-01-02,0.3,0.4\n"
    assert post(client, raw, risk="1.0", max_weight="1.0").status_code == 200
    assert post(client, raw, risk="1.0", max_weight="1.0").status_code == 200
    r3 = post(client, raw, risk="1.0", max_weight="1.0")
    assert r3.status_code == 429
    assert r3.json()["detail"]["code"] == "quota_exceeded"
    assert r3.headers["X-Quota-Limit"] == "2"
    assert int(r3.headers["Retry-After"]) >= 1


def test_rate_limit_disabled():
    settings = replace(
        Settings(),
        default_min_observations=2,
        rate_limit_enabled=False,
        rate_limit_requests=1,
    )
    client = TestClient(create_app(settings))
    raw = b"date,A,B\n2024-01-01,0.1,0.2\n2024-01-02,0.3,0.4\n"
    for _ in range(3):
        assert post(client, raw, risk="1.0", max_weight="1.0").status_code == 200


def test_per_key_rate_limit_override():
    keys = parse_api_keys(
        json.dumps(
            {
                "user-limited": {
                    "id": "u1",
                    "role": "user",
                    "features": [],
                    "rate_limit_requests": 1,
                    "daily_quota_requests": 50,
                }
            }
        )
    )
    settings = replace(
        Settings(),
        default_min_observations=2,
        rate_limit_requests=100,
        api_keys=keys,
    )
    client = TestClient(create_app(settings))
    raw = b"date,A,B\n2024-01-01,0.1,0.2\n2024-01-02,0.3,0.4\n"
    h = {"X-API-Key": "user-limited"}
    r1 = post(client, raw, risk="1.0", max_weight="1.0", headers=h)
    assert r1.status_code == 200 and r1.headers["X-RateLimit-Limit"] == "1"
    r2 = post(client, raw, risk="1.0", max_weight="1.0", headers=h)
    assert r2.status_code == 429 and r2.json()["detail"]["code"] == "rate_limited"
    assert post(client, raw, risk="1.0", max_weight="1.0").status_code == 200


@pytest.mark.parametrize("value", [0, -1, "2", True])
def test_api_key_optional_limit_validation(value):
    raw = json.dumps(
        {"k": {"id": "u1", "role": "user", "features": [], "rate_limit_requests": value}}
    )
    with pytest.raises(ValueError):
        parse_api_keys(raw)


def test_concurrency_limiter_and_active_work_tracker():
    limiter = ConcurrencyLimiter(1)
    lease = limiter.acquire()
    assert lease is not None and limiter.active == 1
    assert limiter.acquire() is None
    lease.release()
    lease.release()
    assert limiter.active == 0
    lease2 = limiter.acquire()
    assert lease2 is not None
    lease2.release()
    tracker = ActiveWorkTracker()
    tracker.enter()
    assert tracker.active == 1
    tracker.leave()
    tracker.leave()
    assert tracker.active == 0


def test_concurrency_lease_released_after_worker_error(monkeypatch, sample_csv_bytes):
    import app.api.routes as routes

    real = routes.optimize_portfolio
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise SolverFailureError("boom")
        return real(*args, **kwargs)

    monkeypatch.setattr("app.api.routes.optimize_portfolio", flaky)
    settings = replace(
        Settings(),
        max_concurrent_requests=1,
        rate_limit_requests=100,
    )
    app = create_app(settings)
    client = TestClient(app)
    r1 = post(client, sample_csv_bytes)
    assert r1.status_code == 500
    r2 = post(client, sample_csv_bytes)
    assert r2.status_code == 200
    assert app.state.active_work.active == 0
    assert app.state.concurrency_limiter.active == 0


def test_asgi_max_body_size_content_length_and_security_headers(sample_csv_bytes):
    settings = replace(Settings(), max_body_bytes=100)
    client = TestClient(create_app(settings))
    resp = client.post(
        "/v1/optimize-portfolio",
        files={"file": ("returns.csv", sample_csv_bytes, "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.15"},
    )
    assert resp.status_code == 413
    detail = resp.json()["detail"]
    assert detail["code"] == "file_too_large"
    assert detail["context"]["limit"] == 100
    assert resp.headers["X-Content-Type-Options"] == "nosniff"


def test_asgi_max_body_size_streaming_receive_limit():
    import asyncio

    from app.body_limit import MaxBodySizeMiddleware

    called = {"app": False}

    async def downstream(scope, receive, send):
        called["app"] = True
        while True:
            message = await receive()
            if not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def run() -> list[dict]:
        middleware = MaxBodySizeMiddleware(downstream, max_bytes=5)
        messages = [
            {"type": "http.request", "body": b"123", "more_body": True},
            {"type": "http.request", "body": b"456", "more_body": False},
        ]
        sent: list[dict] = []

        async def receive():
            return messages.pop(0)

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "POST", "path": "/", "headers": []}
        await middleware(scope, receive, send)
        return sent

    sent = asyncio.run(run())
    assert called["app"] is True
    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 413
    assert b"file_too_large" in sent[1]["body"]
