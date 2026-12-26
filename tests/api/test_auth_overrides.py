import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.auth import APIKeyEntry, Principal, parse_api_keys, resolve_principal
from app.config import OverrideFields, Settings, resolve_effective_settings
from app.errors import (
    AdminKeyRequiredError,
    OverrideLimitExceededError,
    OverrideValidationError,
    UnauthorizedError,
)
from app.main import create_app


def test_parse_api_keys_empty_and_valid():
    assert parse_api_keys(None) == {}
    assert parse_api_keys("") == {}
    raw = json.dumps(
        {
            "user-secret": {"id": "u1", "role": "user", "features": []},
            "admin-secret": {"id": "a1", "role": "admin", "features": ["admin_overrides"]},
        }
    )
    keys = parse_api_keys(raw)
    assert keys["admin-secret"] == APIKeyEntry("a1", "admin", frozenset({"admin_overrides"}))
    assert keys["user-secret"].features == frozenset()


@pytest.mark.parametrize(
    "raw",
    [
        "not-json",
        json.dumps({"k": {"id": "u1", "role": "root", "features": []}}),
        json.dumps({"k": {"id": "u1", "role": "user", "features": ["unknown"]}}),
        json.dumps({"k": {"id": "a1", "role": "admin", "features": []}}),
        json.dumps({"k": {"id": "u1", "role": "user", "features": ["admin_overrides"]}}),
        json.dumps(
            {
                "k1": {"id": "dup", "role": "user", "features": []},
                "k2": {"id": "dup", "role": "user", "features": []},
            }
        ),
    ],
)
def test_parse_api_keys_rejects_invalid_config(raw):
    with pytest.raises(ValueError):
        parse_api_keys(raw)


def test_resolve_principal_policies():
    keys = {
        "user-secret": APIKeyEntry("u1", "user", frozenset()),
        "admin-secret": APIKeyEntry("a1", "admin", frozenset({"admin_overrides"})),
    }
    assert resolve_principal(None, keys).role == "anonymous"
    assert resolve_principal("user-secret", keys).key_id == "u1"
    assert resolve_principal("admin-secret", keys).features == frozenset({"admin_overrides"})
    with pytest.raises(UnauthorizedError) as exc:
        resolve_principal("wrong", keys)
    assert exc.value.status_code == 401 and exc.value.code == "invalid_api_key"
    assert resolve_principal("anything", {}).role == "anonymous"


def test_settings_from_env_reads_dotenv_and_env_precedence(tmp_path, monkeypatch):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        'DEFAULT_MIN_OBSERVATIONS=5\nREQUEST_TIMEOUT_S=10\nAPI_KEYS_JSON={"k":{"id":"u1","role":"user","features":[]}}\n'
    )
    monkeypatch.setenv("ENV_FILE", str(dotenv))
    monkeypatch.delenv("DEFAULT_MIN_OBSERVATIONS", raising=False)
    monkeypatch.delenv("REQUEST_TIMEOUT_S", raising=False)
    monkeypatch.delenv("API_KEYS_JSON", raising=False)
    s = Settings.from_env()
    assert s.default_min_observations == 5
    assert s.request_timeout_s == 10.0
    assert "k" in s.api_keys
    monkeypatch.setenv("DEFAULT_MIN_OBSERVATIONS", "7")
    assert Settings.from_env().default_min_observations == 7


def test_resolve_effective_settings_overrides_and_bounds():
    base = Settings()
    admin = Principal("admin", frozenset({"admin_overrides"}), "a1")
    user = Principal("user", frozenset(), "u1")
    default = resolve_effective_settings(base, user, None)
    assert default.min_observations == 60 and default.max_assets == 500
    eff = resolve_effective_settings(
        base, admin, OverrideFields(min_observations=10, max_assets=100)
    )
    assert eff.min_observations == 10 and eff.max_assets == 100
    with pytest.raises(AdminKeyRequiredError):
        resolve_effective_settings(base, user, OverrideFields(min_observations=10))
    with pytest.raises(OverrideLimitExceededError):
        resolve_effective_settings(base, admin, OverrideFields(min_observations=1))
    with pytest.raises(OverrideLimitExceededError):
        resolve_effective_settings(base, admin, OverrideFields(max_assets=9999))
    with pytest.raises(OverrideValidationError):
        resolve_effective_settings(
            base, admin, OverrideFields(min_observations=100, max_observations=50)
        )


KEYS_JSON = json.dumps(
    {
        "user-secret-key": {"id": "u1", "role": "user", "features": []},
        "admin-secret-key": {"id": "a1", "role": "admin", "features": ["admin_overrides"]},
    }
)


def make_client(keys_json=KEYS_JSON, **overrides):
    base = Settings(api_keys=parse_api_keys(keys_json) if keys_json else {})
    return TestClient(create_app(replace(base, **overrides)))


def small_csv(n_assets=2, n_rows=5):
    patterns = [
        [0.01, -0.02, 0.015, -0.005, 0.0],
        [-0.005, 0.01, -0.01, 0.02, 0.005],
        [0.002, -0.003, 0.004, -0.001, 0.0],
    ]
    head = "date," + ",".join(f"A{i}" for i in range(n_assets))
    rows = [
        f"2024-01-{i + 1:02d},"
        + ",".join(f"{patterns[j % len(patterns)][i]:.6f}" for j in range(n_assets))
        for i in range(n_rows)
    ]
    return ("\n".join([head] + rows) + "\n").encode()


def post(client, raw, key=None, filename="returns.csv", **form):
    data = {"risk_level": "1.0", "max_weight": "0.9", **{k: str(v) for k, v in form.items()}}
    headers = {"X-API-Key": key} if key is not None else {}
    return client.post(
        "/optimize-portfolio",
        files={"file": (filename, raw, "text/csv")},
        data=data,
        headers=headers,
    )


def test_api_key_policy_anonymous_user_admin_invalid():
    c = make_client(default_min_observations=2)
    raw = small_csv()
    assert post(c, raw).status_code == 200
    assert post(c, raw, key="user-secret-key").status_code == 200
    assert post(c, raw, key="admin-secret-key").status_code == 200
    bad = post(c, raw, key="wrong")
    assert bad.status_code == 401 and bad.json()["detail"]["code"] == "invalid_api_key"
    assert "wrong" not in bad.text


def test_invalid_key_with_overrides_returns_401_not_403():
    c = make_client(default_min_observations=2)
    resp = post(c, small_csv(), key="wrong", min_observations=2)
    assert resp.status_code == 401
    assert resp.json()["detail"]["code"] == "invalid_api_key"


def test_overrides_require_admin_feature():
    c = make_client(default_min_observations=2)
    raw = small_csv()
    anon = post(c, raw, min_observations=2)
    assert anon.status_code == 403 and anon.json()["detail"]["code"] == "admin_key_required"
    user = post(c, raw, key="user-secret-key", min_observations=2)
    assert user.status_code == 403 and user.json()["detail"]["code"] == "admin_key_required"


def test_admin_override_min_observations_applied_per_request():
    c = make_client()
    raw = small_csv(n_rows=5)
    rejected = post(c, raw)
    assert rejected.status_code == 422 and rejected.json()["detail"]["code"] == "insufficient_data"
    accepted = post(c, raw, key="admin-secret-key", min_observations=5)
    assert accepted.status_code == 200
    body = accepted.json()
    assert "optimal_portfolio" in body
    assert len(body["optimal_portfolio"]) == 2


def test_admin_overrides_do_not_leak_to_next_request():
    c = make_client()
    raw = small_csv(n_rows=5)
    assert post(c, raw, key="admin-secret-key", min_observations=5).status_code == 200
    resp = post(c, raw)
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "insufficient_data"


def test_admin_override_max_assets_and_limits_errors():
    c = make_client(default_min_observations=2)
    raw = small_csv(n_assets=3, n_rows=5)
    too_many = post(c, raw, key="admin-secret-key", max_assets=2)
    assert too_many.status_code == 422
    detail = too_many.json()["detail"]
    assert detail["code"] == "limit_exceeded"
    assert detail["context"]["limit_name"] == "max_assets"
    assert post(c, raw, key="admin-secret-key", max_assets=3).status_code == 200
    over_hard = post(c, raw, key="admin-secret-key", max_assets=99999)
    assert (
        over_hard.status_code == 422
        and over_hard.json()["detail"]["code"] == "override_limit_exceeded"
    )
    inconsistent = post(c, raw, key="admin-secret-key", min_observations=50, max_observations=10)
    assert (
        inconsistent.status_code == 422
        and inconsistent.json()["detail"]["code"] == "invalid_override"
    )
    bad_type = post(c, raw, key="admin-secret-key", min_observations="abc")
    assert bad_type.status_code == 422 and bad_type.json()["detail"]["code"] == "validation_error"


def test_open_mode_ignores_unknown_header_when_no_keys_configured():
    c = make_client(keys_json=None, default_min_observations=2)
    assert post(c, small_csv(), key="anything").status_code == 200
