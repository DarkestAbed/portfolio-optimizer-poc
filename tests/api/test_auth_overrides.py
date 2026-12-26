import json

import pytest

from app.auth import APIKeyEntry, Principal, parse_api_keys, resolve_principal
from app.config import OverrideFields, Settings, resolve_effective_settings
from app.errors import (
    AdminKeyRequiredError,
    OverrideLimitExceededError,
    OverrideValidationError,
    UnauthorizedError,
)


def test_parse_api_keys_empty_and_valid():
    assert parse_api_keys(None) == {}
    assert parse_api_keys("") == {}
    raw = json.dumps({
        "user-secret": {"id": "u1", "role": "user", "features": []},
        "admin-secret": {"id": "a1", "role": "admin", "features": ["admin_overrides"]},
    })
    keys = parse_api_keys(raw)
    assert keys["admin-secret"] == APIKeyEntry("a1", "admin", frozenset({"admin_overrides"}))
    assert keys["user-secret"].features == frozenset()


@pytest.mark.parametrize("raw", [
    "not-json",
    json.dumps({"k": {"id": "u1", "role": "root", "features": []}}),
    json.dumps({"k": {"id": "u1", "role": "user", "features": ["unknown"]}}),
    json.dumps({"k": {"id": "a1", "role": "admin", "features": []}}),
    json.dumps({"k": {"id": "u1", "role": "user", "features": ["admin_overrides"]}}),
    json.dumps({"k1": {"id": "dup", "role": "user", "features": []}, "k2": {"id": "dup", "role": "user", "features": []}}),
])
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
    dotenv.write_text('DEFAULT_MIN_OBSERVATIONS=5\nREQUEST_TIMEOUT_S=10\nAPI_KEYS_JSON={"k":{"id":"u1","role":"user","features":[]}}\n')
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
    eff = resolve_effective_settings(base, admin, OverrideFields(min_observations=10, max_assets=100))
    assert eff.min_observations == 10 and eff.max_assets == 100
    with pytest.raises(AdminKeyRequiredError):
        resolve_effective_settings(base, user, OverrideFields(min_observations=10))
    with pytest.raises(OverrideLimitExceededError):
        resolve_effective_settings(base, admin, OverrideFields(min_observations=1))
    with pytest.raises(OverrideLimitExceededError):
        resolve_effective_settings(base, admin, OverrideFields(max_assets=9999))
    with pytest.raises(OverrideValidationError):
        resolve_effective_settings(base, admin, OverrideFields(min_observations=100, max_observations=50))
