"""Runtime API key parsing and principal resolution."""

from __future__ import annotations

import json
import secrets
from collections.abc import Mapping
from dataclasses import dataclass

from app.errors import UnauthorizedError

SUPPORTED_FEATURES = frozenset({"admin_overrides"})


@dataclass(frozen=True)
class APIKeyEntry:
    id: str
    role: str
    features: frozenset[str]


@dataclass(frozen=True)
class Principal:
    role: str
    features: frozenset[str]
    key_id: str | None = None


ANONYMOUS = Principal("anonymous", frozenset(), None)


def parse_api_keys(raw: str | None) -> dict[str, APIKeyEntry]:
    if raw is None or raw.strip() == "":
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("API_KEYS_JSON must be valid JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("API_KEYS_JSON must be a JSON object")

    entries: dict[str, APIKeyEntry] = {}
    seen_ids: set[str] = set()
    for secret, value in data.items():
        if not isinstance(secret, str) or secret == "":
            raise ValueError("API key secrets must be non-empty strings")
        if not isinstance(value, dict) or set(value) != {"id", "role", "features"}:
            raise ValueError("Each API key entry must have id, role, and features")
        key_id = value.get("id")
        role = value.get("role")
        features = value.get("features")
        if not isinstance(key_id, str) or not key_id:
            raise ValueError("API key id must be a non-empty string")
        if key_id in seen_ids:
            raise ValueError(f"Duplicate API key id: {key_id}")
        if role not in {"user", "admin"}:
            raise ValueError(f"Unsupported API key role: {role}")
        if not isinstance(features, list) or any(not isinstance(f, str) for f in features):
            raise ValueError("API key features must be a list of strings")
        feature_set = frozenset(features)
        if not feature_set <= SUPPORTED_FEATURES:
            raise ValueError("API key has unsupported features")
        if role == "admin" and "admin_overrides" not in feature_set:
            raise ValueError("Admin keys must include admin_overrides")
        if role == "user" and "admin_overrides" in feature_set:
            raise ValueError("User keys must not include admin_overrides")
        seen_ids.add(key_id)
        entries[secret] = APIKeyEntry(key_id, role, feature_set)
    return entries


def resolve_principal(
    api_key: str | None, api_keys: Mapping[str, APIKeyEntry]
) -> Principal:
    if api_key is None or not api_keys:
        return ANONYMOUS
    for secret, entry in api_keys.items():
        if secrets.compare_digest(api_key, secret):
            return Principal(entry.role, entry.features, entry.id)
    raise UnauthorizedError("Invalid API key")
