"""Configuration, environment variables, and admin override resolution."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from app.auth import APIKeyEntry, Principal, parse_api_keys
from app.errors import (
    AdminKeyRequiredError,
    OverrideLimitExceededError,
    OverrideValidationError,
)


@dataclass(frozen=True)
class EffectiveSettings:
    min_observations: int = 60
    max_assets: int = 500
    max_observations: int = 10_000
    max_cells: int = 1_000_000
    max_upload_bytes: int = 10_485_760
    max_body_bytes: int = 11_534_336
    request_timeout_s: float = 45.0
    solver_deadline_margin_s: float = 1.0
    cvar_alpha: float = 0.05
    zero_eps: float = 1e-12
    feasibility_tol: float = 1e-6
    dinkelbach_max_iter: int = 20
    dinkelbach_tol: float = 1e-9
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 60
    rate_limit_window_s: float = 60.0
    daily_quota_requests: int = 2000
    max_concurrent_requests: int = 8


@dataclass(frozen=True)
class OverrideFields:
    min_observations: int | None = None
    max_assets: int | None = None
    max_observations: int | None = None
    max_cells: int | None = None

    @property
    def is_empty(self) -> bool:
        return all(
            value is None
            for value in (
                self.min_observations,
                self.max_assets,
                self.max_observations,
                self.max_cells,
            )
        )


@dataclass(frozen=True)
class Settings:
    default_min_observations: int = 60
    default_max_assets: int = 500
    default_max_observations: int = 10_000
    default_max_cells: int = 1_000_000
    hard_min_observations_floor: int = 2
    hard_max_assets: int = 5000
    hard_max_observations: int = 100_000
    hard_max_cells: int = 10_000_000
    max_upload_bytes: int = 10_485_760
    max_body_bytes: int = 11_534_336
    request_timeout_s: float = 45.0
    solver_deadline_margin_s: float = 1.0
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 60
    rate_limit_window_s: float = 60.0
    daily_quota_requests: int = 2000
    max_concurrent_requests: int = 8
    idempotency_ttl_s: float = 300.0
    idempotency_max_entries: int = 1000
    shutdown_grace_s: float = 10.0
    docs_enabled: bool = False
    metrics_enabled: bool = True
    api_keys: Mapping[str, APIKeyEntry] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> Settings:
        values = os.environ

        def get_int(name: str, default: int) -> int:
            raw = values.get(name)
            if raw is None or raw == "":
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer") from exc

        def get_float(name: str, default: float) -> float:
            raw = values.get(name)
            if raw is None or raw == "":
                return default
            try:
                return float(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be a number") from exc

        def get_bool(name: str, default: bool) -> bool:
            raw = values.get(name)
            if raw is None or raw == "":
                return default
            lowered = raw.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off"}:
                return False
            raise ValueError(f"{name} must be a boolean")

        return cls(
            default_min_observations=get_int("DEFAULT_MIN_OBSERVATIONS", 60),
            default_max_assets=get_int("DEFAULT_MAX_ASSETS", 500),
            default_max_observations=get_int("DEFAULT_MAX_OBSERVATIONS", 10_000),
            default_max_cells=get_int("DEFAULT_MAX_CELLS", 1_000_000),
            hard_min_observations_floor=get_int("HARD_MIN_OBSERVATIONS_FLOOR", 2),
            hard_max_assets=get_int("HARD_MAX_ASSETS", 5000),
            hard_max_observations=get_int("HARD_MAX_OBSERVATIONS", 100_000),
            hard_max_cells=get_int("HARD_MAX_CELLS", 10_000_000),
            max_upload_bytes=get_int("MAX_UPLOAD_BYTES", 10_485_760),
            max_body_bytes=get_int("MAX_BODY_BYTES", 11_534_336),
            request_timeout_s=get_float("REQUEST_TIMEOUT_S", 45.0),
            solver_deadline_margin_s=get_float("SOLVER_DEADLINE_MARGIN_S", 1.0),
            rate_limit_enabled=get_bool("RATE_LIMIT_ENABLED", True),
            rate_limit_requests=get_int("RATE_LIMIT_REQUESTS", 60),
            rate_limit_window_s=get_float("RATE_LIMIT_WINDOW_S", 60.0),
            daily_quota_requests=get_int("DAILY_QUOTA_REQUESTS", 2000),
            max_concurrent_requests=get_int("MAX_CONCURRENT_REQUESTS", 8),
            idempotency_ttl_s=get_float("IDEMPOTENCY_TTL_S", 300.0),
            idempotency_max_entries=get_int("IDEMPOTENCY_MAX_ENTRIES", 1000),
            shutdown_grace_s=get_float("SHUTDOWN_GRACE_S", 10.0),
            docs_enabled=get_bool("DOCS_ENABLED", False),
            metrics_enabled=get_bool("METRICS_ENABLED", True),
            api_keys=parse_api_keys(values.get("API_KEYS_JSON")),
        )


def resolve_effective_settings(
    base: Settings,
    principal: Principal,
    overrides: OverrideFields | None,
) -> EffectiveSettings:
    if overrides is not None and not overrides.is_empty:
        if "admin_overrides" not in principal.features:
            raise AdminKeyRequiredError("Admin API key required for overrides")

    effective = EffectiveSettings(
        min_observations=base.default_min_observations,
        max_assets=base.default_max_assets,
        max_observations=base.default_max_observations,
        max_cells=base.default_max_cells,
        max_upload_bytes=base.max_upload_bytes,
        max_body_bytes=base.max_body_bytes,
        request_timeout_s=base.request_timeout_s,
        solver_deadline_margin_s=base.solver_deadline_margin_s,
        rate_limit_enabled=base.rate_limit_enabled,
        rate_limit_requests=base.rate_limit_requests,
        rate_limit_window_s=base.rate_limit_window_s,
        daily_quota_requests=base.daily_quota_requests,
        max_concurrent_requests=base.max_concurrent_requests,
    )

    if overrides is None or overrides.is_empty:
        return effective

    def check_range(field_name: str, value: int, low: int, high: int) -> None:
        if value < low or value > high:
            raise OverrideLimitExceededError(
                f"{field_name} must be between {low} and {high}",
                context={"field": field_name, "value": value, "min": low, "max": high},
            )

    changes: dict[str, int] = {}
    if overrides.min_observations is not None:
        check_range(
            "min_observations",
            overrides.min_observations,
            base.hard_min_observations_floor,
            base.hard_max_observations,
        )
        changes["min_observations"] = overrides.min_observations
    if overrides.max_assets is not None:
        check_range("max_assets", overrides.max_assets, 1, base.hard_max_assets)
        changes["max_assets"] = overrides.max_assets
    if overrides.max_observations is not None:
        check_range(
            "max_observations",
            overrides.max_observations,
            2,
            base.hard_max_observations,
        )
        changes["max_observations"] = overrides.max_observations
    if overrides.max_cells is not None:
        check_range("max_cells", overrides.max_cells, 1, base.hard_max_cells)
        changes["max_cells"] = overrides.max_cells

    result = replace(effective, **changes)
    if result.min_observations > result.max_observations:
        raise OverrideValidationError(
            "min_observations must be less than or equal to max_observations",
            context={
                "field": "min_observations",
                "value": result.min_observations,
                "max_observations": result.max_observations,
            },
        )
    return result
