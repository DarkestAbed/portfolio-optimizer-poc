"""Domain and HTTP error hierarchy for the portfolio optimization API."""

from __future__ import annotations

from typing import Any


class APIError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        context: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = dict(context or {})
        self.headers: dict[str, str] = dict(headers or {})


class UnsupportedFileTypeError(APIError):
    status_code = 415
    code = "unsupported_file_type"


class UnauthorizedError(APIError):
    status_code = 401
    code = "invalid_api_key"


class AdminKeyRequiredError(APIError):
    status_code = 403
    code = "admin_key_required"


class FileTooLargeError(APIError):
    status_code = 413
    code = "file_too_large"


class ValidationAPIError(APIError):
    status_code = 422
    code = "validation_error"


class EmptyFileError(APIError):
    status_code = 422
    code = "invalid_csv"


class EncodingError(APIError):
    status_code = 422
    code = "invalid_csv"


class MalformedCSVError(APIError):
    status_code = 422
    code = "invalid_csv"


class BlankTickerError(APIError):
    status_code = 422
    code = "blank_ticker"


class DuplicateTickerError(APIError):
    status_code = 422
    code = "duplicate_ticker"


class IncompleteDataError(APIError):
    status_code = 422
    code = "incomplete_data"


class InvalidNumericError(APIError):
    status_code = 422
    code = "invalid_numeric"


class NonFiniteValueError(APIError):
    status_code = 422
    code = "non_finite_value"


class InvalidDateError(APIError):
    status_code = 422
    code = "invalid_date"


class InsufficientDataError(APIError):
    status_code = 422
    code = "insufficient_data"


class LimitExceededError(APIError):
    status_code = 422
    code = "limit_exceeded"


class OverrideValidationError(APIError):
    status_code = 422
    code = "invalid_override"


class OverrideLimitExceededError(APIError):
    status_code = 422
    code = "override_limit_exceeded"


class InfeasibleMaxWeightError(APIError):
    status_code = 422
    code = "infeasible_max_weight"


class InfeasibleRiskLevelError(APIError):
    status_code = 422
    code = "infeasible_risk_level"


class DegenerateReturnsError(APIError):
    status_code = 422
    code = "degenerate_returns"


class RequestTimeoutError(APIError):
    status_code = 504
    code = "request_timeout"


class SolverFailureError(APIError):
    status_code = 500
    code = "solver_failure"


class InternalError(APIError):
    status_code = 500
    code = "internal_error"


class RateLimitedError(APIError):
    status_code = 429
    code = "rate_limited"


class QuotaExceededError(APIError):
    status_code = 429
    code = "quota_exceeded"


class ConcurrencyLimitError(APIError):
    status_code = 429
    code = "concurrency_limit"


class IdempotencyConflictError(APIError):
    status_code = 409
    code = "idempotency_conflict"
