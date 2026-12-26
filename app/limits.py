"""In-memory rate limiting, quotas, concurrency throttling, and work tracking."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from app.auth import Principal
from app.config import EffectiveSettings


@dataclass(frozen=True)
class LimitPolicy:
    enabled: bool
    rate_limit_requests: int
    rate_limit_window_s: float
    daily_quota_requests: int
    max_concurrent_requests: int


@dataclass(frozen=True)
class LimitDecision:
    allowed: bool
    code: str | None = None
    message: str = ""
    retry_after_s: int = 0
    rate_limit: int = 0
    rate_remaining: int = 0
    rate_reset_epoch: int = 0
    quota_limit: int = 0
    quota_remaining: int = 0
    quota_reset_epoch: int = 0

    def headers(self) -> dict[str, str]:
        result = {
            "X-RateLimit-Limit": str(self.rate_limit),
            "X-RateLimit-Remaining": str(max(0, self.rate_remaining)),
            "X-RateLimit-Reset": str(self.rate_reset_epoch),
            "X-Quota-Limit": str(self.quota_limit),
            "X-Quota-Remaining": str(max(0, self.quota_remaining)),
            "X-Quota-Reset": str(self.quota_reset_epoch),
        }
        if not self.allowed and self.retry_after_s > 0:
            result["Retry-After"] = str(self.retry_after_s)
        return result


def policy_for_principal(principal: Principal, settings: EffectiveSettings) -> LimitPolicy:
    return LimitPolicy(
        enabled=settings.rate_limit_enabled,
        rate_limit_requests=principal.rate_limit_requests or settings.rate_limit_requests,
        rate_limit_window_s=settings.rate_limit_window_s,
        daily_quota_requests=principal.daily_quota_requests or settings.daily_quota_requests,
        max_concurrent_requests=settings.max_concurrent_requests,
    )


@dataclass
class _Bucket:
    tokens: float
    updated: float


class RateLimiter:
    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, _Bucket] = {}
        self._quotas: dict[tuple[str, int], int] = {}

    def check(self, subject: str, policy: LimitPolicy) -> LimitDecision:
        now = self._clock()
        rate_limit = max(1, int(policy.rate_limit_requests))
        quota_limit = max(1, int(policy.daily_quota_requests))
        window = max(float(policy.rate_limit_window_s), 1e-6)
        day = int(now // 86400)
        quota_reset = (day + 1) * 86400
        if not policy.enabled:
            return LimitDecision(
                True,
                rate_limit=rate_limit,
                rate_remaining=rate_limit,
                rate_reset_epoch=int(math.ceil(now + window)),
                quota_limit=quota_limit,
                quota_remaining=quota_limit,
                quota_reset_epoch=int(quota_reset),
            )
        with self._lock:
            qkey = (subject, day)
            used = self._quotas.get(qkey, 0)
            if used >= quota_limit:
                return LimitDecision(
                    False,
                    code="quota_exceeded",
                    message="Daily request quota exceeded",
                    retry_after_s=max(1, int(math.ceil(quota_reset - now))),
                    rate_limit=rate_limit,
                    rate_remaining=rate_limit,
                    rate_reset_epoch=int(math.ceil(now + window)),
                    quota_limit=quota_limit,
                    quota_remaining=0,
                    quota_reset_epoch=int(quota_reset),
                )
            bucket = self._buckets.get(subject)
            capacity = float(rate_limit)
            if bucket is None:
                bucket = _Bucket(tokens=capacity, updated=now)
                self._buckets[subject] = bucket
            elapsed = max(0.0, now - bucket.updated)
            bucket.tokens = min(capacity, bucket.tokens + elapsed * capacity / window)
            bucket.updated = now
            if bucket.tokens < 1.0:
                wait_s = (1.0 - bucket.tokens) * window / capacity
                return LimitDecision(
                    False,
                    code="rate_limited",
                    message="Rate limit exceeded",
                    retry_after_s=max(1, int(math.ceil(wait_s))),
                    rate_limit=rate_limit,
                    rate_remaining=int(math.floor(bucket.tokens)),
                    rate_reset_epoch=int(math.ceil(now + window)),
                    quota_limit=quota_limit,
                    quota_remaining=max(0, quota_limit - used),
                    quota_reset_epoch=int(quota_reset),
                )
            bucket.tokens -= 1.0
            used += 1
            self._quotas[qkey] = used
            stale = [k for k in self._quotas if k[1] < day - 1]
            for key in stale:
                del self._quotas[key]
            return LimitDecision(
                True,
                rate_limit=rate_limit,
                rate_remaining=int(math.floor(bucket.tokens)),
                rate_reset_epoch=int(math.ceil(now + window)),
                quota_limit=quota_limit,
                quota_remaining=max(0, quota_limit - used),
                quota_reset_epoch=int(quota_reset),
            )


class _Lease:
    def __init__(self, limiter: ConcurrencyLimiter) -> None:
        self._limiter = limiter
        self._lock = threading.Lock()
        self._released = False

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._limiter._release()


class ConcurrencyLimiter:
    def __init__(self, limit: int) -> None:
        self._limit = max(1, int(limit))
        self._active = 0
        self._lock = threading.Lock()

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    def acquire(self) -> _Lease | None:
        with self._lock:
            if self._active >= self._limit:
                return None
            self._active += 1
        return _Lease(self)

    def _release(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)


class ActiveWorkTracker:
    def __init__(self) -> None:
        self._active = 0
        self._lock = threading.Lock()

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    def enter(self) -> None:
        with self._lock:
            self._active += 1

    def leave(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)
