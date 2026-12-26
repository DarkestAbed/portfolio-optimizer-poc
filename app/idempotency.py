"""In-memory idempotency cache for POST /optimize-portfolio."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IdempotencyRecord:
    fingerprint: str
    status_code: int
    body: dict[str, Any]
    headers: dict[str, str]
    expires_at: float


@dataclass(frozen=True)
class IdempotencyLookup:
    state: str  # miss | hit | conflict
    record: IdempotencyRecord | None = None


class IdempotencyStore:
    def __init__(
        self,
        ttl_s: float = 300.0,
        max_entries: int = 1000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_s = float(ttl_s)
        self._max_entries = max(1, int(max_entries))
        self._clock = clock
        self._lock = threading.Lock()
        self._records: dict[str, IdempotencyRecord] = {}

    def _purge_locked(self, now: float) -> None:
        expired = [key for key, rec in self._records.items() if rec.expires_at <= now]
        for key in expired:
            del self._records[key]

    def lookup(self, key: str, fingerprint: str) -> IdempotencyLookup:
        now = self._clock()
        with self._lock:
            self._purge_locked(now)
            record = self._records.get(key)
            if record is None:
                return IdempotencyLookup("miss")
            if record.fingerprint != fingerprint:
                return IdempotencyLookup("conflict")
            return IdempotencyLookup("hit", record)

    def save(
        self,
        key: str,
        fingerprint: str,
        body: dict[str, Any],
        headers: dict[str, str],
        *,
        status_code: int = 200,
    ) -> None:
        now = self._clock()
        with self._lock:
            self._purge_locked(now)
            while len(self._records) >= self._max_entries:
                oldest = min(self._records, key=lambda k: self._records[k].expires_at)
                del self._records[oldest]
            self._records[key] = IdempotencyRecord(
                fingerprint=fingerprint,
                status_code=status_code,
                body=dict(body),
                headers=dict(headers),
                expires_at=now + self._ttl_s,
            )
