"""In-process token bucket rate limiting.

Each caller key (a user, or a client address before authentication) gets a
bucket of ``capacity`` requests that refills at ``rate_per_second``. This
protects one server process, which is how the Compose deployment runs the
API (M14); several processes would each keep their own buckets.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(slots=True)
class _Bucket:
    tokens: float
    updated: float


@dataclass(slots=True)
class RateLimiter:
    """Token buckets keyed by caller."""

    capacity: int
    rate_per_second: float
    clock: Callable[[], float] = time.monotonic
    max_keys: int = 100_000
    _buckets: dict[str, _Bucket] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if self.capacity < 1 or self.rate_per_second <= 0:
            raise ValueError("capacity must be >= 1 and rate_per_second > 0")

    def acquire(self, key: str) -> float:
        """Take one token for ``key``.

        Returns:
            0.0 if the request may proceed, otherwise the seconds to wait.
        """
        now = self.clock()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) >= self.max_keys:
                    self._buckets.clear()  # bounded memory; resets everyone's budget
                bucket = _Bucket(tokens=float(self.capacity), updated=now)
                self._buckets[key] = bucket
            elapsed = max(0.0, now - bucket.updated)
            bucket.tokens = min(
                float(self.capacity), bucket.tokens + elapsed * self.rate_per_second
            )
            bucket.updated = now
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return 0.0
            return (1.0 - bucket.tokens) / self.rate_per_second


def retry_after_header(wait_seconds: float) -> str:
    """Whole seconds for a ``Retry-After`` header (at least 1)."""
    return str(max(1, math.ceil(wait_seconds)))
