"""Tests for the token bucket rate limiter."""

from __future__ import annotations

import pytest

from trojantrace_backend.security.ratelimit import RateLimiter, retry_after_header


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_burst_then_refill() -> None:
    clock = FakeClock()
    limiter = RateLimiter(capacity=3, rate_per_second=1.0, clock=clock)
    assert [limiter.acquire("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    wait = limiter.acquire("a")
    assert wait == pytest.approx(1.0)
    clock.now = 0.5
    assert limiter.acquire("a") == pytest.approx(0.5)
    clock.now = 1.0
    assert limiter.acquire("a") == 0.0


def test_keys_are_independent_and_capacity_caps_refill() -> None:
    clock = FakeClock()
    limiter = RateLimiter(capacity=2, rate_per_second=10.0, clock=clock)
    limiter.acquire("a")
    limiter.acquire("a")
    assert limiter.acquire("b") == 0.0
    clock.now = 100.0
    assert [limiter.acquire("a") for _ in range(3)][2] > 0


def test_key_table_is_bounded() -> None:
    limiter = RateLimiter(capacity=1, rate_per_second=1.0, clock=FakeClock(), max_keys=2)
    for key in ("a", "b", "c"):
        assert limiter.acquire(key) == 0.0
    assert len(limiter._buckets) <= 2


def test_invalid_settings() -> None:
    with pytest.raises(ValueError, match="capacity"):
        RateLimiter(capacity=0, rate_per_second=1.0)
    with pytest.raises(ValueError, match="capacity"):
        RateLimiter(capacity=1, rate_per_second=0.0)


@pytest.mark.parametrize(("wait", "header"), [(0.01, "1"), (1.0, "1"), (1.2, "2")])
def test_retry_after_header(wait: float, header: str) -> None:
    assert retry_after_header(wait) == header
