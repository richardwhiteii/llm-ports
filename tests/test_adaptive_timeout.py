"""Tests for AdaptiveTimeout — standalone, no Agent SDK needed."""

import time
import pytest
from llm_ports.adaptive_timeout import AdaptiveTimeout


class FakeClock:
    """Deterministic clock for testing."""

    def __init__(self, start: float = 1000.0):
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(time, "monotonic", fake.monotonic)
    return fake


def test_default_values():
    at = AdaptiveTimeout()
    assert at.initial == 120
    assert at.ceiling == 600
    assert at.stale == 30


def test_custom_values():
    at = AdaptiveTimeout(initial=60, ceiling=300, stale=10)
    assert at.initial == 60
    assert at.ceiling == 300
    assert at.stale == 10


def test_not_timed_out_within_initial_window(clock):
    at = AdaptiveTimeout(initial=120, ceiling=600, stale=30).start()

    # At t=0, not timed out
    assert not at.is_timed_out()

    # At t=60, still within initial window
    clock.advance(60)
    assert not at.is_timed_out()

    # At t=119, still within initial window
    clock.advance(59)
    assert not at.is_timed_out()


def test_timed_out_after_initial_no_heartbeat(clock):
    at = AdaptiveTimeout(initial=10, ceiling=600, stale=5).start()

    # Advance past initial + stale with no heartbeat
    clock.advance(16)  # 10 (initial) + 6 (> stale of 5)
    assert at.is_timed_out()


def test_extends_with_heartbeat(clock):
    at = AdaptiveTimeout(initial=10, ceiling=600, stale=5).start()

    # Advance past initial
    clock.advance(12)

    # Without heartbeat, would be stale (12s elapsed, last activity at 0, silence=12 > stale=5)
    assert at.is_timed_out()

    # Reset and try with heartbeat
    at2 = AdaptiveTimeout(initial=10, ceiling=600, stale=5).start()
    clock.advance(0)  # reset relative

    # Simulate: start, advance 8s, heartbeat, advance 3s more → total 11s, silence=3s < stale=5
    at3 = AdaptiveTimeout(initial=10, ceiling=600, stale=5).start()
    clock.advance(8)
    at3.heartbeat()
    clock.advance(3)  # total 11s elapsed, but last heartbeat was 3s ago (< stale=5)
    assert not at3.is_timed_out()


def test_stale_after_heartbeat(clock):
    at = AdaptiveTimeout(initial=10, ceiling=600, stale=5).start()

    # Heartbeat at t=8
    clock.advance(8)
    at.heartbeat()

    # At t=14 (silence = 6s > stale=5), should timeout
    clock.advance(6)
    assert at.is_timed_out()


def test_ceiling_overrides_heartbeat(clock):
    at = AdaptiveTimeout(initial=10, ceiling=30, stale=5).start()

    # Keep heartbeating every 2s
    for _ in range(20):
        clock.advance(2)
        at.heartbeat()

    # 40s elapsed, past ceiling of 30s — should timeout despite active stream
    assert at.is_timed_out()


def test_elapsed(clock):
    at = AdaptiveTimeout().start()
    assert at.elapsed() == 0
    clock.advance(42.5)
    assert at.elapsed() == 42.5


def test_remaining_during_initial(clock):
    at = AdaptiveTimeout(initial=120, ceiling=600, stale=30).start()
    r = at.remaining()
    # Should be min(120, 5) = 5 (poll interval capped at 5s)
    assert r == 5.0


def test_remaining_after_timeout(clock):
    at = AdaptiveTimeout(initial=10, ceiling=30, stale=5).start()
    clock.advance(31)
    assert at.remaining() == 0


def test_start_returns_self():
    at = AdaptiveTimeout()
    result = at.start()
    assert result is at


def test_repr():
    at = AdaptiveTimeout(initial=60, ceiling=300, stale=15)
    r = repr(at)
    assert "initial=60" in r
    assert "ceiling=300" in r
    assert "stale=15" in r
