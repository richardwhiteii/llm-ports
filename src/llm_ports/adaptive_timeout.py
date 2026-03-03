"""Adaptive timeout that extends while a stream is active."""

import time


class AdaptiveTimeout:
    """Timeout that extends while a stream is producing output.

    Instead of a fixed deadline, this timeout only fires when:
    1. The ceiling (max total time) is reached, OR
    2. The initial window passes AND the stream has been silent for stale_threshold seconds

    While the stream is active (heartbeat called), the timeout extends automatically.

    Args:
        initial: Starting deadline in seconds (default 120)
        ceiling: Maximum total time allowed in seconds (default 600)
        stale: Seconds of silence after initial window before timeout (default 30)
    """

    def __init__(self, initial: float = 120, ceiling: float = 600, stale: float = 30):
        self.initial = initial
        self.ceiling = ceiling
        self.stale = stale
        self._start: float = 0
        self._last_activity: float = 0

    def start(self) -> "AdaptiveTimeout":
        """Record start time. Returns self for chaining."""
        now = time.monotonic()
        self._start = now
        self._last_activity = now
        return self

    def heartbeat(self) -> None:
        """Record stream activity. Call on each message received."""
        self._last_activity = time.monotonic()

    def elapsed(self) -> float:
        """Seconds since start."""
        return time.monotonic() - self._start if self._start else 0

    def is_timed_out(self) -> bool:
        """Check if the timeout has fired.

        Returns True (timed out) when:
        1. elapsed > ceiling (hard cap, always)
        2. elapsed > initial AND (now - last_activity) > stale (stream went silent)

        Returns False (still alive) when:
        1. elapsed < initial (still in initial window)
        2. elapsed > initial BUT (now - last_activity) <= stale (stream still active)
        """
        now = time.monotonic()
        elapsed = now - self._start

        # Hard ceiling - always timeout
        if elapsed >= self.ceiling:
            return True

        # Still within initial window - never timeout
        if elapsed < self.initial:
            return False

        # Past initial window - check if stream is stale
        silence = now - self._last_activity
        return silence >= self.stale

    def remaining(self) -> float:
        """Seconds until next potential timeout check.

        Used as the polling interval for Future.result(timeout=).
        Returns a short interval (5s) to allow frequent checking.
        Returns 0 if already timed out.
        """
        if self.is_timed_out():
            return 0

        now = time.monotonic()
        elapsed = now - self._start

        # During initial window, wait until initial deadline
        if elapsed < self.initial:
            return min(self.initial - elapsed, 5.0)

        # Past initial, poll every 5s to check heartbeat freshness
        return min(5.0, self.ceiling - elapsed)

    def __repr__(self) -> str:
        return (
            f"AdaptiveTimeout(initial={self.initial}, ceiling={self.ceiling}, "
            f"stale={self.stale}, elapsed={self.elapsed():.1f}s)"
        )
