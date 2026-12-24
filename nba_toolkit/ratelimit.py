"""Adaptive rate limiting and circuit breaking."""

from __future__ import annotations

import logging
import random
import threading
import time
from typing import Callable

from .config import HostPolicy
from .errors import CircuitOpenError

log = logging.getLogger("nba_toolkit")


class AdaptiveRateLimiter:
    """Thread-safe pacer for a single host.

    * Enforces a minimum gap between requests plus random jitter.
    * AIMD-style adaptation: the gap doubles on throttling/failure signals and
      decays back toward the baseline (x0.85) on every success.
    * Optionally inserts a longer pause every ``pause_every`` requests, which
      keeps long bulk jobs under the radar of burst detectors.
    """

    def __init__(
        self,
        policy: HostPolicy,
        pause_every: int = 0,
        pause_seconds: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.policy = policy
        self.pause_every = pause_every
        self.pause_seconds = pause_seconds
        self._sleep = sleep
        self._clock = clock
        self._interval = policy.min_interval
        self._next_allowed = 0.0
        self._count = 0
        self._lock = threading.Lock()
        self.total_wait = 0.0

    @property
    def current_interval(self) -> float:
        return self._interval

    def acquire(self) -> float:
        """Block until a request may be sent. Returns seconds waited."""
        with self._lock:
            wait = self._next_allowed - self._clock()
            if wait > 0:
                self._sleep(wait)
                self.total_wait += wait
            self._count += 1
            gap = self._interval + random.uniform(0, self.policy.jitter)
            if self.pause_every and self._count % self.pause_every == 0:
                log.info("rate limiter: scheduled %.1fs breather after %d requests", self.pause_seconds, self._count)
                gap += self.pause_seconds
            self._next_allowed = self._clock() + gap
            return max(wait, 0.0)

    def on_success(self) -> None:
        with self._lock:
            self._interval = max(self.policy.min_interval, self._interval * 0.85)

    def on_throttle(self) -> None:
        with self._lock:
            self._interval = min(self.policy.max_interval, max(self._interval, self.policy.min_interval) * 2)
            log.debug("rate limiter: backing off, interval now %.2fs", self._interval)

    def delay(self, seconds: float) -> None:
        """Push the next allowed request at least ``seconds`` into the future."""
        with self._lock:
            self._next_allowed = max(self._next_allowed, self._clock() + seconds)


class CircuitBreaker:
    """Classic closed -> open -> half-open breaker for a single host.

    After ``threshold`` consecutive hard failures the circuit opens; for the next
    ``cooldown`` seconds requests either wait it out (mode='wait') or fail fast
    (mode='fail'). The first request after the cooldown is a trial: success
    closes the circuit, failure re-opens it immediately.
    """

    CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"

    def __init__(
        self,
        threshold: int,
        cooldown: float,
        mode: str = "wait",
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.threshold = threshold
        self.cooldown = cooldown
        self.mode = mode
        self._sleep = sleep
        self._clock = clock
        self.state = self.CLOSED
        self.failures = 0
        self.opened_at = 0.0
        self._lock = threading.Lock()

    def before_request(self) -> None:
        with self._lock:
            if self.state != self.OPEN:
                return
            remaining = self.cooldown - (self._clock() - self.opened_at)
            if remaining > 0:
                if self.mode == "fail":
                    raise CircuitOpenError(f"circuit open, retry in {remaining:.0f}s")
                log.warning("circuit open: cooling down %.0fs before retrying", remaining)
                self._sleep(remaining)
            self.state = self.HALF_OPEN

    def record_success(self) -> None:
        with self._lock:
            self.failures = 0
            self.state = self.CLOSED

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.state == self.HALF_OPEN or self.failures >= self.threshold:
                self.state = self.OPEN
                self.opened_at = self._clock()
                log.warning("circuit opened after %d consecutive failures", self.failures)
