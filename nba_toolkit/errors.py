"""Exception hierarchy for nba_toolkit."""

from __future__ import annotations


class NBAToolkitError(Exception):
    """Base class for every error raised by nba_toolkit."""


class NBARequestError(NBAToolkitError):
    """The server answered, but with a non-retryable error (e.g. HTTP 400 bad params)."""

    def __init__(self, status: int | None, url: str, body: str = ""):
        self.status = status
        self.url = url
        self.body = body
        snippet = (body or "").strip().replace("\n", " ")[:300]
        super().__init__(f"HTTP {status} for {url}" + (f" -> {snippet}" if snippet else ""))


class NBAUnavailableError(NBAToolkitError):
    """Retries exhausted: timeouts, throttling, 5xx or blocking persisted."""


class NBAEndpointUnavailable(NBAUnavailableError):
    """The host is healthy but this specific endpoint/parameter combo never responds.

    stats.nba.com silently hangs on some retired endpoints instead of returning
    an error; this is raised so one dead endpoint doesn't trip the circuit breaker.
    """


class NBABlockedError(NBAUnavailableError):
    """No transport backend can reach the host (IP/TLS-fingerprint block)."""


class CircuitOpenError(NBAUnavailableError):
    """The circuit breaker is open and Config.breaker_mode == 'fail'."""


class OfflineCacheMiss(NBAToolkitError):
    """cache_mode='offline' and the response is not in the cache."""
