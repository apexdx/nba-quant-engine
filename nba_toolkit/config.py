"""Configuration for nba_toolkit.

Every knob that controls networking, rate limiting, retries and caching lives
here so it can be tuned in one place (or via environment variables).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class HostPolicy:
    """Pacing policy for a single host.

    min_interval: baseline seconds between two requests to the host.
    jitter:       random extra seconds added to every gap (looks less bot-like).
    max_interval: ceiling the adaptive limiter may back off to under pressure.
    """

    min_interval: float
    jitter: float
    max_interval: float = 20.0


def _default_host_policies() -> dict[str, HostPolicy]:
    return {
        # stats.nba.com is the strict one: ~1 req / 0.7-1.2s is sustainable.
        "stats.nba.com": HostPolicy(min_interval=0.7, jitter=0.5, max_interval=20.0),
        # cdn.nba.com (live data) is a static CDN and far more tolerant.
        "cdn.nba.com": HostPolicy(min_interval=0.25, jitter=0.15, max_interval=10.0),
        # espn.com news and injuries feeds
        "site.web.api.espn.com": HostPolicy(min_interval=0.2, jitter=0.1, max_interval=5.0),
        "site.api.espn.com": HostPolicy(min_interval=0.2, jitter=0.1, max_interval=5.0),
        # football.com live NBA odds feed
        "www.football.com": HostPolicy(min_interval=0.5, jitter=0.2, max_interval=5.0),
    }


# Ordered transport backends to try per host. "cffi:<browser>" = curl_cffi with
# a real browser TLS fingerprint, "requests" = plain python-requests.
# The first backend that passes a health probe is chosen and remembered.
def _default_backends() -> dict[str, list[str]]:
    return {
        "stats.nba.com": ["cffi:chrome", "cffi:safari", "cffi:firefox", "requests"],
        "cdn.nba.com": ["cffi:chrome", "cffi:safari", "cffi:firefox", "requests"],
        "site.web.api.espn.com": ["requests", "cffi:chrome"],
        "site.api.espn.com": ["requests", "cffi:chrome"],
        "www.football.com": ["cffi:chrome", "requests"],
    }


@dataclass
class Config:
    # ---- caching ---------------------------------------------------------
    cache_dir: Path = Path(".nba_cache")
    # default : serve fresh cache entries, otherwise hit the network
    # refresh : always hit the network, but still write the cache
    # off     : never read or write the cache
    # offline : only serve from cache (even expired); never touch the network
    cache_mode: str = "default"
    # If the network fails after all retries, serve an expired cached copy.
    stale_if_error: bool = True

    # ---- timeouts --------------------------------------------------------
    connect_timeout: float = 10.0
    read_timeout: float = 30.0

    # ---- retries ---------------------------------------------------------
    max_retries: int = 4  # retries after the first attempt
    backoff_base: float = 2.0  # seconds; grows exponentially with full jitter
    backoff_cap: float = 60.0

    # ---- pacing ----------------------------------------------------------
    host_policies: dict[str, HostPolicy] = field(default_factory=_default_host_policies)
    default_policy: HostPolicy = field(default_factory=lambda: HostPolicy(0.5, 0.3))
    # Take a longer breather every N network requests to one host (0 = never).
    pause_every: int = 150
    pause_seconds: float = 12.0

    # ---- circuit breaker -------------------------------------------------
    breaker_threshold: int = 3  # consecutive hard failures before opening
    breaker_cooldown: float = 90.0  # seconds to stay open
    breaker_mode: str = "wait"  # "wait" = sleep out the cooldown, "fail" = raise

    # ---- transport -------------------------------------------------------
    backends: dict[str, list[str]] = field(default_factory=_default_backends)
    # Re-validate the remembered backend for a host after this many seconds.
    backend_revalidate_after: float = 24 * 3600
    # Optional proxy URLs ("http://user:pass@host:port"); one is picked per request.
    proxies: list[str] = field(default_factory=list)

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        """Build a Config, letting NBA_TOOLKIT_* env vars override defaults."""
        cfg = cls(**overrides)
        env = os.environ
        if "NBA_TOOLKIT_CACHE_DIR" in env:
            cfg.cache_dir = Path(env["NBA_TOOLKIT_CACHE_DIR"])
        if "NBA_TOOLKIT_CACHE_MODE" in env:
            cfg.cache_mode = env["NBA_TOOLKIT_CACHE_MODE"]
        if "NBA_TOOLKIT_PROXIES" in env:
            cfg.proxies = [p.strip() for p in env["NBA_TOOLKIT_PROXIES"].split(",") if p.strip()]
        if "NBA_TOOLKIT_MAX_RETRIES" in env:
            cfg.max_retries = int(env["NBA_TOOLKIT_MAX_RETRIES"])
        if "NBA_TOOLKIT_STATS_INTERVAL" in env:
            cfg.host_policies["stats.nba.com"].min_interval = float(env["NBA_TOOLKIT_STATS_INTERVAL"])
        return cfg

    def policy_for(self, host: str) -> HostPolicy:
        return self.host_policies.get(host, self.default_policy)

    def validate(self) -> None:
        if self.cache_mode not in {"default", "refresh", "off", "offline"}:
            raise ValueError(f"cache_mode must be default/refresh/off/offline, got {self.cache_mode!r}")
        if self.breaker_mode not in {"wait", "fail"}:
            raise ValueError(f"breaker_mode must be wait/fail, got {self.breaker_mode!r}")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
