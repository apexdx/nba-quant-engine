"""Smart HTTP transport that plugs into nba_api's shared session hook.

nba_api sends every request (stats + live) through ``NBAHTTP.get_session().get``.
:class:`SmartSession` implements that same ``.get()`` contract, so installing it
gives *all* endpoints - present and future - the following for free:

* per-host adaptive rate limiting with jitter and periodic breathers
* retries with exponential backoff + full jitter, honouring ``Retry-After``
* automatic transport selection: browser-TLS-impersonation (curl_cffi) vs plain
  requests, chosen by a health probe and remembered across runs
* host-health canaries that distinguish "this endpoint is dead" from
  "the host is blocking/throttling me"
* a per-host circuit breaker
* SQLite response caching with data-aware TTLs, stale-if-error and offline mode
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from urllib.parse import urlencode, urlsplit

import requests

from .cache import ResponseCache, ttl_for
from .config import Config
from .errors import (
    NBABlockedError,
    NBAEndpointUnavailable,
    NBARequestError,
    NBAUnavailableError,
    OfflineCacheMiss,
)
from .ratelimit import AdaptiveRateLimiter, CircuitBreaker

log = logging.getLogger("nba_toolkit")

try:  # optional but strongly recommended (bypasses Akamai TLS fingerprinting)
    from curl_cffi import requests as cffi_requests

    HAVE_CFFI = True
except Exception:  # pragma: no cover - depends on environment
    cffi_requests = None
    HAVE_CFFI = False


BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36"
)

# Known-good, cheap URLs used to decide whether a *host* is reachable.
CANARIES = {
    "stats.nba.com": "https://stats.nba.com/stats/commonplayerinfo?LeagueID=00&PlayerID=2544",
    "cdn.nba.com": "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json",
    "site.web.api.espn.com": "https://site.web.api.espn.com/apis/site/v2/sports/basketball/nba/injuries",
    "site.api.espn.com": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news?limit=1",
}

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504, 520, 522, 524}


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
class _TransportFailure(Exception):
    def __init__(self, kind: str, detail: str):
        self.kind = kind  # "timeout" | "connection"
        self.detail = detail
        super().__init__(f"{kind}: {detail}")


@dataclass
class _RawResponse:
    status: int
    text: str
    url: str
    headers: dict


class _Backend:
    name = "base"

    def get(self, url: str, headers: dict, timeout: tuple[float, float], proxy: str | None) -> _RawResponse:
        raise NotImplementedError

    def headers_for(self, host: str, nba_headers: dict | None) -> dict:
        raise NotImplementedError


class RequestsBackend(_Backend):
    name = "requests"

    def __init__(self):
        self._session = requests.Session()

    def headers_for(self, host: str, nba_headers: dict | None) -> dict:
        h = dict(nba_headers or {})
        h.pop("Host", None)  # requests sets it correctly itself
        h.setdefault("User-Agent", BROWSER_UA)
        if host in ("stats.nba.com", "cdn.nba.com"):
            h.setdefault("Referer", "https://www.nba.com/")
            h.setdefault("Origin", "https://www.nba.com")
        elif "football.com" in host:
            h.setdefault("Referer", "https://www.football.com/")
            h.setdefault("Origin", "https://www.football.com")
        elif "espn.com" in host:
            h.setdefault("Referer", "https://www.espn.com/")
            h.setdefault("Origin", "https://www.espn.com")
        else:
            h.setdefault("Referer", "https://www.nba.com/")
        # requests can't decode brotli unless the 'brotli' package exists.
        h["Accept-Encoding"] = "gzip, deflate"
        return h

    def get(self, url, headers, timeout, proxy):
        proxies = {"http": proxy, "https": proxy} if proxy else None
        try:
            r = self._session.get(url, headers=headers, timeout=timeout, proxies=proxies)
        except requests.Timeout as e:
            raise _TransportFailure("timeout", str(e)) from e
        except requests.RequestException as e:
            raise _TransportFailure("connection", str(e)) from e
        return _RawResponse(r.status_code, r.text, r.url, dict(r.headers))


class CurlCffiBackend(_Backend):
    def __init__(self, impersonate: str):
        if not HAVE_CFFI:
            raise RuntimeError("curl_cffi is not installed")
        self.impersonate = impersonate
        self.name = f"cffi:{impersonate}"
        self._session = cffi_requests.Session(impersonate=impersonate)

    def headers_for(self, host: str, nba_headers: dict | None) -> dict:
        # Let curl_cffi supply browser-consistent UA / sec-ch-* headers; only add
        # what NBA's backend checks. Mixing in nba_api's hard-coded Chrome UA
        # would contradict the impersonated fingerprint.
        h = {
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
        }
        if host in ("stats.nba.com", "cdn.nba.com"):
            h["Referer"] = "https://www.nba.com/"
            h["Origin"] = "https://www.nba.com"
        elif "football.com" in host:
            h["Referer"] = "https://www.football.com/"
            h["Origin"] = "https://www.football.com"
        elif "espn.com" in host:
            h["Referer"] = "https://www.espn.com/"
            h["Origin"] = "https://www.espn.com"
        else:
            h["Referer"] = "https://www.nba.com/"
        return h

    def get(self, url, headers, timeout, proxy):
        try:
            r = self._session.get(url, headers=headers, timeout=timeout, proxy=proxy)
        except Exception as e:  # curl_cffi raises CurlError subclasses
            name = type(e).__name__.lower()
            kind = "timeout" if "timeout" in name or "timed out" in str(e).lower() else "connection"
            raise _TransportFailure(kind, f"{type(e).__name__}: {e}") from e
        return _RawResponse(r.status_code, r.text, str(r.url), dict(r.headers))


def make_backend(spec: str) -> _Backend | None:
    if spec == "requests":
        return RequestsBackend()
    if spec.startswith("cffi:"):
        if not HAVE_CFFI:
            return None
        return CurlCffiBackend(spec.split(":", 1)[1])
    raise ValueError(f"unknown backend spec {spec!r}")


# --------------------------------------------------------------------------
# Response object handed back to nba_api (it only reads .url/.status_code/.text)
# --------------------------------------------------------------------------
class NBAResponseShim:
    def __init__(self, url: str, status_code: int, text: str, from_cache: bool = False, stale: bool = False):
        self.url = url
        self.status_code = status_code
        self.text = text
        self.from_cache = from_cache
        self.stale = stale

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise NBARequestError(self.status_code, self.url, self.text)


@dataclass
class TransportMetrics:
    network_requests: int = 0
    cache_hits: int = 0
    stale_served: int = 0
    retries: int = 0
    failures: int = 0
    backend_switches: int = 0
    probes: int = 0
    rate_limit_wait_s: float = 0.0
    backoff_wait_s: float = 0.0
    last_request: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["rate_limit_wait_s"] = round(d["rate_limit_wait_s"], 2)
        d["backoff_wait_s"] = round(d["backoff_wait_s"], 2)
        return d


class _HostState:
    def __init__(self, host: str, cfg: Config):
        self.host = host
        self.limiter = AdaptiveRateLimiter(cfg.policy_for(host), cfg.pause_every, cfg.pause_seconds)
        self.breaker = CircuitBreaker(cfg.breaker_threshold, cfg.breaker_cooldown, cfg.breaker_mode)
        specs = cfg.backends.get(host) or ["cffi:chrome", "requests"]
        self.specs = [s for s in specs if s == "requests" or HAVE_CFFI]
        self._backends: dict[str, _Backend] = {}
        self.active: str | None = None
        self.lock = threading.RLock()

    def backend(self, spec: str) -> _Backend:
        if spec not in self._backends:
            b = make_backend(spec)
            if b is None:
                raise RuntimeError(f"backend {spec} unavailable")
            self._backends[spec] = b
        return self._backends[spec]


def build_url(url: str, params) -> str:
    """Normalise params exactly like requests would (drop None, keep '' values)."""
    if not params:
        return url
    items = params.items() if isinstance(params, dict) else params
    clean = [(k, "" if v is None else str(v)) for k, v in items]
    return f"{url}?{urlencode(clean)}"


def _looks_like_json(text: str) -> bool:
    t = text.lstrip()
    return bool(t) and t[0] in "{[" and text.rstrip()[-1:] in "}]"


# --------------------------------------------------------------------------
# The session
# --------------------------------------------------------------------------
class SmartSession:
    """Drop-in replacement for the requests.Session nba_api uses internally."""

    def __init__(self, config: Config | None = None, cache: ResponseCache | None = None):
        self.config = config or Config()
        self.config.validate()
        self.cache = cache if cache is not None else (
            None if self.config.cache_mode == "off" else ResponseCache(self.config.cache_dir)
        )
        self.metrics = TransportMetrics()
        self._hosts: dict[str, _HostState] = {}
        self._hosts_lock = threading.Lock()
        self._metrics_lock = threading.Lock()

    # nba_api compatibility ------------------------------------------------
    def get(self, url, params=None, headers=None, proxies=None, timeout=None, **_ignored):
        full_url = build_url(url, params)
        return self.fetch(full_url, nba_headers=headers)

    def close(self) -> None:
        if self.cache:
            self.cache.close()

    # public ------------------------------------------------------------------
    def fetch(self, full_url: str, nba_headers: dict | None = None) -> NBAResponseShim:
        cfg = self.config
        key = hashlib.sha256(full_url.encode()).hexdigest()
        entry = self.cache.get(key) if self.cache and cfg.cache_mode in ("default", "offline") else None
        if entry and (entry.fresh or cfg.cache_mode == "offline"):
            self._bump(cache_hits=1)
            self.metrics.last_request = {"url": full_url, "source": "cache", "age_s": round(entry.age, 1)}
            return NBAResponseShim(entry.url, entry.status, entry.body, from_cache=True)
        if cfg.cache_mode == "offline":
            raise OfflineCacheMiss(f"not cached: {full_url}")

        if entry is None and self.cache and cfg.stale_if_error:
            entry = self.cache.get(key)  # (refresh mode) keep a stale copy as a safety net
        try:
            raw = self._fetch_network(full_url, nba_headers)
        except NBAUnavailableError as e:
            if entry is not None and cfg.stale_if_error:
                log.warning("serving STALE cache (%.0fs old) after error: %s", entry.age, e)
                self._bump(stale_served=1)
                self.metrics.last_request = {"url": full_url, "source": "cache", "stale": True, "age_s": round(entry.age, 1)}
                return NBAResponseShim(entry.url, entry.status, entry.body, from_cache=True, stale=True)
            raise

        if self.cache and cfg.cache_mode in ("default", "refresh"):
            self.cache.set(key, full_url, raw.status, raw.text, ttl_for(full_url))
        return NBAResponseShim(full_url, raw.status, raw.text)

    def host_status(self) -> dict:
        return {
            h: {
                "backend": s.active,
                "interval_s": round(s.limiter.current_interval, 2),
                "breaker": s.breaker.state,
            }
            for h, s in self._hosts.items()
        }

    # internals -----------------------------------------------------------
    def _bump(self, **kw) -> None:
        with self._metrics_lock:
            for k, v in kw.items():
                setattr(self.metrics, k, getattr(self.metrics, k) + v)

    def _host(self, host: str) -> _HostState:
        with self._hosts_lock:
            if host not in self._hosts:
                self._hosts[host] = _HostState(host, self.config)
            return self._hosts[host]

    def _proxy(self) -> str | None:
        return random.choice(self.config.proxies) if self.config.proxies else None

    def _send(self, state: _HostState, spec: str, url: str, nba_headers, timeout) -> _RawResponse:
        waited = state.limiter.acquire()
        self._bump(network_requests=1, rate_limit_wait_s=waited)
        backend = state.backend(spec)
        return backend.get(url, backend.headers_for(state.host, nba_headers), timeout, self._proxy())

    def _probe(self, state: _HostState, spec: str) -> bool:
        """Is the host reachable through ``spec``? Uses the host's canary URL."""
        canary = CANARIES.get(state.host)
        if not canary:
            return True  # unknown host: can't tell, assume yes
        self._bump(probes=1)
        try:
            r = self._send(state, spec, canary, None, (5.0, 12.0))
        except _TransportFailure as e:
            log.debug("probe %s via %s failed: %s", state.host, spec, e)
            return False
        ok = r.status == 200 and _looks_like_json(r.text)
        log.debug("probe %s via %s -> %s", state.host, spec, r.status)
        return ok

    def _remember(self, state: _HostState, spec: str) -> None:
        state.active = spec
        if self.cache:
            self.cache.meta_set(f"backend:{state.host}", json.dumps({"spec": spec, "ts": time.time()}))

    def _ensure_backend(self, state: _HostState) -> None:
        with state.lock:
            if state.active:
                return
            if self.cache:
                saved = self.cache.meta_get(f"backend:{state.host}")
                if saved:
                    data = json.loads(saved)
                    fresh = time.time() - data["ts"] < self.config.backend_revalidate_after
                    if fresh and data["spec"] in state.specs:
                        state.active = data["spec"]
                        return
            if state.host not in CANARIES:
                state.active = state.specs[0]
                return
            for spec in state.specs:
                if self._probe(state, spec):
                    log.info("transport for %s: %s", state.host, spec)
                    self._remember(state, spec)
                    return
            state.active = state.specs[0]
            log.warning("no transport passed the %s health probe; trying %s anyway", state.host, state.active)

    def _switch_backend(self, state: _HostState) -> bool:
        with state.lock:
            current = state.active
            for spec in state.specs:
                if spec != current and self._probe(state, spec):
                    log.warning("switching %s transport %s -> %s", state.host, current, spec)
                    self._remember(state, spec)
                    self._bump(backend_switches=1)
                    return True
            return False

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        cfg = self.config
        delay = random.uniform(cfg.backoff_base / 2, min(cfg.backoff_cap, cfg.backoff_base * 2 ** attempt))
        if retry_after:
            delay = max(delay, retry_after)
        return delay

    def _fetch_network(self, url: str, nba_headers) -> _RawResponse:
        cfg = self.config
        host = urlsplit(url).hostname or ""
        state = self._host(host)
        self._ensure_backend(state)
        timeout = (cfg.connect_timeout, cfg.read_timeout)
        last_problem = "unknown error"
        transport_strikes = 0  # consecutive timeouts/connection/403 for THIS url

        for attempt in range(cfg.max_retries + 1):
            state.breaker.before_request()
            spec = state.active
            t0 = time.monotonic()
            retry_after = None
            try:
                raw = self._send(state, spec, url, nba_headers, timeout)
            except _TransportFailure as e:
                kind, last_problem = e.kind, f"{spec} {e.kind}: {e.detail[:160]}"
                transport_strikes += 1
            else:
                elapsed = time.monotonic() - t0
                self.metrics.last_request = {"url": url, "source": spec, "status": raw.status, "elapsed_s": round(elapsed, 2)}
                if raw.status == 200 and _looks_like_json(raw.text):
                    state.limiter.on_success()
                    state.breaker.record_success()
                    return raw
                if raw.status == 200:
                    kind, last_problem = "invalid", f"200 but non-JSON body ({len(raw.text)} bytes)"
                elif raw.status in RETRYABLE_STATUS:
                    kind, last_problem = "throttle" if raw.status == 429 else "server", f"HTTP {raw.status}"
                    ra = raw.headers.get("Retry-After") or raw.headers.get("retry-after")
                    if ra and str(ra).isdigit():
                        retry_after = float(ra)
                elif raw.status == 403:
                    kind, last_problem = "blocked", "HTTP 403 (blocked)"
                    transport_strikes += 1
                else:
                    # 400 bad parameters, 404 game not available yet, etc. -> caller's problem
                    state.breaker.record_success()  # the host itself is fine
                    raise NBARequestError(raw.status, url, raw.text)

            # ---- a retryable problem happened ----------------------------
            self._bump(retries=1)
            state.limiter.on_throttle()
            log.info("attempt %d/%d failed for %s: %s", attempt + 1, cfg.max_retries + 1, url, last_problem)

            if transport_strikes >= 2 and kind in ("timeout", "connection", "blocked"):
                # Is it the endpoint, or are we being blocked at host level?
                if self._probe(state, spec):
                    if kind == "timeout" and transport_strikes >= 3:
                        raise NBAEndpointUnavailable(
                            f"{url} never responded but {host} is healthy - this endpoint/params "
                            f"combination is probably retired or invalid ({last_problem})"
                        )
                elif self._switch_backend(state):
                    transport_strikes = 0
                    continue  # retry immediately on the new transport
                else:
                    state.breaker.record_failure()

            if attempt < cfg.max_retries:
                delay = self._backoff(attempt, retry_after)
                state.limiter.delay(delay)
                self._bump(backoff_wait_s=delay)

        self._bump(failures=1)
        state.breaker.record_failure()
        msg = f"gave up on {url} after {cfg.max_retries + 1} attempts: {last_problem}"
        if transport_strikes and not any(self._probe(state, s) for s in state.specs[:1]):
            raise NBABlockedError(msg + f" - {host} unreachable from this network (VPN/datacenter IP?)")
        raise NBAUnavailableError(msg)
