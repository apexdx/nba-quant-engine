"""SQLite-backed response cache with smart, data-aware TTLs."""

from __future__ import annotations

import datetime as dt
import re
import sqlite3
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

FOREVER = None  # sentinel TTL meaning "never expires"

MINUTE = 60
HOUR = 3600
DAY = 86400

# Endpoints whose payload is effectively reference data.
_SLOW_CHANGING = {
    "commonallplayers", "commonteamyears", "franchisehistory", "franchiseleaders",
    "franchiseplayers", "drafthistory", "teamdetails", "teamhistoricalleaders",
    "alltimeleadersgrids", "playerawards", "playercareerbycollege",
    "playercareerbycollegerollup", "teamyearbyyearstats", "playerindex",
    "commonplayerinfo", "draftcombinestats", "draftcombinedrillresults",
    "draftcombinenonstationaryshooting", "draftcombineplayeranthro",
    "draftcombinespotshooting", "draftboard",
}


def current_season_start_year(today: dt.date | None = None) -> int:
    """NBA seasons start in October: Oct 2026 -> 2026 (i.e. the 2026-27 season)."""
    today = today or dt.date.today()
    return today.year if today.month >= 10 else today.year - 1


def _season_start_years(params: dict[str, str]) -> list[int]:
    years: list[int] = []
    for key, value in params.items():
        if not value:
            continue
        k = key.lower()
        if "season" in k and "type" not in k and "segment" not in k:
            if re.fullmatch(r"\d{4}-\d{2}", value):
                years.append(int(value[:4]))
            elif re.fullmatch(r"\d{5}", value):  # SeasonID like 22025
                years.append(int(value[1:]))
            elif re.fullmatch(r"\d{4}", value):
                years.append(int(value))
        elif k in ("gameid", "game_id") and re.fullmatch(r"\d{10}", value):
            yy = int(value[3:5])  # 0022500123 -> 25 -> 2025-26
            years.append(2000 + yy if yy < 90 else 1900 + yy)
    return years


def ttl_for(url: str, today: dt.date | None = None) -> float | None:
    """Pick a cache lifetime (seconds, or None=forever) based on what the URL asks for.

    * live CDN data: seconds (it changes every possession)
    * anything pinned to a *completed* season (Season/SeasonID/GameID): 30 days
    * reference data (franchise history, draft, awards...): 1 day
    * current-season aggregates: 1 hour
    """
    parts = urlsplit(url)
    host = parts.hostname or ""
    path = parts.path.lower()
    if host == "cdn.nba.com":
        if "scoreboard" in path:
            return 15
        if "odds" in path:
            return MINUTE
        return 20  # boxscore / playbyplay
    if "espn.com" in host:
        return 15 * MINUTE  # 15 minutes for live injuries / breaking news feeds
    if "football.com" in host:
        return MINUTE  # 60 seconds TTL for live sportsbook odds

    endpoint = path.rstrip("/").rsplit("/", 1)[-1]
    params = dict(parse_qsl(parts.query, keep_blank_values=True))
    years = _season_start_years(params)
    current = current_season_start_year(today)
    if years and all(y < current for y in years):
        return 30 * DAY
    if endpoint in _SLOW_CHANGING:
        return DAY
    if any(k.lower() == "gameid" for k in params):
        return 10 * MINUTE  # current-season game: may still be in progress/corrected
    return HOUR


@dataclass
class CacheEntry:
    url: str
    status: int
    body: str
    created: float
    expires: float | None

    @property
    def fresh(self) -> bool:
        return self.expires is None or time.time() < self.expires

    @property
    def age(self) -> float:
        return time.time() - self.created


class ResponseCache:
    """Small thread-safe SQLite cache. Bodies are zlib-compressed."""

    def __init__(self, directory: Path | str):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "cache.sqlite"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS responses ("
                " key TEXT PRIMARY KEY, url TEXT, status INTEGER, body BLOB,"
                " created REAL, expires REAL)"
            )
            self._conn.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
            self._conn.commit()

    # -- responses ---------------------------------------------------------
    def get(self, key: str) -> CacheEntry | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT url, status, body, created, expires FROM responses WHERE key=?", (key,)
            ).fetchone()
        if not row:
            return None
        url, status, body, created, expires = row
        return CacheEntry(url, status, zlib.decompress(body).decode("utf-8"), created, expires)

    def set(self, key: str, url: str, status: int, body: str, ttl: float | None) -> None:
        now = time.time()
        expires = None if ttl is FOREVER else now + ttl
        blob = zlib.compress(body.encode("utf-8"), 6)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses VALUES (?,?,?,?,?,?)",
                (key, url, status, blob, now, expires),
            )
            self._conn.commit()

    def delete(self, key: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM responses WHERE key=?", (key,))
            self._conn.commit()

    def clear(self) -> int:
        with self._lock:
            n = self._conn.execute("DELETE FROM responses").rowcount
            self._conn.commit()
        return n

    def purge_expired(self) -> int:
        with self._lock:
            n = self._conn.execute(
                "DELETE FROM responses WHERE expires IS NOT NULL AND expires < ?", (time.time(),)
            ).rowcount
            self._conn.commit()
        return n

    def stats(self) -> dict:
        with self._lock:
            total, size = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(body)),0) FROM responses"
            ).fetchone()
            expired = self._conn.execute(
                "SELECT COUNT(*) FROM responses WHERE expires IS NOT NULL AND expires < ?", (time.time(),)
            ).fetchone()[0]
        return {"entries": total, "expired": expired, "compressed_mb": round(size / 1e6, 2), "path": str(self.path)}

    # -- small key/value store (remembered transport backends etc.) --------
    def meta_get(self, k: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def meta_set(self, k: str, v: str) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, v))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
