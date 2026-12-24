"""NBA game schedule engine with global timezone support (WAT / UTC / ET).

Translates NBA.com game times and schedules into West Africa Time (WAT, UTC+1)
or any requested timezone, with support for upcoming games, date filters,
and team-specific matchups.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import pandas as pd

if TYPE_CHECKING:
    from .client import NBAClient

log = logging.getLogger("nba_toolkit")

# Timezone alias mappings
TZ_ALIASES = {
    "wat": timezone(timedelta(hours=1)),  # West Africa Time (UTC+1)
    "wast": timezone(timedelta(hours=1)),
    "utc": timezone.utc,
    "gmt": timezone.utc,
    "et": ZoneInfo("America/New_York"),  # Eastern Time
    "est": ZoneInfo("America/New_York"),
    "edt": ZoneInfo("America/New_York"),
    "ct": ZoneInfo("America/Chicago"),   # Central Time
    "pt": ZoneInfo("America/Los_Angeles"), # Pacific Time
    "bst": ZoneInfo("Europe/London"),    # British Summer Time
    "cat": timezone(timedelta(hours=2)), # Central Africa Time (UTC+2)
    "eat": timezone(timedelta(hours=3)), # East Africa Time (UTC+3)
}


def resolve_timezone(tz_name: str | None) -> tuple[timezone | ZoneInfo, str]:
    """Resolve a timezone name into a datetime tz object and clean label.

    Defaults to West Africa Time (WAT, UTC+1).
    """
    if not tz_name:
        return TZ_ALIASES["wat"], "WAT"

    key = str(tz_name).strip().lower()
    if key in TZ_ALIASES:
        return TZ_ALIASES[key], key.upper()

    try:
        zi = ZoneInfo(tz_name.strip())
        return zi, tz_name.strip()
    except Exception:
        log.warning("unrecognized timezone %r, defaulting to West Africa Time (WAT, UTC+1)", tz_name)
        return TZ_ALIASES["wat"], "WAT"


def fetch_schedule(
    client: NBAClient,
    season: str | None = None,
    team: str | int | None = None,
    upcoming_only: bool = False,
    days: int | None = None,
    tz: str = "WAT",
    raw: bool = False,
) -> pd.DataFrame:
    """Fetch NBA game schedule with start times converted to WAT (or any timezone).

    Parameters:
        client: Active NBAClient instance.
        season: NBA season (e.g. '2025/2026', '2026-27'). Defaults to current season.
        team: Optional team name, abbreviation, or ID filter (e.g. 'Lakers', 'GSW').
        upcoming_only: If True, only returns games that have not yet started.
        days: Limit to games occurring within the next N days.
        tz: Target timezone (default: 'WAT' for West Africa Time / UTC+1).
        raw: If True, returns all 195 raw schedule columns without formatting.

    Returns:
        DataFrame of scheduled games with localized start dates and times.
    """
    from .client import current_season

    target_tz, tz_label = resolve_timezone(tz)
    season_str = season or current_season()

    raw_sched = client.get("scheduleleaguev2", season=season_str).df("SeasonGames")
    if raw_sched.empty:
        return pd.DataFrame()

    if raw:
        return raw_sched

    # Parse UTC timestamps
    sched = raw_sched.copy()
    if "gameDateTimeUTC" in sched.columns:
        sched["dt_utc"] = pd.to_datetime(sched["gameDateTimeUTC"], errors="coerce", utc=True)
    elif "gameDateUTC" in sched.columns and "gameTimeUTC" in sched.columns:
        sched["dt_utc"] = pd.to_datetime(sched["gameDateUTC"] + " " + sched["gameTimeUTC"], errors="coerce", utc=True)
    else:
        log.error("scheduleleaguev2 missing UTC timestamp columns")
        return pd.DataFrame()

    # Localize to target timezone
    sched["dt_local"] = sched["dt_utc"].dt.tz_convert(target_tz)

    now_utc = datetime.now(timezone.utc)

    # 1. Upcoming filter
    if upcoming_only:
        sched = sched[sched["dt_utc"] >= now_utc]

    # 2. Days limit filter
    if days is not None and days > 0:
        cutoff_utc = now_utc + timedelta(days=days)
        sched = sched[(sched["dt_utc"] >= now_utc) & (sched["dt_utc"] <= cutoff_utc)]

    # 3. Team filter (matches either home or away team)
    if team:
        t_str = str(team).strip().lower()
        # If integer ID
        if t_str.isdigit():
            tid = int(t_str)
            sched = sched[(sched.get("homeTeam_teamId") == tid) | (sched.get("awayTeam_teamId") == tid)]
        else:
            try:
                resolved_id = client.team_id(team)
                sched = sched[(sched.get("homeTeam_teamId") == resolved_id) | (sched.get("awayTeam_teamId") == resolved_id)]
            except Exception:
                # String search in city, name, tricode
                mask = False
                for col in ("homeTeam_teamName", "homeTeam_teamCity", "homeTeam_teamTricode",
                            "awayTeam_teamName", "awayTeam_teamCity", "awayTeam_teamTricode"):
                    if col in sched.columns:
                        mask = mask | sched[col].astype(str).str.lower().str.contains(t_str)
                sched = sched[mask]

    if sched.empty:
        return pd.DataFrame()

    # Sort chronologically
    sched = sched.sort_values("dt_utc").reset_index(drop=True)

    # Format human-readable output columns
    date_col = f"date_{tz_label.lower()}"
    time_col = f"time_{tz_label.lower()}"

    sched[date_col] = sched["dt_local"].dt.strftime("%a, %b %d, %Y")
    sched[time_col] = sched["dt_local"].dt.strftime(f"%I:%M %p {tz_label}")

    home_city = sched["homeTeam_teamCity"] if "homeTeam_teamCity" in sched.columns else ""
    home_name = sched["homeTeam_teamName"] if "homeTeam_teamName" in sched.columns else ""
    away_city = sched["awayTeam_teamCity"] if "awayTeam_teamCity" in sched.columns else ""
    away_name = sched["awayTeam_teamName"] if "awayTeam_teamName" in sched.columns else ""

    sched["home_team"] = (home_city + " " + home_name).str.strip()
    sched["away_team"] = (away_city + " " + away_name).str.strip()

    home_tri = sched["homeTeam_teamTricode"] if "homeTeam_teamTricode" in sched.columns else home_name
    away_tri = sched["awayTeam_teamTricode"] if "awayTeam_teamTricode" in sched.columns else away_name
    sched["matchup"] = away_tri + " @ " + home_tri

    # Build clean output table
    cols_to_pick = [
        ("gameId", "game_id"),
        (date_col, date_col),
        (time_col, time_col),
        ("matchup", "matchup"),
        ("away_team", "away_team"),
        ("home_team", "home_team"),
        ("gameStatusText", "status"),
        ("arenaName", "arena"),
        ("arenaCity", "city"),
    ]

    out_df = pd.DataFrame()
    for src, dst in cols_to_pick:
        if src in sched.columns:
            out_df[dst] = sched[src]

    # Attach raw timestamp for programmatic sorting / filtering if needed
    out_df["timestamp_utc"] = sched["dt_utc"]

    return out_df
