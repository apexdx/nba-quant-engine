"""Live NBA Injury Reports and Team News feeds.

Provides structured access to real-time injury tracking and breaking team news
across all 30 NBA teams, with automatic caching and rate-limited transport.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata

import pandas as pd
from nba_api.stats.static import teams as _static_teams

from .transport import SmartSession

log = logging.getLogger("nba_toolkit")

INJURIES_URL = "https://site.web.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
NEWS_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news"

ESPN_TO_NBA_ABBR: dict[str, str] = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
}

ESPN_ID_TO_NBA_ABBR: dict[str, str] = {
    "1": "ATL", "2": "BOS", "17": "BKN", "30": "CHA", "4": "CHI", "5": "CLE",
    "6": "DAL", "7": "DEN", "8": "DET", "9": "GSW", "10": "HOU", "11": "IND",
    "12": "LAC", "13": "LAL", "29": "MEM", "14": "MIA", "15": "MIL", "16": "MIN",
    "3": "NOP", "18": "NYK", "25": "OKC", "19": "ORL", "20": "PHI", "21": "PHX",
    "22": "POR", "23": "SAC", "24": "SAS", "28": "TOR", "26": "UTA", "27": "WAS",
}

_PLAYER_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def _norm(s: str | None) -> str:
    if not s:
        return ""
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


def _norm_player(s: str | None) -> str:
    """Normalize player names across ESPN and NBA stats feeds (diacritics, punctuation, suffixes)."""
    cleaned = _norm(s).replace("-", " ")
    cleaned = re.sub(r"[.\"',]", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = cleaned.split()
    if len(tokens) >= 3 and len(tokens[0]) == 1 and len(tokens[1]) == 1:
        tokens = [tokens[0] + tokens[1], *tokens[2:]]
    while len(tokens) >= 2 and tokens[-1] in _PLAYER_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def _resolve_team_tokens(team_query: str | int | None) -> set[str]:
    """Given 'Lakers', 'LAL', 'LA Clippers', 1610612747, returns a set of normalized tokens to match."""
    if team_query is None:
        return set()
    from .client import TEAM_NAME_ALIASES, _norm_team_key

    q = _norm(str(team_query))
    if not q:
        return set()
    alias_tri = TEAM_NAME_ALIASES.get(_norm_team_key(str(team_query)))
    tokens = {q}
    if alias_tri:
        tokens.add(_norm(alias_tri))
    for t in _static_teams.get_teams():
        fields = [str(t["id"]), t["abbreviation"], t["full_name"], t["nickname"], t["city"]]
        norm_fields = [_norm(f) for f in fields]
        if (
            (alias_tri and t["abbreviation"] == alias_tri)
            or q in norm_fields
            or any(q in nf for nf in norm_fields if len(q) >= 4)
        ):
            tokens.update(norm_fields)
            break
    return tokens


def fetch_injuries(session: SmartSession, team: str | int | None = None) -> pd.DataFrame:
    """Fetch the real-time NBA injury report across all 30 teams (or for a specific team).

    Returns a DataFrame with columns:
        team, team_abbreviation, player, position, jersey, status,
        detail, injury_type, side, return_date, date_reported, comment
    """
    res = session.fetch(INJURIES_URL)
    data = json.loads(res.text)

    team_tokens = _resolve_team_tokens(team)
    rows = []

    for team_entry in data.get("injuries", []):
        t_name = team_entry.get("displayName", "")
        t_id = str(team_entry.get("id", ""))
        # Find abbreviation via athlete info, team abbreviation, ESPN ID map, or team name
        t_abbr = ""
        injuries_list = team_entry.get("injuries", [])
        if injuries_list:
            raw_abbr = injuries_list[0].get("athlete", {}).get("team", {}).get("abbreviation", "")
            t_abbr = ESPN_TO_NBA_ABBR.get(raw_abbr, raw_abbr)
        if not t_abbr:
            raw_entry_abbr = str(team_entry.get("abbreviation", "") or "").upper()
            if raw_entry_abbr:
                t_abbr = ESPN_TO_NBA_ABBR.get(raw_entry_abbr, raw_entry_abbr)
        if not t_abbr and t_id in ESPN_ID_TO_NBA_ABBR:
            t_abbr = ESPN_ID_TO_NBA_ABBR[t_id]
        if not t_abbr and t_name:
            t_name_norm = _norm(t_name)
            for st_team in _static_teams.get_teams():
                if _norm(st_team["full_name"]) == t_name_norm or (t_name_norm == "la clippers" and st_team["abbreviation"] == "LAC"):
                    t_abbr = st_team["abbreviation"]
                    break

        # Check if team matches filter
        if team_tokens:
            matches_team = any(tok in _norm(t_name) or tok == _norm(t_abbr) or tok == t_id for tok in team_tokens)
            if not matches_team:
                continue

        for inj in injuries_list:
            athlete = inj.get("athlete", {})
            details = inj.get("details", {})
            pos = athlete.get("position", {})
            pos_abbr = pos.get("abbreviation", "") if isinstance(pos, dict) else str(pos)

            rows.append({
                "team": t_name,
                "team_abbreviation": t_abbr,
                "player": athlete.get("displayName", ""),
                "player_id": athlete.get("id", ""),
                "position": pos_abbr,
                "jersey": athlete.get("jersey", ""),
                "status": inj.get("status", "Unknown"),
                "detail": details.get("detail", "N/A"),
                "injury_type": details.get("type", "N/A"),
                "side": details.get("side", ""),
                "return_date": details.get("returnDate", "TBD"),
                "date_reported": inj.get("date", ""),
                "comment": inj.get("shortComment", ""),
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["team", "player"])
    return df


def fetch_news(session: SmartSession, team: str | int | None = None, limit: int = 15) -> pd.DataFrame:
    """Fetch latest NBA news headlines and articles (league-wide or team-specific).

    Returns a DataFrame with columns:
        headline, description, published, byline, categories, link
    """
    req_limit = max(limit * 3, 40) if team else max(limit, 10)
    url = f"{NEWS_URL}?limit={req_limit}"
    res = session.fetch(url)
    data = json.loads(res.text)

    team_tokens = _resolve_team_tokens(team)
    rows = []

    for a in data.get("articles", []):
        cats = []
        for c in a.get("categories", []):
            desc = c.get("description") or c.get("team", {}).get("description")
            if desc:
                cats.append(desc)

        headline = a.get("headline", "")
        description = a.get("description", "")
        full_text = f"{headline} {description} {' '.join(cats)}"

        if team_tokens:
            norm_text = _norm(full_text)
            matches = any(tok in norm_text for tok in team_tokens if len(tok) >= 3)
            if not matches:
                continue

        rows.append({
            "headline": headline,
            "description": description,
            "published": a.get("published", ""),
            "byline": a.get("byline", ""),
            "categories": ", ".join(cats),
            "link": a.get("links", {}).get("web", {}).get("href", ""),
        })

        if len(rows) >= limit:
            break

    return pd.DataFrame(rows)
