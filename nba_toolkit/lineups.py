"""NBA Lineups, Projected Starters, and Depth Charts.

Provides intelligent resolution of starting lineups:
- When official lineups are submitted (~30-45 mins before tip-off), serves confirmed starters.
- When official lineups are not yet available, automatically projects the starting 5
  from the team's depth chart, cross-referenced with real-time injury reports (auto-promoting
  backups when starters are ruled Out).
- In-game: exposes the active on-court 5-man units currently on the floor.
"""

from __future__ import annotations

import json
import logging
import unicodedata

import pandas as pd
from nba_api.stats.static import teams as _static_teams

from .feed import _norm_player, fetch_injuries
from .transport import SmartSession

log = logging.getLogger("nba_toolkit")

# 1-to-1 mapping from official NBA abbreviation to ESPN Team ID
NBA_TO_ESPN_TEAM_ID: dict[str, str] = {
    "ATL": "1",
    "BOS": "2",
    "BKN": "17",
    "CHA": "30",
    "CHI": "4",
    "CLE": "5",
    "DAL": "6",
    "DEN": "7",
    "DET": "8",
    "GSW": "9",
    "HOU": "10",
    "IND": "11",
    "LAC": "12",
    "LAL": "13",
    "MEM": "29",
    "MIA": "14",
    "MIL": "15",
    "MIN": "16",
    "NOP": "3",
    "NYK": "18",
    "OKC": "25",
    "ORL": "19",
    "PHI": "20",
    "PHX": "21",
    "POR": "22",
    "SAC": "23",
    "SAS": "24",
    "TOR": "28",
    "UTA": "26",
    "WAS": "27",
}

POSITION_ORDER = ["PG", "SG", "SF", "PF", "C"]
POSITION_NAMES = {
    "PG": "Point Guard",
    "SG": "Shooting Guard",
    "SF": "Small Forward",
    "PF": "Power Forward",
    "C": "Center",
}


def _norm(s: str | None) -> str:
    if not s:
        return ""
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


def resolve_espn_team(team_query: str | int) -> tuple[str, str, str, int]:
    """Resolve team name, nickname, city, abbreviation, or ID to (espn_id, nba_abbr, full_name, team_id)."""
    from .client import TEAM_NAME_ALIASES, _norm_team_key

    q = _norm(str(team_query))
    if not q:
        raise ValueError(f"Could not resolve NBA team from query: {team_query!r}")
    alias_tri = TEAM_NAME_ALIASES.get(_norm_team_key(str(team_query)))
    for t in _static_teams.get_teams():
        abbr = t["abbreviation"]
        full_name = t["full_name"]
        nickname = t["nickname"]
        city = t["city"]
        t_id = t["id"]
        tokens = {_norm(abbr), _norm(full_name), _norm(nickname), _norm(city), str(t_id)}
        if (alias_tri and abbr == alias_tri) or q in tokens or (len(q) >= 4 and any(q in tok for tok in tokens)):
            espn_id = NBA_TO_ESPN_TEAM_ID.get(abbr, "")
            return espn_id, abbr, full_name, t_id

    # If query is already an ESPN ID (1-30)
    if str(team_query).isdigit() and 1 <= int(team_query) <= 30:
        for abbr, eid in NBA_TO_ESPN_TEAM_ID.items():
            if eid == str(team_query):
                for t in _static_teams.get_teams():
                    if t["abbreviation"] == abbr:
                        return eid, abbr, t["full_name"], t["id"]

    raise ValueError(f"Could not resolve NBA team from query: {team_query!r}")


def fetch_depth_chart(session: SmartSession, team: str | int) -> pd.DataFrame:
    """Fetch the full positional depth chart for a team, cross-referenced with live injuries.

    Returns DataFrame with columns:
        team, team_abbreviation, position, position_name, depth_rank,
        player, player_id, injury_status, injury_detail, injury_return_date
    """
    espn_id, nba_abbr, full_name, _ = resolve_espn_team(team)
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{espn_id}/depthcharts"
    res = session.fetch(url)
    data = json.loads(res.text)

    # Get live injuries for this team to cross-reference
    injuries_df = fetch_injuries(session, team=nba_abbr)
    inj_lookup: dict[str, dict[str, str]] = {}
    if not injuries_df.empty:
        for _, row in injuries_df.iterrows():
            inj_lookup[_norm_player(row["player"])] = {
                "status": row.get("status", ""),
                "detail": row.get("detail", ""),
                "return_date": row.get("return_date", ""),
            }

    dc_list = data.get("depthchart", [])
    if not dc_list:
        return pd.DataFrame()

    dc = dc_list[0]
    positions_data = dc.get("positions", {})

    rows = []
    for pos_key in ["pg", "sg", "sf", "pf", "c"]:
        pos_upper = pos_key.upper()
        pos_obj = positions_data.get(pos_key, {})
        athletes = pos_obj.get("athletes", [])

        for rank, athlete in enumerate(athletes, start=1):
            p_name = athlete.get("displayName", "")
            p_id = athlete.get("id", "")
            norm_name = _norm_player(p_name)

            inj_info = inj_lookup.get(norm_name, {})
            inj_status = inj_info.get("status", "Healthy")
            inj_detail = inj_info.get("detail", "")
            inj_ret = inj_info.get("return_date", "")

            rows.append({
                "team": full_name,
                "team_abbreviation": nba_abbr,
                "position": pos_upper,
                "position_name": POSITION_NAMES.get(pos_upper, pos_upper),
                "depth_rank": rank,
                "player": p_name,
                "player_id": p_id,
                "injury_status": inj_status,
                "injury_detail": inj_detail,
                "injury_return_date": inj_ret,
            })

    df = pd.DataFrame(rows)
    return df


def fetch_lineups(
    session: SmartSession,
    team: str | int | None = None,
    game_id: str | None = None,
    include_minutes: bool = True,
) -> pd.DataFrame:
    """Intelligently fetch starting lineups:
    1. Returns 'Confirmed' starters if the game has started or official lineups are posted.
    2. Automatically falls back to 'Projected' starters from team depth charts if official
       lineups are not yet submitted, promoting backups if starters are ruled Out.
    3. Seamlessly calculates and attaches reliable projected minutes for all starters.

    Parameters:
        session: Active SmartSession.
        team: Optional team name, nickname, or abbreviation (e.g. 'Lakers', 'GSW').
        game_id: Optional 10-digit NBA game ID (e.g. '0022600099').
        include_minutes: If True, attaches reliable projected minutes, starter baseline, and recent form.

    Returns:
        pd.DataFrame with columns:
            game_id, game_desc, team, team_name, position, player, player_id,
            status ('Confirmed' or 'Projected'), depth_rank, injury_status, notes,
            projected_min, starter_mpg, last10_mpg, season_mpg, min_confidence
    """
    # ------------------------------------------------------------------
    # Step 1: Check live scoreboard for an active or scheduled game
    # ------------------------------------------------------------------
    target_abbr = None
    if team is not None:
        _, target_abbr, _, _ = resolve_espn_team(team)

    games = []
    try:
        sb_url = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
        sb_res = session.fetch(sb_url)
        sb_data = json.loads(sb_res.text)
        games = sb_data.get("scoreboard", {}).get("games", [])
    except Exception as e:
        log.debug(f"Could not load today's scoreboard: {e}")

    candidate_games = []
    if game_id:
        candidate_games = [g for g in games if g.get("gameId") == game_id]
        if not candidate_games:
            # Game might be from past season or specific ID: probe directly
            candidate_games = [{"gameId": game_id, "gameStatusText": "Final"}]
    elif target_abbr:
        candidate_games = [
            g for g in games
            if g.get("homeTeam", {}).get("teamTricode") == target_abbr
            or g.get("awayTeam", {}).get("teamTricode") == target_abbr
        ]

    # Try to extract confirmed starters from candidate games
    for g in candidate_games:
        gid = g.get("gameId")
        try:
            bx_url = f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{gid}.json"
            bx_res = session.fetch(bx_url)
            bx_data = json.loads(bx_res.text)
            game_obj = bx_data.get("game", {})
            status_text = game_obj.get("gameStatusText", "")

            home_team = game_obj.get("homeTeam", {})
            away_team = game_obj.get("awayTeam", {})
            game_desc = f"{away_team.get('teamTricode')} @ {home_team.get('teamTricode')}"

            # Check if starters have been submitted for either team
            teams_to_check = [away_team, home_team]
            if target_abbr:
                teams_to_check = [t for t in teams_to_check if t.get("teamTricode") == target_abbr]

            confirmed_rows = []
            for t_obj in teams_to_check:
                t_tricode = t_obj.get("teamTricode", "")
                t_name = f"{t_obj.get('teamCity', '')} {t_obj.get('teamName', '')}".strip()
                players = t_obj.get("players", [])
                starters = [p for p in players if str(p.get("starter")) in ("1", "True")]

                if len(starters) == 5:
                    for s in starters:
                        confirmed_rows.append({
                            "game_id": gid,
                            "game_desc": game_desc,
                            "team": t_tricode,
                            "team_name": t_name,
                            "position": s.get("position", ""),
                            "player": s.get("name", ""),
                            "player_id": str(s.get("personId", "")),
                            "status": "Confirmed",
                            "depth_rank": 1,
                            "injury_status": "Active",
                            "notes": f"Official Starter ({status_text})",
                        })

            if confirmed_rows:
                df_conf = pd.DataFrame(confirmed_rows)
                if include_minutes and not df_conf.empty:
                    from .minutes import MinutesProjector
                    df_conf = MinutesProjector(session).attach_projected_minutes(df_conf)
                return df_conf
        except Exception as e:
            log.debug(f"Could not load boxscore for game {gid}: {e}")

    # ------------------------------------------------------------------
    # Step 2: Fallback to Projected Lineups (Depth Chart + Injury Promotion)
    # ------------------------------------------------------------------
    teams_to_project: list[tuple[str, str, str]] = []
    if target_abbr:
        espn_id, nba_abbr, full_name, _ = resolve_espn_team(team)
        teams_to_project.append((espn_id, nba_abbr, full_name))
    elif candidate_games:
        # Both teams in the game
        cg = candidate_games[0]
        for t_key in ["awayTeam", "homeTeam"]:
            code = cg.get(t_key, {}).get("teamTricode")
            if code:
                try:
                    eid, nab, fn, _ = resolve_espn_team(code)
                    teams_to_project.append((eid, nab, fn))
                except Exception:
                    pass
    else:
        # All 30 teams if nothing specified
        for nab, eid in NBA_TO_ESPN_TEAM_ID.items():
            for t in _static_teams.get_teams():
                if t["abbreviation"] == nab:
                    teams_to_project.append((eid, nab, t["full_name"]))

    projected_rows = []
    for espn_id, nba_abbr, full_name in teams_to_project:
        depth_df = fetch_depth_chart(session, nba_abbr)
        if depth_df.empty:
            continue

        for pos in POSITION_ORDER:
            pos_players = depth_df[depth_df["position"] == pos].sort_values("depth_rank")
            if pos_players.empty:
                continue

            # Find top healthy player (not Out or Doubtful)
            starter_row = pos_players.iloc[0]
            chosen_row = starter_row
            promoted_note = "Projected Starter (Depth Chart Rank 1)"

            starter_inj = str(starter_row.get("injury_status", "")).lower()
            starter_det = str(starter_row.get("injury_detail", "")).lower()
            is_starter_out = (
                starter_inj in ("out", "doubtful", "suspension", "suspended")
                or ("day-to-day" in starter_inj and any(tok in starter_det for tok in ("out", "suspended")))
            )
            if is_starter_out:
                # Find first healthy backup
                backups = pos_players.iloc[1:]
                for _, b_row in backups.iterrows():
                    b_inj = str(b_row.get("injury_status", "")).lower()
                    b_det = str(b_row.get("injury_detail", "")).lower()
                    b_out = (
                        b_inj in ("out", "doubtful", "suspension", "suspended")
                        or ("day-to-day" in b_inj and any(tok in b_det for tok in ("out", "suspended")))
                    )
                    if not b_out:
                        chosen_row = b_row
                        detail = f" ({starter_row['injury_detail']})" if starter_row.get("injury_detail") else ""
                        promoted_note = f"Promoted: Starter {starter_row['player']} is {starter_row['injury_status']}{detail}"
                        break

            projected_rows.append({
                "game_id": "",
                "game_desc": "Scheduled / Upcoming",
                "team": nba_abbr,
                "team_name": full_name,
                "position": pos,
                "player": chosen_row["player"],
                "player_id": chosen_row["player_id"],
                "status": "Projected",
                "depth_rank": chosen_row["depth_rank"],
                "injury_status": chosen_row["injury_status"],
                "notes": promoted_note,
            })

    df_proj = pd.DataFrame(projected_rows)
    if include_minutes and not df_proj.empty:
        from .minutes import MinutesProjector
        df_proj = MinutesProjector(session).attach_projected_minutes(df_proj)
    return df_proj


def fetch_on_court(
    session: SmartSession,
    game_id: str | None = None,
    team: str | int | None = None,
) -> pd.DataFrame:
    """Fetch the active 5-man on-court units currently on the floor during a live game.

    Parameters:
        session: Active SmartSession.
        game_id: 10-digit game ID. If None and team is given, finds the team's current game.
        team: Optional team to filter by.

    Returns:
        pd.DataFrame of players currently on the court (oncourt=1).
    """
    target_abbr = None
    if team is not None:
        _, target_abbr, _, _ = resolve_espn_team(team)

    gid = game_id
    if not gid:
        games = []
        try:
            sb_url = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
            sb_res = session.fetch(sb_url)
            sb_data = json.loads(sb_res.text)
            games = sb_data.get("scoreboard", {}).get("games", [])
        except Exception as e:
            log.debug(f"Could not load today's scoreboard for on_court: {e}")

        if target_abbr:
            for g in games:
                if (
                    g.get("homeTeam", {}).get("teamTricode") == target_abbr
                    or g.get("awayTeam", {}).get("teamTricode") == target_abbr
                ):
                    gid = g.get("gameId")
                    break
        elif games:
            # Pick first game in progress or first available
            in_prog = [g for g in games if "Q" in g.get("gameStatusText", "") or "Half" in g.get("gameStatusText", "")]
            gid = (in_prog[0] if in_prog else games[0]).get("gameId")

    if not gid:
        return pd.DataFrame()

    bx_url = f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{gid}.json"
    bx_res = session.fetch(bx_url)
    bx_data = json.loads(bx_res.text)
    game_obj = bx_data.get("game", {})

    status_text = game_obj.get("gameStatusText", "")
    clock = game_obj.get("gameClock", "")
    period = game_obj.get("period", 0)

    rows = []
    for t_key in ["awayTeam", "homeTeam"]:
        t_obj = game_obj.get(t_key, {})
        t_tri = t_obj.get("teamTricode", "")
        if target_abbr and t_tri != target_abbr:
            continue

        for p in t_obj.get("players", []):
            if str(p.get("oncourt")) in ("1", "True"):
                stats = p.get("statistics", {})
                rows.append({
                    "game_id": gid,
                    "game_status": status_text,
                    "clock": clock,
                    "period": period,
                    "team": t_tri,
                    "player": p.get("name", ""),
                    "player_id": str(p.get("personId", "")),
                    "position": p.get("position", ""),
                    "jersey": p.get("jerseyNum", ""),
                    "points": stats.get("points", 0),
                    "fouls": stats.get("foulsPersonal", 0),
                    "plus_minus": stats.get("plusMinusPoints", 0),
                })

    return pd.DataFrame(rows)
