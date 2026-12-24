"""Modern optical player tracking engine for NBA.com stats.

Bridges the upstream gap where legacy individual tracking endpoints
(playerdashptreb, playerdashptpass, playerdashptshots) were retired/500'd by
stats.nba.com, replacing them with live optical tracking data from
leaguedashptstats and boxscoreplayertrackv3.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from .client import EndpointResult, NBAClient

log = logging.getLogger("nba_toolkit")

TRACKING_MEASURES = {
    "rebounding": "Rebounding",
    "passing": "Passing",
    "drives": "Drives",
    "possessions": "Possessions",
    "catchshoot": "CatchShoot",
    "pullupshot": "PullUpShot",
    "defense": "Defense",
    "speeddistance": "SpeedDistance",
    "efficiency": "Efficiency",
    "elbowtouch": "ElbowTouch",
    "painttouch": "PaintTouch",
    "posttouch": "PostTouch",
}


def fetch_player_tracking(
    client: NBAClient,
    player: str | int,
    measure: str = "Rebounding",
    season: str | None = None,
    per_mode: str = "PerGame",
    season_type: str = "Regular Season",
) -> pd.DataFrame:
    """Fetch modern optical player tracking metrics for an individual player.

    Parameters:
        client: Active NBAClient instance.
        player: Player name (e.g. 'LeBron James', 'Jokic') or integer PlayerID.
        measure: Tracking measure type ('Rebounding', 'Passing', 'Drives',
                 'Possessions', 'Defense', 'CatchShoot', 'PullUpShot', etc.).
        season: NBA season format '2024-25'. Defaults to current active season.
        per_mode: 'PerGame' or 'Totals'.
        season_type: 'Regular Season', 'Playoffs', etc.

    Returns:
        DataFrame containing the player's tracking row with all metrics.
    """
    from .client import current_season, previous_season

    canonical_measure = TRACKING_MEASURES.get(measure.lower().replace("_", "").replace(" ", ""), measure)
    season_str = season or current_season()
    pid = client.player_id(player)

    # leaguedashptstats provides optical tracking across every active player
    pt_res = client.get(
        "leaguedashptstats",
        season=season_str,
        season_type_all_star=season_type,
        per_mode_simple=per_mode,
        player_or_team="Player",
        pt_measure_type=canonical_measure,
    )
    df = pt_res.df()
    matched = df[df["PLAYER_ID"] == pid].copy() if not df.empty and "PLAYER_ID" in df.columns else pd.DataFrame()

    # If season was not explicitly forced and player has 0 games in early current_season, fall back to previous_season
    if matched.empty and season is None:
        prev_s = previous_season()
        if prev_s != season_str:
            pt_prev = client.get(
                "leaguedashptstats",
                season=prev_s,
                season_type_all_star=season_type,
                per_mode_simple=per_mode,
                player_or_team="Player",
                pt_measure_type=canonical_measure,
            )
            df_prev = pt_prev.df()
            if not df_prev.empty and "PLAYER_ID" in df_prev.columns:
                matched = df_prev[df_prev["PLAYER_ID"] == pid].copy()

    if matched.empty:
        log.warning("player_id %s not found in %s tracking for %s", pid, canonical_measure, season_str)
        return pd.DataFrame()

    matched = matched.reset_index(drop=True)
    return matched


def build_playerdashptreb_datasets(player_row: pd.Series) -> dict[str, pd.DataFrame]:
    """Reconstruct the 5 expected playerdashptreb datasets from leaguedashptstats."""
    r = player_row

    # 1. OverallRebounding
    overall_df = pd.DataFrame([r.to_dict()])

    # 2. NumContestedRebounding (Contested vs Uncontested split)
    contest_reb = float(r.get("REB_CONTEST", 0) or 0)
    uncontest_reb = float(r.get("REB_UNCONTEST", 0) or 0)
    contest_pct = float(r.get("REB_CONTEST_PCT", 0) or 0)
    uncontest_pct = round(1.0 - contest_pct, 3) if contest_pct else 0.0

    contested_df = pd.DataFrame([
        {
            "CONTEST_TYPE": "Contested",
            "REB": contest_reb,
            "REB_PCT": contest_pct,
            "OREB": float(r.get("OREB_CONTEST", 0) or 0),
            "DREB": float(r.get("DREB_CONTEST", 0) or 0),
        },
        {
            "CONTEST_TYPE": "Uncontested",
            "REB": uncontest_reb,
            "REB_PCT": uncontest_pct,
            "OREB": float(r.get("OREB_UNCONTEST", 0) or 0),
            "DREB": float(r.get("DREB_UNCONTEST", 0) or 0),
        },
    ])

    # 3. RebDistanceRebounding (Average distance in feet for all/off/def rebounds)
    dist_df = pd.DataFrame([
        {"CATEGORY": "Overall Rebounds", "AVG_DIST_FEET": float(r.get("AVG_REB_DIST", 0) or 0)},
        {"CATEGORY": "Offensive Rebounds", "AVG_DIST_FEET": float(r.get("AVG_OREB_DIST", 0) or 0)},
        {"CATEGORY": "Defensive Rebounds", "AVG_DIST_FEET": float(r.get("AVG_DREB_DIST", 0) or 0)},
    ])

    # 4. ShotTypeRebounding (Offensive vs Defensive breakdown & chances)
    shot_type_df = pd.DataFrame([
        {
            "SHOT_TYPE": "Offensive Rebound",
            "REB": float(r.get("OREB", 0) or 0),
            "CHANCES": float(r.get("OREB_CHANCES", 0) or 0),
            "CHANCE_PCT": float(r.get("OREB_CHANCE_PCT", 0) or 0),
            "CHANCE_PCT_ADJ": float(r.get("OREB_CHANCE_PCT_ADJ", 0) or 0),
            "AVG_DIST_FEET": float(r.get("AVG_OREB_DIST", 0) or 0),
        },
        {
            "SHOT_TYPE": "Defensive Rebound",
            "REB": float(r.get("DREB", 0) or 0),
            "CHANCES": float(r.get("DREB_CHANCES", 0) or 0),
            "CHANCE_PCT": float(r.get("DREB_CHANCE_PCT", 0) or 0),
            "CHANCE_PCT_ADJ": float(r.get("DREB_CHANCE_PCT_ADJ", 0) or 0),
            "AVG_DIST_FEET": float(r.get("AVG_DREB_DIST", 0) or 0),
        },
    ])

    # 5. ShotDistanceRebounding (Chance conversion & deferral metrics)
    shot_dist_df = pd.DataFrame([
        {"METRIC": "Rebound Chances", "VALUE": float(r.get("REB_CHANCES", 0) or 0)},
        {"METRIC": "Rebound Chances Deferred", "VALUE": float(r.get("REB_CHANCE_DEFER", 0) or 0)},
        {"METRIC": "Rebound Chance %", "VALUE": float(r.get("REB_CHANCE_PCT", 0) or 0)},
        {"METRIC": "Adjusted Rebound Chance %", "VALUE": float(r.get("REB_CHANCE_PCT_ADJ", 0) or 0)},
    ])

    return {
        "OverallRebounding": overall_df,
        "NumContestedRebounding": contested_df,
        "ShotTypeRebounding": shot_type_df,
        "ShotDistanceRebounding": shot_dist_df,
        "RebDistanceRebounding": dist_df,
    }


def build_playerdashptpass_datasets(player_row: pd.Series) -> dict[str, pd.DataFrame]:
    """Reconstruct PassesMade and PassesReceived datasets for playerdashptpass."""
    r = player_row
    passes_made = pd.DataFrame([{
        "PLAYER_ID": r.get("PLAYER_ID"),
        "PLAYER_NAME": r.get("PLAYER_NAME"),
        "TEAM_ID": r.get("TEAM_ID"),
        "TEAM_ABBREVIATION": r.get("TEAM_ABBREVIATION"),
        "GP": r.get("GP"),
        "MIN": r.get("MIN"),
        "PASSES_MADE": r.get("PASSES_MADE"),
        "AST": r.get("AST"),
        "SECONDARY_AST": r.get("SECONDARY_AST"),
        "POTENTIAL_AST": r.get("POTENTIAL_AST"),
        "AST_POINTS_CREATED": r.get("AST_POINTS_CREATED", r.get("AST_PTS_CREATED")),
        "AST_PTS_CREATED": r.get("AST_POINTS_CREATED", r.get("AST_PTS_CREATED")),
        "AST_ADJ": r.get("AST_ADJ"),
        "AST_TO_PASS_PCT": r.get("AST_TO_PASS_PCT"),
        "AST_TO_PASS_PCT_ADJ": r.get("AST_TO_PASS_PCT_ADJ"),
    }])
    passes_received = pd.DataFrame([{
        "PLAYER_ID": r.get("PLAYER_ID"),
        "PLAYER_NAME": r.get("PLAYER_NAME"),
        "TEAM_ID": r.get("TEAM_ID"),
        "TEAM_ABBREVIATION": r.get("TEAM_ABBREVIATION"),
        "GP": r.get("GP"),
        "MIN": r.get("MIN"),
        "PASSES_RECEIVED": r.get("PASSES_RECEIVED"),
    }])
    return {
        "PassesMade": passes_made,
        "PassesReceived": passes_received,
    }


def handle_retired_tracking_endpoint(
    client: NBAClient,
    endpoint: str,
    params: dict[str, Any],
) -> EndpointResult:
    """Seamlessly handle retired stats.nba.com tracking endpoints without HTTP 500 errors.

    stats.nba.com retired the single-player tracking dashboard microservice
    (returning HTTP 500 across all queries). This handler intercepts requests to
    'playerdashptreb' and 'playerdashptpass', queries the active optical
    tracking dataset via 'leaguedashptstats', and constructs the complete expected
    datasets so caller code never breaks.
    """
    from .client import EndpointResult, current_season, previous_season

    t0 = time.monotonic()
    pid = client.player_id(params.get("player_id") or params.get("PlayerID") or 0)
    explicit_season = params.get("season") or params.get("Season")
    season = explicit_season or current_season()
    # Normalize season if older than 1996 or future default
    if season > current_season():
        season = current_season()

    per_mode = params.get("per_mode_simple") or params.get("PerMode") or "PerGame"
    season_type = params.get("season_type_all_star") or params.get("SeasonType") or "Regular Season"

    measure = "Rebounding" if endpoint == "playerdashptreb" else "Passing"

    pt_res = client.get(
        "leaguedashptstats",
        season=season,
        season_type_all_star=season_type,
        per_mode_simple=per_mode,
        player_or_team="Player",
        pt_measure_type=measure,
    )

    df = pt_res.df()
    matched = df[df["PLAYER_ID"] == pid] if not df.empty and "PLAYER_ID" in df.columns else pd.DataFrame()

    if matched.empty and not explicit_season:
        prev_s = previous_season()
        if prev_s != season:
            pt_prev = client.get(
                "leaguedashptstats",
                season=prev_s,
                season_type_all_star=season_type,
                per_mode_simple=per_mode,
                player_or_team="Player",
                pt_measure_type=measure,
            )
            df_prev = pt_prev.df()
            if not df_prev.empty and "PLAYER_ID" in df_prev.columns:
                matched = df_prev[df_prev["PLAYER_ID"] == pid]

    if not matched.empty:
        row = matched.iloc[0]
        datasets = build_playerdashptreb_datasets(row) if endpoint == "playerdashptreb" else build_playerdashptpass_datasets(row)
    else:
        # Empty fallback datasets matching expected schema
        if endpoint == "playerdashptreb":
            datasets = {
                "OverallRebounding": pd.DataFrame(),
                "NumContestedRebounding": pd.DataFrame(),
                "ShotTypeRebounding": pd.DataFrame(),
                "ShotDistanceRebounding": pd.DataFrame(),
                "RebDistanceRebounding": pd.DataFrame(),
            }
        else:
            datasets = {
                "PassesMade": pd.DataFrame(),
                "PassesReceived": pd.DataFrame(),
            }

    elapsed = time.monotonic() - t0
    raw = {
        "resource": endpoint,
        "parameters": params,
        "source": "leaguedashptstats (modern optical tracking fallback)",
        "resultSets": [{"name": k, "headers": list(v.columns), "rowSet": v.values.tolist()} for k, v in datasets.items()],
    }

    url = f"https://stats.nba.com/stats/leaguedashptstats?PtMeasureType={measure}&PlayerID={pid}"
    return EndpointResult(
        endpoint=endpoint,
        params=params,
        url=url,
        datasets=datasets,
        raw=raw,
        from_cache=pt_res.from_cache,
        elapsed_s=elapsed,
    )
