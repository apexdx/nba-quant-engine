"""Cache-first historical NBA data loading, canonical game pairing, and WAT schedule auditing."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nba_toolkit import NBAClient
from nba_toolkit.schedule import resolve_timezone


def _safe_div(num: pd.Series | np.ndarray, den: pd.Series | np.ndarray, fill: float = 0.0) -> np.ndarray:
    num_a = np.asarray(num, dtype=float)
    den_a = np.asarray(den, dtype=float)
    out = np.full_like(num_a, fill, dtype=float)
    mask = np.isfinite(num_a) & np.isfinite(den_a) & (den_a > 1e-9)
    out[mask] = num_a[mask] / den_a[mask]
    return out


def _compute_possessions(df: pd.DataFrame) -> np.ndarray:
    """Standard NBA box-score possession estimate: FGA + 0.44*FTA - OREB + TOV."""
    fga = pd.to_numeric(df["FGA"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    fta = pd.to_numeric(df["FTA"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    oreb = pd.to_numeric(df["OREB"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    tov = pd.to_numeric(df["TOV"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return np.maximum(1.0, fga + 0.44 * fta - oreb + tov)


def _compute_causal_rest_features(games_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly causal prior-date rest, B2B, 3-in-4, and road-trip features."""
    df = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()
    last_dates: dict[int, list[pd.Timestamp]] = {}
    road_streak: dict[int, int] = {}

    h_rest_l, a_rest_l = [], []
    h_b2b_l, a_b2b_l = [], []
    h_3in4_l, a_3in4_l = [], []
    a_road_l = []

    for row in df.itertuples(index=False):
        g_dt = row.game_date
        h_tid = int(row.home_tid)
        a_tid = int(row.away_tid)

        def _team_rest(tid: int) -> tuple[int, bool, bool]:
            prior = [d for d in last_dates.get(tid, []) if d < g_dt]
            if not prior:
                return 3, False, False
            days_diff = (g_dt - prior[-1]).days
            rest_days = max(0, days_diff - 1)
            is_b2b = rest_days == 0
            cutoff_3in4 = g_dt - timedelta(days=3)
            recent_cnt = sum(1 for d in prior if d >= cutoff_3in4)
            return rest_days, is_b2b, recent_cnt >= 2

        hr, hb, h3 = _team_rest(h_tid)
        ar, ab, a3 = _team_rest(a_tid)
        h_rest_l.append(hr)
        a_rest_l.append(ar)
        h_b2b_l.append(hb)
        a_b2b_l.append(ab)
        h_3in4_l.append(h3)
        a_3in4_l.append(a3)
        # Road trip length entering this game (1 = first road game, 2 = 2nd straight road game, etc.)
        a_road_l.append(road_streak.get(a_tid, 0) + 1)

        # Update strictly AFTER recording pre-game state
        last_dates.setdefault(h_tid, []).append(g_dt)
        last_dates.setdefault(a_tid, []).append(g_dt)
        road_streak[h_tid] = 0
        road_streak[a_tid] = road_streak.get(a_tid, 0) + 1

    df["home_rest"] = np.asarray(h_rest_l, dtype=int)
    df["away_rest"] = np.asarray(a_rest_l, dtype=int)
    df["home_b2b"] = np.asarray(h_b2b_l, dtype=bool)
    df["away_b2b"] = np.asarray(a_b2b_l, dtype=bool)
    df["home_3in4"] = np.asarray(h_3in4_l, dtype=bool)
    df["away_3in4"] = np.asarray(a_3in4_l, dtype=bool)
    df["away_road_trip_len"] = np.asarray(a_road_l, dtype=int)
    return df


def build_canonical_games_df(raw_games: pd.DataFrame, season: str) -> pd.DataFrame:
    """Pair LeagueGameFinder 2-row-per-game output into 1 canonical Home-vs-Away row per game."""
    if raw_games is None or raw_games.empty:
        return pd.DataFrame()

    df = raw_games.copy()
    df["GAME_ID"] = df["GAME_ID"].astype(str).str.strip()
    df["MATCHUP"] = df["MATCHUP"].astype(str)
    df["GAME_DATE_DT"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    df = df.dropna(subset=["GAME_DATE_DT"]).copy()

    # Keep only standard regular-season NBA games (002xxxxxxx) when present
    if df["GAME_ID"].str.startswith("002").any():
        df = df[df["GAME_ID"].str.startswith("002")].copy()

    df["_is_home"] = df["MATCHUP"].str.contains(" vs\\. ", regex=True, na=False)
    df["_is_away"] = df["MATCHUP"].str.contains(" @ ", regex=False, na=False)

    home_df = df[df["_is_home"]].drop_duplicates(subset=["GAME_ID"]).copy()
    away_df = df[df["_is_away"]].drop_duplicates(subset=["GAME_ID"]).copy()

    merged = home_df.merge(away_df, on="GAME_ID", suffixes=("_h", "_a"), how="inner")
    if merged.empty:
        return pd.DataFrame()

    def _num(col: str) -> np.ndarray:
        return pd.to_numeric(merged[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    poss_h = _compute_possessions(
        pd.DataFrame({
            "FGA": merged["FGA_h"],
            "FTA": merged["FTA_h"],
            "OREB": merged["OREB_h"],
            "TOV": merged["TOV_h"],
        })
    )
    poss_a = _compute_possessions(
        pd.DataFrame({
            "FGA": merged["FGA_a"],
            "FTA": merged["FTA_a"],
            "OREB": merged["OREB_a"],
            "TOV": merged["TOV_a"],
        })
    )
    poss_avg = np.maximum(50.0, 0.5 * (poss_h + poss_a))

    # Normalize pace to 48-minute regulation equivalent using team MIN (240 = regulation)
    min_h = np.maximum(200.0, _num("MIN_h"))
    pace_48 = poss_avg * (240.0 / min_h)

    pts_h = _num("PTS_h")
    pts_a = _num("PTS_a")
    ortg_h = 100.0 * pts_h / poss_avg
    ortg_a = 100.0 * pts_a / poss_avg

    fgm_h, fga_h, fg3m_h, fg3a_h = _num("FGM_h"), _num("FGA_h"), _num("FG3M_h"), _num("FG3A_h")
    ftm_h, oreb_h, dreb_h, tov_h = _num("FTM_h"), _num("OREB_h"), _num("DREB_h"), _num("TOV_h")

    fgm_a, fga_a, fg3m_a, fg3a_a = _num("FGM_a"), _num("FGA_a"), _num("FG3M_a"), _num("FG3A_a")
    ftm_a, oreb_a, dreb_a, tov_a = _num("FTM_a"), _num("OREB_a"), _num("DREB_a"), _num("TOV_a")

    out = pd.DataFrame({
        "game_id": merged["GAME_ID"].astype(str),
        "game_date": merged["GAME_DATE_DT_h"],
        "season": str(season),
        "home_tid": merged["TEAM_ID_h"].astype(int),
        "away_tid": merged["TEAM_ID_a"].astype(int),
        "home_tri": merged["TEAM_ABBREVIATION_h"].astype(str),
        "away_tri": merged["TEAM_ABBREVIATION_a"].astype(str),
        "home_pts": pts_h,
        "away_pts": pts_a,
        "home_margin": pts_h - pts_a,
        "home_win": (pts_h > pts_a).astype(int),
        "poss": poss_avg,
        "pace": pace_48,
        "home_ortg": ortg_h,
        "away_ortg": ortg_a,
        "home_efg": _safe_div(fgm_h + 0.5 * fg3m_h, fga_h, fill=0.53),
        "away_efg": _safe_div(fgm_a + 0.5 * fg3m_a, fga_a, fill=0.53),
        "home_tov_pct": _safe_div(tov_h, poss_avg, fill=0.13),
        "away_tov_pct": _safe_div(tov_a, poss_avg, fill=0.13),
        "home_oreb_pct": _safe_div(oreb_h, oreb_h + dreb_a, fill=0.25),
        "away_oreb_pct": _safe_div(oreb_a, oreb_a + dreb_h, fill=0.25),
        "home_ftr": _safe_div(ftm_h, fga_h, fill=0.20),
        "away_ftr": _safe_div(ftm_a, fga_a, fill=0.20),
        "home_fg3a_rate": _safe_div(fg3a_h, fga_h, fill=0.38),
        "away_fg3a_rate": _safe_div(fg3a_a, fga_a, fill=0.38),
    })
    return _compute_causal_rest_features(out)


def prepare_player_logs_df(raw_plogs: pd.DataFrame, season: str) -> pd.DataFrame:
    """Standardize playergamelogs columns and compute per-game GameScore for causal injury valuation."""
    if raw_plogs is None or raw_plogs.empty:
        return pd.DataFrame()
    df = raw_plogs.copy()
    df["game_id"] = df["GAME_ID"].astype(str).str.strip()
    df["game_date"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    df = df.dropna(subset=["game_date"]).copy()
    if df["game_id"].str.startswith("002").any():
        df = df[df["game_id"].str.startswith("002")].copy()

    def _c(name: str) -> np.ndarray:
        if name not in df.columns:
            return np.zeros(len(df), dtype=float)
        return pd.to_numeric(df[name], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    mins = _c("MIN")
    pts = _c("PTS")
    fgm, fga = _c("FGM"), _c("FGA")
    ftm, fta = _c("FTM"), _c("FTA")
    oreb, dreb = _c("OREB"), _c("DREB")
    stl, ast, blk = _c("STL"), _c("AST"), _c("BLK")
    pf, tov = _c("PF"), _c("TOV")
    pm = _c("PLUS_MINUS")

    # Hollinger GameScore: captures scoring efficiency, rebounding, playmaking, stocks, and turnovers
    gmsc = (
        pts
        + 0.4 * fgm
        - 0.7 * fga
        - 0.4 * (fta - ftm)
        + 0.7 * oreb
        + 0.3 * dreb
        + stl
        + 0.7 * ast
        + 0.7 * blk
        - 0.4 * pf
        - tov
    )

    out = pd.DataFrame({
        "season": str(season),
        "game_id": df["game_id"],
        "game_date": df["game_date"],
        "team_id": pd.to_numeric(df["TEAM_ID"], errors="coerce").fillna(0).astype(int),
        "player_id": pd.to_numeric(df["PLAYER_ID"], errors="coerce").fillna(0).astype(int),
        "player_name": df["PLAYER_NAME"].astype(str) if "PLAYER_NAME" in df.columns else "",
        "min": mins,
        "pts": pts,
        "plus_minus": pm,
        "gmsc": gmsc,
    })
    return out[out["min"] > 0.0].sort_values(["game_date", "game_id"]).reset_index(drop=True)


def load_season_bundle(
    nba: NBAClient,
    seasons: list[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Load canonical team games and player logs for each season via cached SmartSession endpoints."""
    games_by_season: dict[str, pd.DataFrame] = {}
    plogs_by_season: dict[str, pd.DataFrame] = {}
    for s in seasons:
        raw_g = nba.games(season=s, season_type="Regular Season")
        games_by_season[s] = build_canonical_games_df(raw_g, season=s)
        raw_p = nba.all_player_game_logs(season=s, season_type="Regular Season")
        plogs_by_season[s] = prepare_player_logs_df(raw_p, season=s)
    return games_by_season, plogs_by_season


def filter_schedule_after_wat_cutoff(
    sched_df: pd.DataFrame,
    cutoff_wat_hour: int = 20,
    cutoff_wat_minute: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a schedule DataFrame into eligible (tip >= cutoff WAT on its NBA slate day) vs discarded games.

    An NBA slate day runs from ~12:00 PM WAT (6 AM ET) through 11:59 AM WAT the next morning:
    - Games tipping between 12:00 PM WAT and cutoff (e.g. 8:30 PM WAT = 20:30 WAT) are early matinees -> DISCARDED.
    - Games tipping at/after cutoff (20:30-23:59 WAT) OR post-midnight (00:00-11:59 WAT next day) -> ELIGIBLE.
    """
    if sched_df is None or sched_df.empty or "timestamp_utc" not in sched_df.columns:
        return pd.DataFrame(), pd.DataFrame()

    df = sched_df.copy()
    if "game_id" in df.columns:
        gid_s = df["game_id"].astype(str).str.strip()
        if gid_s.str.startswith("002").any():
            df = df[gid_s.str.startswith("002")].copy()

    wat_tz, _ = resolve_timezone("WAT")
    dt_utc = pd.to_datetime(df["timestamp_utc"], errors="coerce", utc=True)
    df = df[dt_utc.notna()].copy()
    dt_wat = dt_utc[dt_utc.notna()].dt.tz_convert(wat_tz)

    df["dt_wat"] = dt_wat
    # Assign each game to its NBA slate date (shift back 12 hours so 1:00 AM WAT belongs to the evening slate)
    df["slate_date_wat"] = (dt_wat - pd.Timedelta(hours=12)).dt.date

    mins_of_day = dt_wat.dt.hour * 60 + dt_wat.dt.minute
    cutoff_mins = int(cutoff_wat_hour) * 60 + int(cutoff_wat_minute)
    # Matinee window: 12:00 WAT (720 min) <= tip < cutoff_mins -> discarded
    is_before_cutoff = (mins_of_day >= 12 * 60) & (mins_of_day < cutoff_mins)

    eligible = df[~is_before_cutoff].copy().reset_index(drop=True)
    discarded = df[is_before_cutoff].copy().reset_index(drop=True)
    return eligible, discarded


def audit_wat_schedule_cutoff(
    nba: NBAClient,
    seasons: list[str],
    cutoff_wat_hour: int = 20,
    cutoff_wat_minute: int = 30,
) -> dict[str, Any]:
    """Audit how many NBA regular-season games and daily slates survive the WAT kickoff cutoff."""
    per_season: dict[str, Any] = {}
    all_daily_counts: list[int] = []
    total_games = 0
    total_eligible = 0
    total_discarded = 0

    for s in seasons:
        try:
            sched = nba.schedule(season=s, upcoming_only=False, tz="WAT")
        except Exception as exc:
            per_season[s] = {"error": str(exc)}
            continue
        if sched is None or sched.empty:
            per_season[s] = {"total_games": 0, "eligible_games": 0, "discarded_games": 0}
            continue

        elig, disc = filter_schedule_after_wat_cutoff(
            sched, cutoff_wat_hour=cutoff_wat_hour, cutoff_wat_minute=cutoff_wat_minute
        )
        n_tot = len(elig) + len(disc)
        total_games += n_tot
        total_eligible += len(elig)
        total_discarded += len(disc)

        # Count eligible games per active slate date (including days where ALL games were discarded)
        all_dates = sorted(set(elig["slate_date_wat"]).union(set(disc["slate_date_wat"])))
        elig_counts = elig.groupby("slate_date_wat").size().to_dict() if not elig.empty else {}
        day_counts = [int(elig_counts.get(d, 0)) for d in all_dates]
        all_daily_counts.extend(day_counts)

        n_days = len(day_counts)
        per_season[s] = {
            "total_games": n_tot,
            "eligible_games": len(elig),
            "discarded_games": len(disc),
            "discarded_pct": round(100.0 * len(disc) / max(1, n_tot), 2),
            "slate_days": n_days,
            "days_with_0_eligible": sum(1 for c in day_counts if c == 0),
            "days_with_1_to_4_eligible": sum(1 for c in day_counts if 1 <= c <= 4),
            "days_with_5_plus_eligible": sum(1 for c in day_counts if c >= 5),
            "pct_days_with_5_plus": round(100.0 * sum(1 for c in day_counts if c >= 5) / max(1, n_days), 2),
            "avg_eligible_per_slate": round(float(np.mean(day_counts)) if day_counts else 0.0, 2),
        }

    n_all_days = len(all_daily_counts)
    return {
        "cutoff_wat": f"{cutoff_wat_hour:02d}:{cutoff_wat_minute:02d} WAT",
        "total_games": total_games,
        "eligible_games": total_eligible,
        "discarded_games": total_discarded,
        "discarded_pct": round(100.0 * total_discarded / max(1, total_games), 2),
        "total_slate_days": n_all_days,
        "pct_days_with_5_plus": round(100.0 * sum(1 for c in all_daily_counts if c >= 5) / max(1, n_all_days), 2),
        "avg_eligible_per_slate": round(float(np.mean(all_daily_counts)) if all_daily_counts else 0.0, 2),
        "per_season": per_season,
    }


def load_optional_closing_odds(csv_path: str | Path | None) -> pd.DataFrame:
    """Optional hook to load user-supplied historical closing spreads/moneylines (never fabricated)."""
    if not csv_path:
        return pd.DataFrame()
    p = Path(csv_path)
    if not p.is_file():
        raise FileNotFoundError(f"Closing odds CSV not found: {p}")
    df = pd.read_csv(p)
    if "game_id" in df.columns:
        df["game_id"] = df["game_id"].astype(str).str.strip()
    return df
