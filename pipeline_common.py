"""Shared modeling, odds aggregation, schedule/injury parsing, and safety-gate helpers.

Used by both Stage 1 (`run_audit_pipeline.py`) and Stage 2 (`stage2_deepdive.py`) so
odds selection, injury classification, safety gates, and JSON serialization share a
single source of truth with zero circular imports.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import math
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd
from nba_api.stats.static import teams as _static_teams
from scipy.stats import norm

SIGMA_MARGIN = 14.11  # Empirical NBA full-game margin standard deviation
ODDS_MIN = 1.45
ODDS_MAX = 1.61

SIGMA_TOTAL = 18.20  # Empirical NBA full-game total points standard deviation
ODDS_MIN_TOTALS = 1.45
ODDS_MAX_TOTALS = 1.55
PRIOR_DECAY_GAMES = 20.0  # Prior-season weight reaches 0 at this many current-season games played

TOP_PLAYER_K_VET = 10.0
TOP_PLAYER_K_ROOKIE = 3.0
TOP_PLAYER_MIN_WEIGHT = 0.25
TOP_PLAYER_ZERO_GP_MAX_TEAM_GP = 15
TOP_PLAYER_REHAB_MIN_TEAM_GP = 20
TOP_PLAYER_MAX_INACTIVE_DAYS = 35

_SUFFIX_TOKENS = {"jr", "sr", "ii", "iii", "iv", "v"}
_FIRST_NAME_ALIASES = {
    "herbert": "herb",
    "cameron": "cam",
    "nicolas": "nic",
    "nicholas": "nic",
    "alexandre": "alex",
    "gregory": "gg",
    "kenyon": "kj",
    "ronald": "ron",
    "carlton": "bub",
    "moritz": "moe",
}

_OUT_COMMENT_RE = re.compile(
    r"\b(?:ruled out|will miss|underwent|is out|listed as out|remains out|suspended|doubtful)\b"
)
_Q_COMMENT_RE = re.compile(r"\b(?:questionable|gtd)\b")
_WEEKDAY_RE = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b")
_DURABLE_OUT_RE = re.compile(r"\b(?:underwent|season|weeks?|months?|indefinitely)\b")
_NON_INJURY_TX_RE = re.compile(r"\b(?:two-way contract|g league|g-league|assigned to|recalled from)\b")


def _build_team_name_to_tri() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for t in _static_teams.get_teams():
        tri = str(t["abbreviation"])
        mapping[str(t["full_name"]).lower()] = tri
        mapping[tri.lower()] = tri
    mapping["la clippers"] = "LAC"
    return mapping


_TEAM_NAME_TO_TRI = _build_team_name_to_tri()


def compute_prior_weight(gp) -> float:
    """Linear prior-season blending weight: 1.0 at GP=0, 0.0 at GP >= PRIOR_DECAY_GAMES."""
    return max(0.0, 1.0 - float(gp) / PRIOR_DECAY_GAMES)


def compute_recent_weight(gp) -> float:
    """Smooth L10 recency weight: 0.0 for GP <= 10, ramping linearly to 0.25 at GP >= 30."""
    return float(np.clip((float(gp) - 10.0) / 20.0 * 0.25, 0.0, 0.25))


def _meta_float(meta: dict | None, key: str, default: float) -> float:
    """Safely extract a numeric float from metadata, falling back to default when None or NaN."""
    if not meta:
        return float(default)
    val = meta.get(key)
    if val is None:
        return float(default)
    try:
        f = float(val)
        return float(default) if pd.isna(f) else f
    except (TypeError, ValueError):
        return float(default)


def _meta_int(meta: dict | None, key: str, default: int) -> int:
    """Safely extract an integer from metadata, falling back to default when None or NaN."""
    if not meta:
        return int(default)
    val = meta.get(key)
    if val is None:
        return int(default)
    try:
        f = float(val)
        return int(default) if pd.isna(f) else int(f)
    except (TypeError, ValueError):
        return int(default)


def safe_set_index(df: pd.DataFrame | None, col: str) -> pd.DataFrame:
    """Set DataFrame index on `col` safely, returning an empty DataFrame if `df` is empty or lacks `col`."""
    if df is None or df.empty or col not in df.columns:
        return pd.DataFrame()
    return df.set_index(col)


def sanitize_json_payload(obj: Any) -> Any:
    """Recursively convert NaNs/Infs, NumPy scalars, and Timestamps to RFC-8259-safe JSON primitives."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_payload(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            return None
        return round(f, 4)
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else obj.isoformat()
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, str):
        return obj
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return str(obj)


def compute_team_quality_map(stats_curr, stats_prev, stats_l10) -> dict:
    """Build blended Net/Off/Def/Pace ratings per TEAM_ID with league-centered priors and GP=0 support."""
    team_quality = {}
    has_curr_df = stats_curr is not None and not stats_curr.empty
    has_prev_df = stats_prev is not None and not stats_prev.empty
    has_l10_df = stats_l10 is not None and not stats_l10.empty
    if not has_curr_df and not has_prev_df:
        return team_quality

    lg_off_c = float(stats_curr["OFF_RATING"].mean()) if has_curr_df else (float(stats_prev["OFF_RATING"].mean()) if has_prev_df else 114.5)
    lg_def_c = float(stats_curr["DEF_RATING"].mean()) if has_curr_df else (float(stats_prev["DEF_RATING"].mean()) if has_prev_df else 114.5)
    lg_off_p = float(stats_prev["OFF_RATING"].mean()) if has_prev_df else lg_off_c
    lg_def_p = float(stats_prev["DEF_RATING"].mean()) if has_prev_df else lg_def_c
    lg_off_l10 = float(stats_l10["OFF_RATING"].mean()) if has_l10_df else lg_off_c
    lg_def_l10 = float(stats_l10["DEF_RATING"].mean()) if has_l10_df else lg_def_c

    all_tids = list(dict.fromkeys(
        (list(stats_curr.index) if has_curr_df else [])
        + (list(stats_prev.index) if has_prev_df else [])
    ))

    for tid in all_tids:
        in_curr = has_curr_df and tid in stats_curr.index
        in_prev = has_prev_df and tid in stats_prev.index
        in_l10 = has_l10_df and tid in stats_l10.index

        row_c = stats_curr.loc[tid] if in_curr else stats_prev.loc[tid]
        row_p = stats_prev.loc[tid] if in_prev else row_c
        row_l10 = stats_l10.loc[tid] if in_l10 else row_c

        gp = int(row_c["GP"]) if in_curr else 0
        w_prior = compute_prior_weight(gp)
        w_recent = compute_recent_weight(gp) if in_curr else 0.0
        w_curr = max(0.0, 1.0 - w_prior - w_recent)

        off_c = float(row_c["OFF_RATING"])
        def_c = float(row_c["DEF_RATING"])
        off_p_adj = lg_off_c + (float(row_p["OFF_RATING"]) - lg_off_p) if in_prev else off_c
        def_p_adj = lg_def_c + (float(row_p["DEF_RATING"]) - lg_def_p) if in_prev else def_c
        off_l10_adj = lg_off_c + (float(row_l10["OFF_RATING"]) - lg_off_l10) if (in_curr and in_l10) else off_c
        def_l10_adj = lg_def_c + (float(row_l10["DEF_RATING"]) - lg_def_l10) if (in_curr and in_l10) else def_c

        eff_net = w_curr * float(row_c["NET_RATING"]) + w_prior * float(row_p["NET_RATING"]) + w_recent * float(row_l10["NET_RATING"])
        eff_off = w_curr * off_c + w_prior * off_p_adj + w_recent * off_l10_adj
        eff_def = w_curr * def_c + w_prior * def_p_adj + w_recent * def_l10_adj
        eff_pace = w_curr * float(row_c["PACE"]) + w_prior * float(row_p["PACE"]) + w_recent * float(row_l10["PACE"])

        team_quality[tid] = {
            "team_name": row_c["TEAM_NAME"],
            "gp": gp,
            "w_curr": w_curr,
            "w_prior": w_prior,
            "w_recent": w_recent,
            "curr_net": float(row_c["NET_RATING"]),
            "prev_net": float(row_p["NET_RATING"]),
            "l10_net": float(row_l10["NET_RATING"]),
            "eff_net": eff_net,
            "eff_off": eff_off,
            "eff_def": eff_def,
            "eff_pace": eff_pace,
        }
    return team_quality


def compute_sides_rest_adj(fav_rest: int, dog_rest: int, fav_3in4: bool) -> float:
    """Compute continuous graduated rest adjustment (pts) for the Favorite margin."""
    rest_diff = int(fav_rest) - int(dog_rest)
    rest_adj = float(np.clip(rest_diff * 0.4, -1.6, 1.6))
    if fav_3in4 and int(dog_rest) >= 2:
        rest_adj -= 0.8
    return rest_adj


def compute_rest_total_adj(
    h_rest: int,
    a_rest: int,
    h_3in4: bool,
    a_3in4: bool,
    h_b2b: bool = False,
    a_b2b: bool = False,
) -> float:
    """Compute bilateral rest, B2B, and 3-in-4 congestion adjustment (pts) for Match Total."""
    rest_total_adj = 0.0
    if int(h_rest) >= 2:
        rest_total_adj += 0.5
    if int(a_rest) >= 2:
        rest_total_adj += 0.5
    if h_3in4:
        rest_total_adj -= 0.8
    if a_3in4:
        rest_total_adj -= 0.8
    if h_b2b:
        rest_total_adj -= 0.3
    if a_b2b:
        rest_total_adj -= 0.6
    return float(np.clip(rest_total_adj, -2.5, 1.2))


def calibrate_margin_sigma_and_mu(
    fav_avg_spread: float, devig_2way_p: float, devig_spread_p: float = 0.50
) -> tuple[float, float]:
    """Calibrate implied margin SD sigma_mkt and market-implied margin mu_mkt from 2-Way ML and Main Spread."""
    has_neg_spread = fav_avg_spread is not None and pd.notna(fav_avg_spread) and float(fav_avg_spread) < 0.0
    neg_sp = -float(fav_avg_spread) if has_neg_spread else 0.0
    z0 = float(norm.ppf(np.clip(float(devig_2way_p), 0.05, 0.95)))
    z1 = float(norm.ppf(np.clip(float(devig_spread_p), 0.05, 0.95)))
    if has_neg_spread and (z0 - z1) > 0.12 and neg_sp > 0.0:
        sigma_mkt = float(np.clip(neg_sp / (z0 - z1), 11.5, 16.5))
    else:
        sigma_mkt = SIGMA_MARGIN
    mu_mkt = (neg_sp + z1 * sigma_mkt) if has_neg_spread else float(z0 * sigma_mkt)
    return sigma_mkt, mu_mkt


def calibrate_total_sigma_and_mu(fc_tot: pd.DataFrame, main_total: float, main_over_devig: float) -> tuple[float, float]:
    """Calibrate implied total SD sigma_mkt from [1.40, 1.60] Over ladder and juice-adjusted mu_mkt_total."""
    z_main = float(norm.ppf(np.clip(main_over_devig, 0.05, 0.95)))
    sigma_estimates = []
    if fc_tot is not None and not fc_tot.empty and pd.notna(main_total):
        for _, r in fc_tot.iterrows():
            od = pd.to_numeric(r.get("over_odds"), errors="coerce")
            tl = pd.to_numeric(r.get("total_line"), errors="coerce")
            p_ov = pd.to_numeric(r.get("over_prob_devig"), errors="coerce")
            if pd.isna(od) or pd.isna(tl) or pd.isna(p_ov):
                continue
            if 1.40 <= float(od) <= 1.60 and float(tl) < float(main_total):
                z_alt = float(norm.ppf(np.clip(float(p_ov), 0.05, 0.95)))
                if (z_alt - z_main) > 0.10:
                    sigma_estimates.append(float(np.clip((float(main_total) - float(tl)) / (z_alt - z_main), 15.5, 21.5)))
    sigma_mkt = float(np.median(sigma_estimates)) if sigma_estimates else SIGMA_TOTAL
    mu_mkt_total = float(main_total) + z_main * sigma_mkt if pd.notna(main_total) else np.nan
    return sigma_mkt, mu_mkt_total


def calibrate_under_sigma(fc_tot: pd.DataFrame, main_total: float, main_under_devig: float) -> float:
    """Calibrate upper-tail implied total SD sigma_under from [1.40, 1.60] Under ladder (tl > main_total)."""
    z_main = float(norm.ppf(np.clip(main_under_devig, 0.05, 0.95)))
    sigma_estimates = []
    if fc_tot is not None and not fc_tot.empty and pd.notna(main_total):
        for _, r in fc_tot.iterrows():
            od = pd.to_numeric(r.get("under_odds"), errors="coerce")
            tl = pd.to_numeric(r.get("total_line"), errors="coerce")
            p_un = pd.to_numeric(r.get("under_prob_devig"), errors="coerce")
            if pd.isna(p_un):
                p_ov = pd.to_numeric(r.get("over_prob_devig"), errors="coerce")
                if pd.notna(p_ov):
                    p_un = 1.0 - float(p_ov)
            if pd.isna(od) or pd.isna(tl) or pd.isna(p_un):
                continue
            if 1.40 <= float(od) <= 1.60 and float(tl) > float(main_total):
                z_alt = float(norm.ppf(np.clip(float(p_un), 0.05, 0.95)))
                if (z_alt - z_main) > 0.10:
                    sigma_estimates.append(float(np.clip((float(tl) - float(main_total)) / (z_alt - z_main), 15.5, 22.5)))
    return float(np.median(sigma_estimates)) if sigma_estimates else SIGMA_TOTAL


def _compute_unbaked_active_share(p: dict, team_gp: int) -> float:
    """Fraction of a player's impact still baked into the team's blended current+prior rating."""
    w_prior = compute_prior_weight(team_gp)
    curr_gp = int(p.get("team_curr_gp", p.get("curr_gp", 0)))
    prev_gp = int(p.get("team_prev_gp", p.get("prev_gp", 0))) if p.get("same_prev_team", True) else 0
    curr_share = min(1.0, curr_gp / float(max(1, team_gp)))
    prior_share = min(1.0, prev_gp / 65.0)
    days_inactive = p.get("days_inactive")
    is_long_inactive = days_inactive is not None and float(days_inactive) > 35.0
    w_curr = (1.0 - w_prior - compute_recent_weight(team_gp)) if is_long_inactive else (1.0 - w_prior)
    return max(0.0, w_curr) * curr_share + w_prior * prior_share


def compute_active_share_injury_delta(out_list, team_gp):
    """Compute causal, replacement-adjusted injury point value ONLY for un-baked absences."""
    if not out_list or team_gp < 0:
        return 0.0
    total_deduction = 0.0
    for p in out_list:
        active_share = _compute_unbaked_active_share(p, team_gp)
        if active_share <= 0.0:
            continue
        ppg = float(p.get("ppg", 0.0))
        mpg = float(p.get("mpg", 0.0))
        if mpg >= 18.0 and ppg >= 10.0:
            raw_psv = min(3.2, max(0.5, (ppg - 8.0) * 0.14))
            total_deduction += raw_psv * active_share
    return min(5.5, total_deduction)


def compute_bilateral_injury_total_deduction(out_list, team_gp):
    """Compute active-share offensive scoring deduction for confirmed OUT rotation scorers."""
    if not out_list or team_gp < 0:
        return 0.0
    total_ded = 0.0
    for p in out_list:
        active_share = _compute_unbaked_active_share(p, team_gp)
        if active_share <= 0.0:
            continue
        ppg = float(p.get("ppg", 0.0))
        mpg = float(p.get("mpg", 0.0))
        if mpg >= 18.0 and ppg >= 12.0:
            raw_ded = min(2.2, max(0.3, (ppg - 11.0) * 0.10))
            total_ded += raw_ded * active_share
    return min(3.5, total_ded)


def normalize_player_name(name: str) -> str:
    """Unicode-fold, strip punctuation/generational suffixes, and canonicalize common first-name aliases."""
    if not name:
        return ""
    ascii_name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii").lower()
    cleaned = ascii_name.replace("-", " ")
    cleaned = re.sub(r"[.\"',]", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = cleaned.split()
    if len(tokens) >= 3 and len(tokens[0]) == 1 and len(tokens[1]) == 1:
        tokens = [tokens[0] + tokens[1], *tokens[2:]]
    while len(tokens) >= 2 and tokens[-1] in _SUFFIX_TOKENS:
        tokens.pop()
    if len(tokens) >= 2:
        tokens[0] = _FIRST_NAME_ALIASES.get(tokens[0], tokens[0])
    return " ".join(tokens)


def _latest_team_for_group(group: pd.DataFrame) -> str:
    """Resolve a player's latest TEAM_ABBREVIATION across a game-log group (chronologically via GAME_DATE)."""
    if "GAME_DATE" in group.columns:
        dates = pd.to_datetime(group["GAME_DATE"], errors="coerce")
        if dates.notna().any():
            return str(group.loc[dates.idxmax(), "TEAM_ABBREVIATION"])
    return str(group["TEAM_ABBREVIATION"].iloc[0])


def build_team_last_game_dates(p_logs_df: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """Return the latest valid GAME_DATE per TEAM_ABBREVIATION in player game logs."""
    if (
        p_logs_df is None
        or p_logs_df.empty
        or "GAME_DATE" not in p_logs_df.columns
        or "TEAM_ABBREVIATION" not in p_logs_df.columns
    ):
        return {}
    dates = pd.to_datetime(p_logs_df["GAME_DATE"], errors="coerce")
    valid = p_logs_df.loc[dates.notna(), ["TEAM_ABBREVIATION"]].copy()
    if valid.empty:
        return {}
    valid["_dt"] = dates[dates.notna()]
    return {
        str(tri): pd.Timestamp(dt_val)
        for tri, dt_val in valid.groupby("TEAM_ABBREVIATION")["_dt"].max().items()
    }


def build_player_stats_lookup(p_logs_df: pd.DataFrame) -> dict[str, dict]:
    """Precompute normalized player lookup dictionary from raw NBA player game logs."""
    if p_logs_df is None or p_logs_df.empty:
        return {}
    stats: dict[str, dict] = {}
    has_team_col = "TEAM_ABBREVIATION" in p_logs_df.columns
    has_date_col = "GAME_DATE" in p_logs_df.columns
    for p_name, group in p_logs_df.groupby("PLAYER_NAME"):
        p_key = normalize_player_name(str(p_name))
        if not p_key:
            continue
        team_gp_map = (
            {str(t): int(cnt) for t, cnt in group.groupby("TEAM_ABBREVIATION").size().items()}
            if has_team_col
            else {}
        )
        last_game_date = pd.NaT
        if has_date_col:
            dates = pd.to_datetime(group["GAME_DATE"], errors="coerce")
            if dates.notna().any():
                last_game_date = pd.Timestamp(dates.max())
        stats[p_key] = {
            "raw_name": str(p_name),
            "gp": int(len(group)),
            "min_sum": float(group["MIN"].sum()),
            "pts_sum": float(group["PTS"].sum()),
            "fga_sum": float(group["FGA"].sum()),
            "mpg": float(group["MIN"].mean()),
            "ppg": float(group["PTS"].mean()),
            "fga_pg": float(group["FGA"].mean()),
            "team": _latest_team_for_group(group),
            "team_gp_map": team_gp_map,
            "last_game_date": last_game_date,
        }
    return stats


def _find_player_entry(
    stats_dict: dict[str, dict],
    norm_target: str,
    target_tokens: list[str],
    team_tri: str | None,
    require_same_team_on_fallback: bool = True,
) -> dict | None:
    """Exact normalized match first, then collision-safe last-name + compatible first-name fallback."""
    if not stats_dict or not norm_target:
        return None
    if norm_target in stats_dict:
        return stats_dict[norm_target]
    if len(target_tokens) < 2:
        return None

    target_first, target_last = target_tokens[0], target_tokens[-1]
    candidates = []
    for k, v in stats_dict.items():
        k_tokens = k.split()
        if len(k_tokens) < 2 or k_tokens[-1] != target_last:
            continue
        if require_same_team_on_fallback and team_tri and v.get("team") != team_tri:
            continue
        k_first = k_tokens[0]
        if k_first == target_first or (
            min(len(k_first), len(target_first)) >= 3
            and (k_first.startswith(target_first) or target_first.startswith(k_first))
        ):
            candidates.append(v)

    if len(candidates) == 1:
        return candidates[0]
    if not require_same_team_on_fallback and len(candidates) > 1 and team_tri:
        team_filtered = [v for v in candidates if v.get("team") == team_tri]
        if len(team_filtered) == 1:
            return team_filtered[0]
    return None


def lookup_player_stats(
    player_name: str,
    team_tri: str | None,
    stats_curr: dict[str, dict],
    stats_prev: dict[str, dict],
    ref_date=None,
) -> dict:
    """Resolve current and prior season stats for a player with offseason-trade and suffix tolerance."""
    norm_target = normalize_player_name(player_name)
    target_tokens = norm_target.split()

    c = _find_player_entry(stats_curr, norm_target, target_tokens, team_tri, require_same_team_on_fallback=True)
    p = _find_player_entry(stats_prev, norm_target, target_tokens, team_tri, require_same_team_on_fallback=False)

    gp_c = c["gp"] if c else 0
    gp_p = p["gp"] if p else 0
    same_prev_team = bool(p and (not team_tri or p.get("team") == team_tri))
    if c:
        if team_tri:
            if "team_gp_map" in c:
                team_curr_gp = int(c["team_gp_map"].get(team_tri, 0))
            else:
                team_curr_gp = gp_c if c.get("team") == team_tri else 0
        else:
            team_curr_gp = gp_c
    else:
        team_curr_gp = 0

    if p:
        if team_tri:
            if "team_gp_map" in p:
                team_prev_gp = int(p["team_gp_map"].get(team_tri, 0))
            else:
                team_prev_gp = gp_p if p.get("team") == team_tri else 0
        else:
            team_prev_gp = gp_p
    else:
        team_prev_gp = 0

    days_inactive: int | None = None
    if c and pd.notna(c.get("last_game_date")):
        last_ts = pd.Timestamp(c["last_game_date"])
        ref_ts = pd.Timestamp(ref_date) if ref_date is not None and pd.notna(ref_date) else pd.NaT
        if pd.isna(ref_ts):
            valid_ref_dates = [
                pd.Timestamp(v["last_game_date"])
                for v in stats_curr.values()
                if pd.notna(v.get("last_game_date"))
            ]
            if valid_ref_dates:
                ref_ts = max(valid_ref_dates)
        if pd.notna(ref_ts):
            days_inactive = max(0, int((ref_ts - last_ts).days))

    if gp_c >= 15:
        return {
            "gp": gp_c,
            "curr_gp": gp_c,
            "team_curr_gp": team_curr_gp,
            "prev_gp": gp_p,
            "team_prev_gp": team_prev_gp,
            "same_prev_team": same_prev_team,
            "days_inactive": days_inactive,
            "mpg": c["mpg"],
            "ppg": c["ppg"],
            "fga": c["fga_pg"],
            "sample": "curr",
        }

    total_gp = gp_c + gp_p
    if total_gp == 0:
        return {
            "gp": 0,
            "curr_gp": 0,
            "team_curr_gp": 0,
            "prev_gp": 0,
            "team_prev_gp": 0,
            "same_prev_team": False,
            "days_inactive": None,
            "mpg": 0.0,
            "ppg": 0.0,
            "fga": 0.0,
            "sample": "none",
        }

    tot_min = (c["min_sum"] if c else 0.0) + (p["min_sum"] if p else 0.0)
    tot_pts = (c["pts_sum"] if c else 0.0) + (p["pts_sum"] if p else 0.0)
    tot_fga = (c["fga_sum"] if c else 0.0) + (p["fga_sum"] if p else 0.0)

    return {
        "gp": total_gp,
        "curr_gp": gp_c,
        "team_curr_gp": team_curr_gp,
        "prev_gp": gp_p,
        "team_prev_gp": team_prev_gp,
        "same_prev_team": same_prev_team,
        "days_inactive": days_inactive,
        "mpg": tot_min / total_gp,
        "ppg": tot_pts / total_gp,
        "fga": tot_fga / total_gp,
        "sample": f"blended({gp_c}+{gp_p})",
    }


def _player_raw_score(group: pd.DataFrame, min_weight: float = TOP_PLAYER_MIN_WEIGHT) -> float:
    """Compute per-game usage/scoring score with a mild minutes component."""
    fga = float(pd.to_numeric(group["FGA"], errors="coerce").fillna(0.0).mean())
    pts = float(pd.to_numeric(group["PTS"], errors="coerce").fillna(0.0).mean())
    mpg = (
        float(pd.to_numeric(group["MIN"], errors="coerce").fillna(0.0).mean())
        if "MIN" in group.columns
        else 0.0
    )
    return fga * 1.5 + pts + min_weight * mpg


def build_team_top_players(
    p_logs_curr: pd.DataFrame,
    p_logs_prev: pd.DataFrame | None = None,
    team_gp_by_tri: dict[str, int] | None = None,
    top_n: int = 3,
    k_vet: float = TOP_PLAYER_K_VET,
    k_rookie: float = TOP_PLAYER_K_ROOKIE,
    min_weight: float = TOP_PLAYER_MIN_WEIGHT,
    injuries_df: pd.DataFrame | None = None,
) -> dict[str, list[str]]:
    """Identify Top usage/scoring players per team using empirical-Bayes shrinkage and rehab/ghost guards."""
    team_gp_by_tri = team_gp_by_tri or {}
    curr_empty = p_logs_curr is None or p_logs_curr.empty
    prev_empty = p_logs_prev is None or p_logs_prev.empty
    if curr_empty and prev_empty:
        return {}

    prev_profiles: dict[str, tuple[str, str, int, float]] = {}
    prev_by_team: dict[str, dict[str, tuple[str, float]]] = {}
    all_tris: set[str] = set()
    if not prev_empty:
        for p_name, grp in p_logs_prev.groupby("PLAYER_NAME"):
            norm_k = normalize_player_name(str(p_name))
            if not norm_k:
                continue
            end_tri = _latest_team_for_group(grp)
            prev_gp = int(len(grp))
            p_raw = _player_raw_score(grp, min_weight=min_weight)
            prev_profiles[norm_k] = (str(p_name), end_tri, prev_gp, p_raw)
            prev_by_team.setdefault(end_tri, {})[norm_k] = (str(p_name), p_raw)
            all_tris.add(end_tri)

    curr_by_team: dict[str, dict[str, tuple[str, int, float, pd.Timestamp]]] = {}
    active_curr_norms: set[str] = set()
    inferred_team_gp: dict[str, int] = {}
    team_max_dates: dict[str, pd.Timestamp] = {}
    global_max_date = pd.NaT

    if not curr_empty:
        all_tris |= {str(x) for x in p_logs_curr["TEAM_ABBREVIATION"].dropna().unique()}
        has_date_col = "GAME_DATE" in p_logs_curr.columns
        has_gid_col = "GAME_ID" in p_logs_curr.columns
        if has_date_col:
            all_dates = pd.to_datetime(p_logs_curr["GAME_DATE"], errors="coerce")
            if all_dates.notna().any():
                global_max_date = pd.Timestamp(all_dates.max())

        for tri, t_curr in p_logs_curr.groupby("TEAM_ABBREVIATION"):
            tri_s = str(tri)
            if has_gid_col:
                inferred_team_gp[tri_s] = int(t_curr["GAME_ID"].nunique())
            else:
                inferred_team_gp[tri_s] = int(t_curr.groupby("PLAYER_NAME")["PTS"].count().max())
            if has_date_col:
                t_dates = pd.to_datetime(t_curr["GAME_DATE"], errors="coerce")
                if t_dates.notna().any():
                    team_max_dates[tri_s] = pd.Timestamp(t_dates.max())

        for p_name, grp in p_logs_curr.groupby("PLAYER_NAME"):
            norm_k = normalize_player_name(str(p_name))
            if not norm_k:
                continue
            active_curr_norms.add(norm_k)
            curr_tri = _latest_team_for_group(grp)
            curr_gp = int(len(grp))
            c_raw = _player_raw_score(grp, min_weight=min_weight)
            last_dt = pd.NaT
            if has_date_col:
                p_dates = pd.to_datetime(grp["GAME_DATE"], errors="coerce")
                if p_dates.notna().any():
                    last_dt = pd.Timestamp(p_dates.max())
            curr_by_team.setdefault(curr_tri, {})[norm_k] = (str(p_name), curr_gp, c_raw, last_dt)
            if norm_k in prev_profiles:
                prev_by_team.get(prev_profiles[norm_k][1], {}).pop(norm_k, None)

    # Migrate 0-curr-GP offseason acquisitions identified via live injuries_df off prior team's pool
    if injuries_df is not None and not injuries_df.empty and "player" in injuries_df.columns:
        for _, r in injuries_df.iterrows():
            inj_player = str(r.get("player", "") or "").strip()
            norm_k = normalize_player_name(inj_player)
            if not norm_k or norm_k in active_curr_norms or norm_k not in prev_profiles:
                continue
            raw_abbr = str(r.get("team_abbreviation", "") or "").strip().upper()
            inj_tri = raw_abbr if len(raw_abbr) == 3 else _TEAM_NAME_TO_TRI.get(str(r.get("team", "") or "").strip().lower(), "")
            if not inj_tri:
                continue
            p_name, prev_tri, _, p_raw = prev_profiles[norm_k]
            if inj_tri != prev_tri:
                prev_by_team.get(prev_tri, {}).pop(norm_k, None)
                prev_by_team.setdefault(inj_tri, {})[norm_k] = (inj_player or p_name, p_raw)
                all_tris.add(inj_tri)

    team_top_players: dict[str, list[str]] = {}
    for tri in sorted(all_tris):
        team_gp = int(team_gp_by_tri[tri]) if tri in team_gp_by_tri else inferred_team_gp.get(tri, 0)
        team_ref_dt = team_max_dates.get(tri, global_max_date)

        scored_rows: list[tuple[float, str]] = []
        for norm_k, (c_name, curr_gp, c_raw, last_dt) in curr_by_team.get(tri, {}).items():
            if (
                team_gp >= TOP_PLAYER_REHAB_MIN_TEAM_GP
                and pd.notna(team_ref_dt)
                and pd.notna(last_dt)
                and (team_ref_dt - last_dt).days > TOP_PLAYER_MAX_INACTIVE_DAYS
            ):
                continue
            prev_entry = prev_profiles.get(norm_k)
            if prev_entry is not None and prev_entry[2] > 0:
                alpha = curr_gp / (curr_gp + k_vet)
                score = alpha * c_raw + (1.0 - alpha) * prev_entry[3]
            else:
                score = c_raw * curr_gp / (curr_gp + k_rookie)
            if score > 0.0:
                scored_rows.append((score, c_name))

        if team_gp < TOP_PLAYER_ZERO_GP_MAX_TEAM_GP:
            w_zero = compute_prior_weight(team_gp)
            if w_zero > 0.0:
                for p_name, p_raw in prev_by_team.get(tri, {}).values():
                    score = p_raw * w_zero
                    if score > 0.0:
                        scored_rows.append((score, p_name))

        scored_rows.sort(key=lambda x: x[0], reverse=True)
        team_top_players[tri] = [name for _, name in scored_rows[:top_n]]

    return team_top_players


def build_team_schedule_dates(sched_raw: pd.DataFrame) -> dict[str, list]:
    """Build sorted unique regular-season/playoff Eastern game dates per tricode, excluding preseason/exhibition/postponed."""
    if sched_raw is None or sched_raw.empty:
        return {}
    df = sched_raw.copy()
    if "gameId" in df.columns:
        gid_s = df["gameId"].astype(str).str.strip()
        df = df[~gid_s.str.startswith(("001", "006"))]
    if "postponedStatus" in df.columns:
        df = df[df["postponedStatus"].astype(str).str.strip().str.upper() != "Y"]
    if "gameStatusText" in df.columns:
        status_l = df["gameStatusText"].astype(str).str.lower()
        df = df[~(status_l.str.contains("ppd", na=False) | status_l.str.contains("postponed", na=False))]
    if df.empty:
        return {}
    if "game_date_et" not in df.columns:
        df = df.assign(game_date_et=pd.to_datetime(df["gameDateEst"], errors="coerce").dt.date)
    df = df.dropna(subset=["game_date_et"])
    date_sets: dict[str, set] = {}
    for _, s_row in df.iterrows():
        g_date = s_row["game_date_et"]
        for tri in [s_row.get("homeTeam_teamTricode"), s_row.get("awayTeam_teamTricode")]:
            if tri and pd.notna(tri):
                date_sets.setdefault(str(tri), set()).add(g_date)
    return {tri: sorted(dset) for tri, dset in date_sets.items()}


def compute_rest_from_dates(team_schedule_dates: dict, team_tri: str, target_date_et) -> tuple[int, bool, bool]:
    """Compute rest_days, is_b2b, and is_3in4 strictly from prior schedule dates (< target_date_et)."""
    dates = team_schedule_dates.get(team_tri, [])
    prior_dates = [d for d in dates if d < target_date_et]
    if not prior_dates:
        return 3, False, False
    last_game_date = prior_dates[-1]
    days_diff = (target_date_et - last_game_date).days
    rest_days = max(0, days_diff - 1)
    is_b2b = rest_days == 0

    three_in_four_date = target_date_et - timedelta(days=3)
    recent_games = [d for d in prior_dates if d >= three_in_four_date]
    is_3in4 = len(recent_games) >= 2
    return rest_days, is_b2b, is_3in4


def _filter_team_injuries(injuries_df: pd.DataFrame, team_tri: str, full_name: str = "") -> pd.DataFrame:
    """Match team injury rows via canonical NBA tricode first, falling back to full team name."""
    if injuries_df is None or injuries_df.empty:
        return pd.DataFrame()
    mask = pd.Series(False, index=injuries_df.index)
    if "team_abbreviation" in injuries_df.columns:
        mask |= injuries_df["team_abbreviation"].astype(str).str.strip() == team_tri
    if "team" in injuries_df.columns:
        names = [full_name] if full_name else []
        if team_tri == "LAC" and "Los Angeles Clippers" not in names:
            names.append("Los Angeles Clippers")
            names.append("LA Clippers")
        if names:
            mask |= injuries_df["team"].astype(str).str.strip().isin(names)
    return injuries_df[mask]


def parse_injuries_for_team(
    t_inj: pd.DataFrame,
    team_tri: str,
    stats_curr: dict[str, dict],
    stats_prev: dict[str, dict],
    ref_date=None,
    game_date=None,
) -> tuple[list[dict], list[dict]]:
    """Split a team's injury report into structured OUT and Questionable/DTD player lists."""
    out_players: list[dict] = []
    q_players: list[dict] = []
    if t_inj is None or t_inj.empty:
        return out_players, q_players

    target_weekday = pd.Timestamp(game_date).strftime("%A").lower() if game_date is not None and pd.notna(game_date) else None

    for _, r in t_inj.iterrows():
        p_name = str(r["player"])
        stat = str(r["status"]).strip()
        stat_l = stat.lower()
        comment = str(r["comment"]).lower() if "comment" in t_inj.columns and pd.notna(r.get("comment")) else ""
        detail = str(r["detail"]).lower() if "detail" in t_inj.columns and pd.notna(r.get("detail")) else ""
        inj_type = str(r["injury_type"] or "") if "injury_type" in t_inj.columns and pd.notna(r.get("injury_type")) else ""

        is_explicit_out_stat = stat_l in ("out", "suspension", "suspended", "doubtful")
        is_probable = ("probable" in stat_l) or ("probable" in comment)
        is_explicit_q_stat = stat_l in ("questionable", "gtd")
        inj_type_blank = not inj_type.strip() or inj_type.strip().upper() == "N/A"
        detail_blank = not detail.strip() or detail.strip() == "n/a"

        if (
            not is_explicit_out_stat
            and not is_explicit_q_stat
            and inj_type_blank
            and detail_blank
            and _NON_INJURY_TX_RE.search(comment)
        ):
            continue

        p_stat = lookup_player_stats(p_name, team_tri, stats_curr, stats_prev, ref_date=ref_date)
        base_rec = {
            "name": p_name,
            "curr_gp": p_stat["curr_gp"],
            "team_curr_gp": p_stat["team_curr_gp"],
            "prev_gp": p_stat["prev_gp"],
            "team_prev_gp": p_stat["team_prev_gp"],
            "same_prev_team": p_stat["same_prev_team"],
            "days_inactive": p_stat["days_inactive"],
            "mpg": round(p_stat["mpg"], 1),
            "ppg": round(p_stat["ppg"], 1),
            "fga": round(p_stat["fga"], 1),
            "sample": p_stat["sample"],
        }

        has_out_comment = bool(_OUT_COMMENT_RE.search(comment))
        mentioned_weekdays = _WEEKDAY_RE.findall(comment) if has_out_comment else []
        stale_weekday_conflict = bool(
            target_weekday
            and stat_l == "day-to-day"
            and mentioned_weekdays
            and target_weekday not in mentioned_weekdays
            and not _DURABLE_OUT_RE.search(comment)
        )

        if is_explicit_out_stat or (
            not is_probable and not is_explicit_q_stat and has_out_comment and not stale_weekday_conflict
        ):
            out_players.append({**base_rec, "reason": inj_type or detail or stat or "Out"})
        elif not is_probable and (
            stat_l in ("day-to-day", "questionable", "gtd")
            or bool(_Q_COMMENT_RE.search(comment))
        ):
            q_players.append({**base_rec, "reason": comment[:60] or detail or stat})

    return out_players, q_players


def evaluate_sides_safety_gates(
    fav_is_road: bool,
    fav_b2b: bool,
    fav_3in4: bool,
    dog_rest: int,
    dog_tri: str = "OPP",
    fav_top_q=None,
    fav_top_out=None,
    fav_trend: str = "flat",
    fav_open: float = np.nan,
    fav_cdn_curr: float = np.nan,
    fav_spread: float = np.nan,
    fav_open_spread: float = np.nan,
    has_side_in_window: bool = True,
    fav_cdn_spread_curr: float = np.nan,
) -> list[str]:
    """Evaluate Stage 1 Sides safety disqualification gates."""
    reasons = []
    if fav_top_q:
        reasons.append(f"Top-2 Q ({', '.join(fav_top_q)})")
    if fav_top_out:
        reasons.append(f"Top-2 OUT ({', '.join(fav_top_out)})")
    if fav_b2b and fav_is_road:
        reasons.append("Road B2B")
    if fav_3in4 and dog_rest >= 2:
        reasons.append(f"3-in-4 schedule fatigue vs rested opponent ({dog_tri} {dog_rest}d rest)")
    if fav_spread is not None and pd.notna(fav_spread) and float(fav_spread) < -11.5:
        reasons.append(f"Blowout / backdoor-cover risk (Main Spread {float(fav_spread):+.1f} steeper than -11.5)")
    if fav_trend == "up":
        op_s = f"{fav_open:.3f}" if pd.notna(fav_open) else "N/A"
        cu_s = f"{fav_cdn_curr:.3f}" if pd.notna(fav_cdn_curr) else "N/A"
        reasons.append(f"Adverse line movement (CDN Open {op_s} -> {cu_s})")
    spread_curr_for_move = (
        fav_cdn_spread_curr
        if (fav_cdn_spread_curr is not None and pd.notna(fav_cdn_spread_curr))
        else fav_spread
    )
    if (
        spread_curr_for_move is not None
        and pd.notna(spread_curr_for_move)
        and fav_open_spread is not None
        and pd.notna(fav_open_spread)
        and round(float(spread_curr_for_move) - float(fav_open_spread), 6) >= 1.0
    ):
        reasons.append(
            f"Adverse spread movement (CDN Open {float(fav_open_spread):+.1f} -> {float(spread_curr_for_move):+.1f})"
        )
    if not has_side_in_window:
        reasons.append(f"No Football.com Favorite line available in [{ODDS_MIN:.2f} - {ODDS_MAX:.2f}]")
    return reasons


def evaluate_totals_safety_gates(
    home_tri: str = "HOME",
    away_tri: str = "AWAY",
    h_top_out=None,
    h_top_q=None,
    a_top_out=None,
    a_top_q=None,
    h_b2b: bool = False,
    a_b2b: bool = False,
    h_3in4: bool = False,
    a_3in4: bool = False,
    h_rest: int = 1,
    a_rest: int = 1,
    main_h_spread: float = 0.0,
    total_trend: str = "flat",
    has_over_in_window: bool = True,
    open_total: float = np.nan,
    open_over_odds: float = np.nan,
    main_total: float = np.nan,
    main_over_odds: float = np.nan,
    side: str = "over",
    has_under_in_window: bool = True,
    open_under_odds: float = np.nan,
    main_under_odds: float = np.nan,
) -> list[str]:
    """Evaluate Stage 1/2 Bilateral Totals safety disqualification gates for 'over' or 'under'.

    Note: Top-2 OUT/Q and B2B parameters are retained for caller compatibility but not
    hard-blocked here because bilateral active-share deductions and continuous B2B
    rest penalties are already priced into both Stage 1 and Stage 2 projections.
    """
    side_l = str(side or "over").strip().lower()
    reasons_totals = []
    if h_3in4 and a_rest >= 2:
        reasons_totals.append(f"{home_tri} 3-in-4 fatigue vs rested {away_tri} ({a_rest}d)")
    if a_3in4 and h_rest >= 2:
        reasons_totals.append(f"{away_tri} 3-in-4 fatigue vs rested {home_tri} ({h_rest}d)")
    if main_h_spread is not None and pd.notna(main_h_spread) and abs(float(main_h_spread)) > 11.5:
        reasons_totals.append(f"Blowout / 4Q garbage-time risk (Main Spread {float(main_h_spread):+.1f})")

    if side_l == "under":
        if total_trend == "up":
            op_t = f"{open_total:.1f}" if pd.notna(open_total) else "N/A"
            op_u = f"{open_under_odds:.2f}" if pd.notna(open_under_odds) else "N/A"
            mn_t = f"{main_total:.1f}" if pd.notna(main_total) else "N/A"
            mn_u = f"{main_under_odds:.2f}" if pd.notna(main_under_odds) else "N/A"
            reasons_totals.append(f"Adverse total movement for Under (Open {op_t} @ {op_u} -> {mn_t} @ {mn_u})")
        if not has_under_in_window:
            reasons_totals.append(
                f"No Football.com Alternate Under available in [{ODDS_MIN_TOTALS:.2f} - {ODDS_MAX_TOTALS:.2f}]"
            )
    else:
        if h_3in4 and a_3in4:
            reasons_totals.append("Bilateral 3-in-4 schedule congestion")
        if total_trend == "down":
            op_t = f"{open_total:.1f}" if pd.notna(open_total) else "N/A"
            op_o = f"{open_over_odds:.2f}" if pd.notna(open_over_odds) else "N/A"
            mn_t = f"{main_total:.1f}" if pd.notna(main_total) else "N/A"
            mn_o = f"{main_over_odds:.2f}" if pd.notna(main_over_odds) else "N/A"
            reasons_totals.append(f"Adverse total movement (Open {op_t} @ {op_o} -> {mn_t} @ {mn_o})")
        if not has_over_in_window:
            reasons_totals.append(
                f"No Football.com Alternate Over available in [{ODDS_MIN_TOTALS:.2f} - {ODDS_MAX_TOTALS:.2f}]"
            )
    return reasons_totals


def classify_total_trend(main_total: float, open_total: float, main_over_odds: float, open_over_odds: float) -> str:
    """Classify Main Total line movement ('up', 'down', 'flat') with no ±0.5-point dead zone."""
    if pd.isna(main_total) or pd.isna(open_total) or float(open_total) <= 0:
        return "flat"
    total_diff = round(float(main_total) - float(open_total), 6)
    if pd.notna(main_over_odds) and pd.notna(open_over_odds):
        over_odds_diff = round(float(main_over_odds) - float(open_over_odds), 6)
    else:
        over_odds_diff = 0.0

    if total_diff <= -1.0 or (total_diff <= -0.5 and over_odds_diff >= -0.02) or (abs(total_diff) < 0.5 and over_odds_diff > 0.04):
        return "down"
    if total_diff >= 1.0 or (total_diff >= 0.5 and over_odds_diff <= 0.02) or (abs(total_diff) < 0.5 and over_odds_diff < -0.04):
        return "up"
    return "flat"


def select_fc_main_spread_row(fc_sp: pd.DataFrame) -> pd.DataFrame:
    """Select the canonical main Handicap row from Football.com spread lines."""
    if fc_sp is None or fc_sp.empty:
        return pd.DataFrame()
    work = fc_sp.copy()
    if "is_main_line" in work.columns:
        flagged = work[work["is_main_line"].eq(True)]
        if not flagged.empty:
            return flagged.head(1)
    work["_ho"] = pd.to_numeric(work.get("home_odds"), errors="coerce")
    work["_ao"] = pd.to_numeric(work.get("away_odds"), errors="coerce")
    valid = work.dropna(subset=["_ho", "_ao"]).copy()
    if valid.empty:
        return work.head(1)
    valid["_diff"] = (valid["_ho"] - valid["_ao"]).abs()
    return valid.sort_values("_diff", ascending=True).head(1)


def select_fc_main_total_row(fc_tot: pd.DataFrame) -> pd.DataFrame:
    """Select the canonical 50/50 main Over/Under row from Football.com total lines."""
    if fc_tot is None or fc_tot.empty:
        return pd.DataFrame()
    work = fc_tot.copy()
    if "is_main_line" in work.columns:
        flagged = work[work["is_main_line"].eq(True)]
        if not flagged.empty:
            return flagged.head(1)
    work["_oo"] = pd.to_numeric(work.get("over_odds"), errors="coerce")
    work["_uo"] = pd.to_numeric(work.get("under_odds"), errors="coerce")
    valid = work.dropna(subset=["_oo", "_uo"]).copy()
    if valid.empty:
        return work.head(1)
    valid["_diff"] = (valid["_oo"] - valid["_uo"]).abs()
    return valid.sort_values("_diff", ascending=True).head(1)


def aggregate_cdn_odds_for_game(g_cdn: pd.DataFrame | None, power_devig_fn=None) -> dict[str, float]:
    """Deduplicate per book and aggregate NBA CDN 2-way odds and median spreads identically across Stages 1 & 2."""
    if power_devig_fn is None:
        from nba_toolkit import NBAClient
        power_devig_fn = NBAClient._power_devig

    out: dict[str, Any] = {
        "home_probs_cdn": [],
        "away_probs_cdn": [],
        "cdn_ho_curr": np.nan,
        "cdn_ao_curr": np.nan,
        "avg_ho_open": np.nan,
        "avg_ao_open": np.nan,
        "cdn_h_spread_curr": np.nan,
        "cdn_a_spread_curr": np.nan,
        "avg_h_open_spread": np.nan,
        "avg_a_open_spread": np.nan,
    }
    if g_cdn is None or g_cdn.empty:
        return out

    work = g_cdn.copy()
    work["odds_num"] = pd.to_numeric(work.get("odds"), errors="coerce")
    work["open_odds_num"] = pd.to_numeric(work.get("opening_odds"), errors="coerce")
    work["spread_num"] = pd.to_numeric(work.get("spread"), errors="coerce")
    work["open_spread_num"] = pd.to_numeric(work.get("opening_spread"), errors="coerce")
    dedup_cols = [c for c in ("market", "book", "type") if c in work.columns]
    if dedup_cols:
        work = work.drop_duplicates(subset=dedup_cols, keep="first")

    two_way = work[work["market"] == "2way"] if "market" in work.columns else pd.DataFrame()
    spread_m = work[work["market"] == "spread"] if "market" in work.columns else pd.DataFrame()

    ho_list, ao_list, ho_open_list, ao_open_list = [], [], [], []
    if not two_way.empty and "book" in two_way.columns:
        for _, b_df in two_way.groupby("book", sort=False):
            h_row = b_df[b_df["type"] == "home"]
            a_row = b_df[b_df["type"] == "away"]
            if not h_row.empty and not a_row.empty:
                ho = h_row.iloc[0]["odds_num"]
                ao = a_row.iloc[0]["odds_num"]
                if pd.notna(ho) and pd.notna(ao) and float(ho) > 1.0 and float(ao) > 1.0:
                    p_h_d, p_a_d = power_devig_fn(float(ho), float(ao))
                    out["home_probs_cdn"].append(p_h_d)
                    out["away_probs_cdn"].append(p_a_d)
                    ho_list.append(float(ho))
                    ao_list.append(float(ao))
                    h_op = h_row.iloc[0]["open_odds_num"]
                    a_op = a_row.iloc[0]["open_odds_num"]
                    if pd.notna(h_op) and float(h_op) > 1.0:
                        ho_open_list.append(float(h_op))
                    if pd.notna(a_op) and float(a_op) > 1.0:
                        ao_open_list.append(float(a_op))

    h_sp_list, a_sp_list, h_open_sp_list, a_open_sp_list = [], [], [], []
    if not spread_m.empty and "book" in spread_m.columns:
        for _, b_df in spread_m.groupby("book", sort=False):
            h_row = b_df[b_df["type"] == "home"]
            a_row = b_df[b_df["type"] == "away"]
            if not h_row.empty and pd.notna(h_row.iloc[0]["spread_num"]):
                h_sp_list.append(float(h_row.iloc[0]["spread_num"]))
            if not a_row.empty and pd.notna(a_row.iloc[0]["spread_num"]):
                a_sp_list.append(float(a_row.iloc[0]["spread_num"]))
            if not h_row.empty and pd.notna(h_row.iloc[0]["open_spread_num"]):
                h_open_sp_list.append(float(h_row.iloc[0]["open_spread_num"]))
            if not a_row.empty and pd.notna(a_row.iloc[0]["open_spread_num"]):
                a_open_sp_list.append(float(a_row.iloc[0]["open_spread_num"]))

    out["cdn_ho_curr"] = float(np.mean(ho_list)) if ho_list else np.nan
    out["cdn_ao_curr"] = float(np.mean(ao_list)) if ao_list else np.nan
    out["avg_ho_open"] = float(np.mean(ho_open_list)) if ho_open_list else np.nan
    out["avg_ao_open"] = float(np.mean(ao_open_list)) if ao_open_list else np.nan
    out["cdn_h_spread_curr"] = float(np.median(h_sp_list)) if h_sp_list else np.nan
    out["cdn_a_spread_curr"] = float(np.median(a_sp_list)) if a_sp_list else np.nan
    out["avg_h_open_spread"] = float(np.median(h_open_sp_list)) if h_open_sp_list else np.nan
    out["avg_a_open_spread"] = float(np.median(a_open_sp_list)) if a_open_sp_list else np.nan
    return out


def resolve_fc_side_opening_fallback(g_fc: pd.DataFrame | None) -> dict[str, float]:
    """Extract snapshotted Football.com 2-way and main-spread opening anchors if stored."""
    res = {
        "fc_open_ho": np.nan,
        "fc_open_ao": np.nan,
        "fc_open_h_spread": np.nan,
        "fc_open_a_spread": np.nan,
    }
    if g_fc is None or g_fc.empty or "market" not in g_fc.columns:
        return res
    fc_tw = g_fc[g_fc["market"] == "2way"]
    if not fc_tw.empty:
        ho_op = pd.to_numeric(fc_tw.iloc[0].get("open_home_odds"), errors="coerce")
        ao_op = pd.to_numeric(fc_tw.iloc[0].get("open_away_odds"), errors="coerce")
        if pd.notna(ho_op) and float(ho_op) > 1.0:
            res["fc_open_ho"] = float(ho_op)
        if pd.notna(ao_op) and float(ao_op) > 1.0:
            res["fc_open_ao"] = float(ao_op)
    fc_sp = g_fc[g_fc["market"] == "spread"]
    fc_sp_main = select_fc_main_spread_row(fc_sp)
    if not fc_sp_main.empty:
        h_sp_op = pd.to_numeric(fc_sp_main.iloc[0].get("open_home_spread"), errors="coerce")
        a_sp_op = pd.to_numeric(fc_sp_main.iloc[0].get("open_away_spread"), errors="coerce")
        if pd.notna(h_sp_op):
            res["fc_open_h_spread"] = float(h_sp_op)
        if pd.notna(a_sp_op):
            res["fc_open_a_spread"] = float(a_sp_op)
    return res


def infer_favorite_from_spread(avg_h_spread: float, sigma_margin: float = SIGMA_MARGIN) -> tuple[float, float]:
    """Infer (p_home_devig, p_away_devig) from main home spread when 2-way moneyline odds are unavailable."""
    if avg_h_spread is None or pd.isna(avg_h_spread) or float(avg_h_spread) == 0.0:
        return 0.5, 0.5
    p_h = float(norm.cdf(-float(avg_h_spread) / float(sigma_margin)))
    return p_h, 1.0 - p_h
