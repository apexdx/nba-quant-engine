"""Symmetric Market-Anchored NBA Match Winner & Margin Engine (Phase 2).

Synthesizes the empirically validated Phase 1 / Phase 1.5 components:
- Un-damped decoupled-prior Bayesian Ridge SOS Off/Def/Pace + adaptive league HCA
- Shrunk team-specific HCA
- Causal player-impact injury shock (Hollinger GameScore + team-adjusted PM * recency-weighted baked share)
  with symmetrical OUT (1.0x), Q (0.50x mean shift + 0.25x delta^2 variance), and guarded incoming/returning credit
- Validated fatigue (B2B, 3-in-4, road trip) and structural Four Factors (TOV%, OREB%, FTr)
- Exact symmetric Football.com market-margin calibration and era-adaptive sigma fallback
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from pipeline_common import SIGMA_MARGIN, normalize_player_name
from validation.data_loader import build_canonical_games_df, prepare_player_logs_df
from validation.margin_models import (
    RidgeModelConfig,
    _build_prior_season_summary,
    _player_impact_pts,
    solve_asymmetric_ridge,
    solve_symmetric_pace_ridge,
)


@dataclass(frozen=True)
class WinnerModelParams:
    """Empirically fitted parameters from Phase 1 / Phase 1.5 multi-season validation (2022-26)."""

    half_life_days: float = 60.0
    lam_zero: float = 4.0
    lam_prior0: float = 10.0
    prior_decay_games: float = 35.0
    lam_hca: float = 8.0
    lam_pace_zero: float = 4.0
    lam_pace_prior0: float = 12.0
    lam_ff_zero: float = 6.0
    lam_ff_prior0: float = 16.0
    prior_reversion: float = 0.65
    prior_pace_reversion: float = 0.70
    prior_ff_reversion: float = 0.55
    team_hca_shrink_games: float = 80.0
    # Injury & roster shock
    beta_inj: float = 1.50
    beta_ret: float = 0.64
    p_play_q: float = 0.50
    max_player_inj_pts: float = 6.0
    max_team_inj_pts: float = 10.0
    # Validated contextual weights (per raw unit, fitted on 2023-26 out-of-sample residuals)
    w_rest_diff: float = 0.05
    w_b2b_diff: float = 1.75
    w_three_in_four_diff: float = 0.39
    w_away_road_fatigue: float = 0.25
    road_fatigue_center: float = 1.10
    w_tov_edge: float = 21.5
    w_oreb_edge: float = 6.3
    w_ftr_edge: float = 15.4
    w_team_hca: float = 0.85
    # Market anchoring
    anchor_alpha: float = 0.25
    max_raw_residual_pts: float = 10.0


def extract_probable_player_names(t_inj: pd.DataFrame | None) -> set[str]:
    """Extract normalized names of players explicitly listed as Probable on ESPN's live injury feed."""
    if t_inj is None or t_inj.empty:
        return set()
    prob_names: set[str] = set()
    for _, r in t_inj.iterrows():
        p_name = str(r.get("player", "") or "")
        stat_l = str(r.get("status", "") or "").strip().lower()
        comment_l = str(r.get("comment", "") or "").strip().lower() if pd.notna(r.get("comment")) else ""
        if "probable" in stat_l or "probable" in comment_l:
            k = normalize_player_name(p_name)
            if k:
                prob_names.add(k)
    return prob_names


def calibrate_symmetric_market_margin(
    p_home_ml: float,
    home_main_spread: float | None,
    p_home_sp: float = 0.50,
    fallback_sigma: float = SIGMA_MARGIN,
) -> tuple[float, float]:
    """Symmetrically calibrate market-implied (mu_mkt_home, sigma_mkt) for both Home and Away favorites.

    Conventions:
    - `home_main_spread` is the Home team's handicap (e.g. -5.5 if Home is favored, +5.5 if Away is favored).
    - `mu_mkt_home > 0` means Home is market favorite; `mu_mkt_home < 0` means Away is market favorite.
    - Identity: z_ml = mu_mkt / sigma_mkt, z_sp = (mu_mkt + S_H) / sigma_mkt => sigma_mkt = -S_H / (z_ml - z_sp).
    """
    p_ml = float(np.clip(float(p_home_ml), 0.02, 0.98))
    z_ml = float(norm.ppf(p_ml))
    fb_sigma = float(np.clip(fallback_sigma, 11.5, 16.5))

    has_sp = home_main_spread is not None and pd.notna(home_main_spread) and abs(float(home_main_spread)) >= 1.5
    if not has_sp:
        return float(z_ml * fb_sigma), fb_sigma

    s_h = float(home_main_spread)
    p_sp = float(np.clip(float(p_home_sp) if pd.notna(p_home_sp) else 0.50, 0.05, 0.95))
    z_sp = float(norm.ppf(p_sp))
    denom = z_ml - z_sp

    # Require matching sign (-s_h and denom must share sign and have enough separation)
    if abs(denom) > 0.12 and (-s_h * denom) > 0.0:
        sigma_mkt = float(np.clip(-s_h / denom, 12.0, 16.5))
    else:
        sigma_mkt = fb_sigma

    mu_mkt_home = -s_h + z_sp * sigma_mkt
    return float(mu_mkt_home), float(sigma_mkt)


def build_live_team_and_player_state(
    games_curr_raw: pd.DataFrame,
    games_prev_raw: pd.DataFrame,
    plogs_curr_raw: pd.DataFrame,
    plogs_prev_raw: pd.DataFrame,
    curr_season_str: str,
    prev_season_str: str,
    as_of_date: pd.Timestamp | None = None,
    params: WinnerModelParams | None = None,
) -> dict[str, Any]:
    """Fit current-date SOS Off/Def/Pace, Four Factors, Team HCA, era sigma, and player-impact lookups.

    Strictly causal: filters current-season games and player logs to `game_date < as_of_date` when `as_of_date`
    is provided (defaulting to tomorrow ET so all already-completed NBA games are included).
    """
    params = params or WinnerModelParams()
    cfg = RidgeModelConfig(
        half_life_days=params.half_life_days,
        lambda_zero=params.lam_zero,
        lambda_prior0=params.lam_prior0,
        prior_decay_games=params.prior_decay_games,
        lambda_hca_v2=params.lam_hca,
        prior_reversion=params.prior_reversion,
        prior_pace_reversion=params.prior_pace_reversion,
        prior_ff_reversion=params.prior_ff_reversion,
        team_hca_shrink_games=params.team_hca_shrink_games,
        max_player_inj_pts_v2=params.max_player_inj_pts,
        max_team_inj_pts_v2=params.max_team_inj_pts,
    )

    g_prev = (
        games_prev_raw.copy()
        if (games_prev_raw is not None and not games_prev_raw.empty and "home_tid" in games_prev_raw.columns)
        else build_canonical_games_df(games_prev_raw, season=prev_season_str)
    )
    g_curr = (
        games_curr_raw.copy()
        if (games_curr_raw is not None and not games_curr_raw.empty and "home_tid" in games_curr_raw.columns)
        else build_canonical_games_df(games_curr_raw, season=curr_season_str)
    )
    p_prev = (
        plogs_prev_raw.copy()
        if (plogs_prev_raw is not None and not plogs_prev_raw.empty and "gmsc" in plogs_prev_raw.columns)
        else prepare_player_logs_df(plogs_prev_raw, season=prev_season_str)
    )
    p_curr = (
        plogs_curr_raw.copy()
        if (plogs_curr_raw is not None and not plogs_curr_raw.empty and "gmsc" in plogs_curr_raw.columns)
        else prepare_player_logs_df(plogs_curr_raw, season=curr_season_str)
    )

    if as_of_date is not None:
        cutoff = pd.Timestamp(as_of_date).tz_localize(None) if pd.Timestamp(as_of_date).tzinfo else pd.Timestamp(as_of_date)
        if not g_curr.empty:
            g_curr = g_curr[g_curr["game_date"] < cutoff].copy().reset_index(drop=True)
        if not p_curr.empty:
            p_curr = p_curr[p_curr["game_date"] < cutoff].copy().reset_index(drop=True)
        ref_date = cutoff
    else:
        max_dt = g_curr["game_date"].max() if not g_curr.empty else pd.Timestamp.now().normalize()
        ref_date = pd.Timestamp(max_dt) + pd.Timedelta(days=1)

    tid_set: set[int] = set()
    for gdf in (g_prev, g_curr):
        if gdf is not None and not gdf.empty:
            tid_set.update(int(x) for x in gdf["home_tid"].unique())
            tid_set.update(int(x) for x in gdf["away_tid"].unique())
    team_ids = sorted(tid_set)
    tid_to_idx = {tid: i for i, tid in enumerate(team_ids)}
    n_teams = len(team_ids)

    prior_summary = _build_prior_season_summary(g_prev, p_prev, team_ids, cfg)

    prior_off = params.prior_reversion * prior_summary["sos_off"]
    prior_def = params.prior_reversion * prior_summary["sos_def"]
    prior_mu = float(prior_summary["sos_mu"])
    prior_hca = 0.75 * float(prior_summary["sos_hca"]) + 0.25 * 2.0
    prior_pace_mu = float(prior_summary["sos_pace_mu"])
    prior_pace_r = params.prior_pace_reversion * prior_summary["sos_pace"]
    prior_ff = {
        k: (params.prior_ff_reversion * v[0], params.prior_ff_reversion * v[1], float(v[2]))
        for k, v in prior_summary["ff"].items()
    }

    # Count current games per team, team recency weight sums, margins/36, and road streaks
    team_gp = np.zeros(n_teams, dtype=int)
    team_w_sums = np.zeros(n_teams, dtype=float)
    team_margins: dict[int, list[float]] = {tid: [] for tid in team_ids}
    team_road_streak: dict[int, int] = {tid: 0 for tid in team_ids}

    th_h_sum = 0.5 * prior_summary["team_hca_home_sum"].copy()
    th_h_n = 0.5 * prior_summary["team_hca_home_n"].copy()
    th_a_sum = 0.5 * prior_summary["team_hca_away_sum"].copy()
    th_a_n = 0.5 * prior_summary["team_hca_away_n"].copy()

    if n_teams > 0 and g_curr is not None and not g_curr.empty:
        gc = g_curr[g_curr["home_tid"].isin(tid_to_idx) & g_curr["away_tid"].isin(tid_to_idx)].sort_values(["game_date", "game_id"])
        h_arr = gc["home_tid"].map(tid_to_idx).to_numpy(dtype=int)
        a_arr = gc["away_tid"].map(tid_to_idx).to_numpy(dtype=int)
        dt_days = np.maximum(0.0, (ref_date - gc["game_date"]).dt.days.to_numpy(dtype=float))
        w = np.power(0.5, dt_days / float(params.half_life_days))

        for hi, ai, wi, row in zip(h_arr, a_arr, w, gc.itertuples(index=False)):
            team_gp[hi] += 1
            team_gp[ai] += 1
            team_w_sums[hi] += float(wi)
            team_w_sums[ai] += float(wi)
            net_h = float(row.home_ortg) - float(row.away_ortg)
            th_h_sum[hi] += net_h
            th_h_n[hi] += 1.0
            th_a_sum[ai] += -net_h
            th_a_n[ai] += 1.0
            team_margins[int(row.home_tid)].append(float(row.home_margin))
            team_margins[int(row.away_tid)].append(-float(row.home_margin))
            team_road_streak[int(row.home_tid)] = 0
            team_road_streak[int(row.away_tid)] = team_road_streak.get(int(row.away_tid), 0) + 1

        lam_prior_vec = params.lam_prior0 * np.maximum(0.0, 1.0 - team_gp / float(params.prior_decay_games))
        lam_prior_pace = params.lam_pace_prior0 * np.maximum(0.0, 1.0 - team_gp / float(params.prior_decay_games))
        lam_prior_ff = params.lam_ff_prior0 * np.maximum(0.0, 1.0 - team_gp / float(params.prior_decay_games))

        _, hca_fit, off_r, def_r = solve_asymmetric_ridge(
            h_arr, a_arr,
            gc["home_ortg"].to_numpy(dtype=float),
            gc["away_ortg"].to_numpy(dtype=float),
            w, n_teams, prior_off, prior_def, prior_mu, prior_hca,
            lam_team=params.lam_zero, lam_hca=params.lam_hca, lam_prior_vec=lam_prior_vec,
        )
        pace_mu, pace_r = solve_symmetric_pace_ridge(
            h_arr, a_arr, gc["pace"].to_numpy(dtype=float), w, n_teams,
            prior_pace_r, prior_pace_mu, lam_team=params.lam_pace_zero, lam_prior_vec=lam_prior_pace,
        )
        ff_solved: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for k, ch, ca in [
            ("efg", "home_efg", "away_efg"),
            ("tov", "home_tov_pct", "away_tov_pct"),
            ("oreb", "home_oreb_pct", "away_oreb_pct"),
            ("ftr", "home_ftr", "away_ftr"),
        ]:
            po_f, pd_f, pm_f = prior_ff[k]
            _, _, o_f, d_f = solve_asymmetric_ridge(
                h_arr, a_arr,
                gc[ch].to_numpy(dtype=float),
                gc[ca].to_numpy(dtype=float),
                w, n_teams, po_f, pd_f, pm_f, 0.0,
                lam_team=params.lam_ff_zero, lam_hca=params.lam_ff_prior0, lam_prior_vec=lam_prior_ff,
            )
            ff_solved[k] = (o_f, d_f)
    else:
        lam_prior_vec = np.full(n_teams, params.lam_prior0, dtype=float)
        lam_prior_pace = np.full(n_teams, params.lam_pace_prior0, dtype=float)
        lam_prior_ff = np.full(n_teams, params.lam_ff_prior0, dtype=float)
        scale0 = lam_prior_vec / np.maximum(1e-9, lam_prior_vec + params.lam_zero)
        hca_fit = prior_hca
        off_r = scale0 * prior_off
        def_r = scale0 * prior_def
        pace_mu = prior_pace_mu
        pace_r = (lam_prior_pace / np.maximum(1e-9, lam_prior_pace + params.lam_pace_zero)) * prior_pace_r
        ff_solved = {
            k: (
                (lam_prior_ff / np.maximum(1e-9, lam_prior_ff + params.lam_ff_zero)) * prior_ff[k][0],
                (lam_prior_ff / np.maximum(1e-9, lam_prior_ff + params.lam_ff_zero)) * prior_ff[k][1],
            )
            for k in ("efg", "tov", "oreb", "ftr")
        }

    eff_n_hca = np.minimum(th_h_n, th_a_n)
    raw_team_hca = np.where(
        eff_n_hca > 0.0,
        0.5 * ((th_h_sum / np.maximum(1e-9, th_h_n)) - (th_a_sum / np.maximum(1e-9, th_a_n))) - hca_fit,
        0.0,
    )
    shrunk_team_hca = raw_team_hca * (eff_n_hca / (eff_n_hca + params.team_hca_shrink_games))

    # Era-adaptive sigma fallback: sqrt(1 - R^2_model) * trailing_800_raw_margin_sd (R^2 ~= 0.248 => factor 0.867)
    recent_margins = []
    if g_prev is not None and not g_prev.empty:
        recent_margins.extend(g_prev["home_margin"].to_numpy(dtype=float).tolist())
    if g_curr is not None and not g_curr.empty:
        recent_margins.extend(g_curr["home_margin"].to_numpy(dtype=float).tolist())
    if len(recent_margins) >= 50:
        tail_sd = float(np.std(recent_margins[-800:], ddof=1))
        sigma_era = float(np.clip(0.867 * tail_sd, 12.5, 16.5))
    else:
        sigma_era = SIGMA_MARGIN

    # Build current-season player_state + normalized name -> player_id mapping
    player_state: dict[int, dict[str, Any]] = {}
    name_to_pids: dict[str, set[int]] = {}
    team_roster_pids: dict[int, set[int]] = {tid: set() for tid in team_ids}

    if p_prev is not None and not p_prev.empty:
        for row in p_prev[["player_id", "player_name"]].drop_duplicates().itertuples(index=False):
            nk = normalize_player_name(str(row.player_name))
            if nk:
                name_to_pids.setdefault(nk, set()).add(int(row.player_id))

    if p_curr is not None and not p_curr.empty:
        for row in p_curr.sort_values(["game_date", "game_id"]).itertuples(index=False):
            pid = int(row.player_id)
            tid = int(row.team_id)
            nk = normalize_player_name(str(row.player_name))
            if nk:
                name_to_pids.setdefault(nk, set()).add(pid)
            if tid in team_roster_pids:
                team_roster_pids[tid].add(pid)
            st = player_state.get(pid)
            if st is None:
                st = {
                    "player_name": str(row.player_name),
                    "latest_tid": tid,
                    "last_date": row.game_date,
                    "all_min": 0.0,
                    "all_gmsc": 0.0,
                    "all_pm": 0.0,
                    "team_gp": {},
                    "team_min": {},
                    "team_pts": {},
                    "team_dates": {},
                }
                player_state[pid] = st
            st["latest_tid"] = tid
            st["last_date"] = row.game_date
            st["all_min"] += float(row.min)
            st["all_gmsc"] += float(row.gmsc)
            st["all_pm"] += float(row.plus_minus)
            st["team_gp"][tid] = st["team_gp"].get(tid, 0) + 1
            st["team_min"][tid] = st["team_min"].get(tid, 0.0) + float(row.min)
            st["team_pts"][tid] = st["team_pts"].get(tid, 0.0) + float(row.pts)
            st["team_dates"].setdefault(tid, []).append(row.game_date)

    team_avg_margin_36 = {
        tid: (float(np.mean(ms)) * 0.75 if ms else 0.0)
        for tid, ms in team_margins.items()
    }

    return {
        "ref_date": ref_date,
        "params": params,
        "cfg": cfg,
        "team_ids": team_ids,
        "tid_to_idx": tid_to_idx,
        "team_gp": team_gp,
        "team_w_sums": team_w_sums,
        "lam_prior_vec": lam_prior_vec,
        "off_r": off_r,
        "def_r": def_r,
        "hca_fit": float(hca_fit),
        "pace_mu": float(pace_mu),
        "pace_r": pace_r,
        "ff_solved": ff_solved,
        "shrunk_team_hca": shrunk_team_hca,
        "sigma_era": sigma_era,
        "team_road_streak": team_road_streak,
        "team_avg_margin_36": team_avg_margin_36,
        "team_roster_pids": team_roster_pids,
        "player_state": player_state,
        "player_prev": prior_summary["player_prev"],
        "name_to_pids": name_to_pids,
    }


def _resolve_pid_for_team(
    raw_name: str,
    team_id: int,
    state: dict[str, Any],
) -> int | None:
    """Resolve an ESPN player name to NBA player_id, preferring players associated with `team_id`."""
    nk = normalize_player_name(raw_name)
    if not nk:
        return None
    cand_pids = state["name_to_pids"].get(nk)
    if not cand_pids:
        return None
    if len(cand_pids) == 1:
        return next(iter(cand_pids))
    # Prefer player whose latest_tid or prev team_id matches team_id
    for pid in cand_pids:
        st = state["player_state"].get(pid)
        if st is not None and (st["latest_tid"] == team_id or team_id in st["team_gp"]):
            return pid
    for pid in cand_pids:
        pp = state["player_prev"].get(pid)
        if pp is not None and pp["team_id"] == team_id:
            return pid
    return next(iter(cand_pids))


def compute_live_team_injury_shock(
    team_id: int,
    out_players: list[dict[str, Any]],
    q_players: list[dict[str, Any]],
    probable_norm_names: set[str],
    state: dict[str, Any],
) -> dict[str, Any]:
    """Compute causal OUT loss, Q expected loss & variance, and guarded returning/traded credit for one team."""
    params: WinnerModelParams = state["params"]
    cfg: RidgeModelConfig = state["cfg"]
    tid_to_idx = state["tid_to_idx"]
    ref_date: pd.Timestamp = state["ref_date"]

    if team_id not in tid_to_idx:
        return {
            "mu_out_loss": 0.0,
            "mu_q_loss": 0.0,
            "mu_ret_credit": 0.0,
            "q_var": 0.0,
            "max_q_impact": 0.0,
            "out_details": [],
            "q_details": [],
            "ret_details": [],
        }

    idx = tid_to_idx[team_id]
    team_gp = int(state["team_gp"][idx])
    team_w_sum = float(state["team_w_sums"][idx])
    lam_prior_team = float(state["lam_prior_vec"][idx])
    team_m36 = float(state["team_avg_margin_36"].get(team_id, 0.0))
    denom = max(1e-9, team_w_sum + lam_prior_team + params.lam_zero)

    def _baked_share(st: dict[str, Any] | None, prev_p: dict[str, Any] | None) -> float:
        p_dates = st["team_dates"].get(team_id, []) if st is not None else []
        if p_dates:
            dt_days = np.maximum(0.0, np.array([(ref_date - d).days for d in p_dates], dtype=float))
            p_w = float(np.sum(np.power(0.5, dt_days / float(params.half_life_days))))
        else:
            p_w = 0.0
        same_prev = prev_p is not None and prev_p["team_id"] == team_id
        prev_share = min(1.0, prev_p["gp"] / 65.0) if same_prev else 0.0
        return float(np.clip((p_w + lam_prior_team * params.prior_reversion * prev_share) / denom, 0.0, 1.0))

    out_pids: set[int] = set()
    q_pids: set[int] = set()
    out_raw_loss = 0.0
    q_raw_loss = 0.0
    q_var = 0.0
    max_q_impact = 0.0
    out_details: list[dict[str, Any]] = []
    q_details: list[dict[str, Any]] = []

    # 1. OUT / Doubtful / Suspended players (100% absence shift)
    for rec in (out_players or []):
        name = str(rec.get("name", ""))
        pid = _resolve_pid_for_team(name, team_id, state)
        if pid is None or pid in out_pids:
            continue
        out_pids.add(pid)
        st = state["player_state"].get(pid)
        prev_p = state["player_prev"].get(pid)
        baked = _baked_share(st, prev_p)
        if baked <= 0.02:
            continue
        raw_pts, mpg = _player_impact_pts(pid, team_id, team_m36, st, prev_p, cfg, params.max_player_inj_pts)
        if raw_pts <= 0.05:
            continue
        impact_unscaled = raw_pts * baked
        out_raw_loss += impact_unscaled
        out_details.append({
            "name": name,
            "mpg": round(mpg, 1),
            "baked_share": round(baked, 2),
            "pts_impact": round(impact_unscaled * params.beta_inj, 2),
        })

    # 2. Questionable / GTD / Day-To-Day players (expected (1-p_play) shift + p_play*(1-p_play)*delta^2 variance)
    p_play = float(params.p_play_q)
    for rec in (q_players or []):
        name = str(rec.get("name", ""))
        pid = _resolve_pid_for_team(name, team_id, state)
        if pid is None or pid in out_pids or pid in q_pids:
            continue
        q_pids.add(pid)
        st = state["player_state"].get(pid)
        prev_p = state["player_prev"].get(pid)
        baked = _baked_share(st, prev_p)
        if baked <= 0.02:
            continue
        raw_pts, mpg = _player_impact_pts(pid, team_id, team_m36, st, prev_p, cfg, params.max_player_inj_pts)
        if raw_pts <= 0.05:
            continue
        impact_unscaled = raw_pts * baked
        delta_scaled = impact_unscaled * params.beta_inj
        q_raw_loss += (1.0 - p_play) * impact_unscaled
        q_var += p_play * (1.0 - p_play) * (delta_scaled ** 2)
        max_q_impact = max(max_q_impact, delta_scaled)
        q_details.append({
            "name": name,
            "mpg": round(mpg, 1),
            "baked_share": round(baked, 2),
            "full_out_impact": round(delta_scaled, 2),
            "expected_shift": round((1.0 - p_play) * delta_scaled, 2),
        })

    # 3. Guarded Returning-From-Injury & Recently-Traded Active Players (NO false credit to unlisted/waived players)
    ret_raw_credit = 0.0
    ret_details: list[dict[str, Any]] = []
    for pid in state["team_roster_pids"].get(team_id, set()):
        if pid in out_pids or pid in q_pids:
            continue
        st = state["player_state"].get(pid)
        if st is None or st["latest_tid"] != team_id:
            continue
        prev_p = state["player_prev"].get(pid)
        baked = _baked_share(st, prev_p)
        if baked >= 0.65:
            continue

        days_since_last = float((ref_date - st["last_date"]).days)
        nk = normalize_player_name(st["player_name"])
        is_recent_traded_active = (
            len(st["team_gp"]) >= 2
            and st["team_gp"].get(team_id, 0) <= 12
            and days_since_last <= 10.0
        )
        is_offseason_switcher_early = (
            prev_p is not None
            and prev_p["team_id"] != team_id
            and team_gp < params.prior_decay_games
            and days_since_last <= 10.0
        )
        is_probable_returner = (nk in probable_norm_names) and (days_since_last >= 10.0)

        if not (is_recent_traded_active or is_offseason_switcher_early or is_probable_returner):
            continue

        raw_pts, mpg = _player_impact_pts(pid, team_id, team_m36, st, prev_p, cfg, params.max_player_inj_pts)
        if raw_pts <= 0.25:
            continue
        unbaked_credit = raw_pts * (1.0 - baked)
        ret_raw_credit += unbaked_credit
        ret_details.append({
            "name": st["player_name"],
            "mpg": round(mpg, 1),
            "baked_share": round(baked, 2),
            "pts_credit": round(unbaked_credit * params.beta_ret, 2),
        })

    # Apply team caps and empirical scales
    tot_loss_raw = min(params.max_team_inj_pts, out_raw_loss + q_raw_loss)
    if (out_raw_loss + q_raw_loss) > 0:
        out_frac = out_raw_loss / (out_raw_loss + q_raw_loss)
    else:
        out_frac = 0.0
    mu_out_loss = params.beta_inj * tot_loss_raw * out_frac
    mu_q_loss = params.beta_inj * tot_loss_raw * (1.0 - out_frac)
    mu_ret_credit = params.beta_ret * min(params.max_team_inj_pts, ret_raw_credit)

    out_details.sort(key=lambda d: d["pts_impact"], reverse=True)
    q_details.sort(key=lambda d: d["full_out_impact"], reverse=True)
    ret_details.sort(key=lambda d: d["pts_credit"], reverse=True)

    return {
        "mu_out_loss": round(float(mu_out_loss), 3),
        "mu_q_loss": round(float(mu_q_loss), 3),
        "mu_ret_credit": round(float(mu_ret_credit), 3),
        "q_var": round(float(q_var), 4),
        "max_q_impact": round(float(max_q_impact), 2),
        "out_details": out_details,
        "q_details": q_details,
        "ret_details": ret_details,
    }


def predict_game_symmetric_margin(
    home_tid: int,
    away_tid: int,
    home_rest: int,
    away_rest: int,
    home_b2b: bool,
    away_b2b: bool,
    home_3in4: bool,
    away_3in4: bool,
    home_inj_shock: dict[str, Any],
    away_inj_shock: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any]:
    """Compute standalone symmetric Home-minus-Away margin projection & component breakdown."""
    params: WinnerModelParams = state["params"]
    tid_to_idx = state["tid_to_idx"]

    if home_tid not in tid_to_idx or away_tid not in tid_to_idx:
        return {
            "mu_sos_base": float(state["hca_fit"]),
            "mu_inj_net": 0.0,
            "mu_ctx_net": 0.0,
            "mu_raw_standalone_home": float(state["hca_fit"]),
            "sigma_inj": 0.0,
            "pace_pred": float(state["pace_mu"]),
        }

    hi = tid_to_idx[home_tid]
    ai = tid_to_idx[away_tid]

    pace_p = float(np.clip(state["pace_mu"] + state["pace_r"][hi] + state["pace_r"][ai], 88.0, 112.0))
    net_sos_diff = (state["off_r"][hi] - state["def_r"][hi]) - (state["off_r"][ai] - state["def_r"][ai])
    mu_sos_base = float((net_sos_diff + state["hca_fit"]) * (pace_p / 100.0))

    # Symmetric roster & injury net shift (positive favors Home)
    h_net_loss = float(home_inj_shock["mu_out_loss"]) + float(home_inj_shock["mu_q_loss"]) - float(home_inj_shock["mu_ret_credit"])
    a_net_loss = float(away_inj_shock["mu_out_loss"]) + float(away_inj_shock["mu_q_loss"]) - float(away_inj_shock["mu_ret_credit"])
    mu_inj_net = float(a_net_loss - h_net_loss)

    sigma_inj = float(np.sqrt(max(0.0, float(home_inj_shock["q_var"]) + float(away_inj_shock["q_var"]))))

    # Validated contextual features
    rest_diff = float(np.clip(int(home_rest) - int(away_rest), -3, 3))
    b2b_diff = float(int(away_b2b) - int(home_b2b))
    three_in_four_diff = float(int(away_3in4) - int(home_3in4))
    away_road_len = int(state["team_road_streak"].get(away_tid, 0)) + 1
    away_road_fatigue = float(min(5, max(0, away_road_len - 1)))

    tov_o, tov_d = state["ff_solved"]["tov"]
    oreb_o, oreb_d = state["ff_solved"]["oreb"]
    ftr_o, ftr_d = state["ff_solved"]["ftr"]

    tov_edge = float((tov_o[ai] + tov_d[hi]) - (tov_o[hi] + tov_d[ai]))
    oreb_edge = float((oreb_o[hi] + oreb_d[ai]) - (oreb_o[ai] + oreb_d[hi]))
    ftr_edge = float((ftr_o[hi] + ftr_d[ai]) - (ftr_o[ai] + ftr_d[hi]))
    team_hca_edge = float(state["shrunk_team_hca"][hi])

    mu_ctx_net = (
        params.w_rest_diff * rest_diff
        + params.w_b2b_diff * b2b_diff
        + params.w_three_in_four_diff * three_in_four_diff
        + params.w_away_road_fatigue * (away_road_fatigue - params.road_fatigue_center)
        + params.w_tov_edge * tov_edge
        + params.w_oreb_edge * oreb_edge
        + params.w_ftr_edge * ftr_edge
        + params.w_team_hca * team_hca_edge
    )

    mu_raw_standalone_home = mu_sos_base + mu_inj_net + mu_ctx_net
    return {
        "mu_sos_base": round(mu_sos_base, 3),
        "mu_inj_net": round(mu_inj_net, 3),
        "mu_ctx_net": round(mu_ctx_net, 3),
        "mu_raw_standalone_home": round(mu_raw_standalone_home, 3),
        "sigma_inj": round(sigma_inj, 3),
        "pace_pred": round(pace_p, 2),
        "team_hca_edge": round(team_hca_edge, 3),
    }


def anchor_margin_to_market(
    mu_raw_standalone_home: float,
    mu_mkt_home: float,
    params: WinnerModelParams | None = None,
) -> tuple[float, float]:
    """Blend standalone symmetric margin with devigged market implied margin.

    Returns:
        (mu_anchored_home, shrunk_residual)
    """
    p = params or WinnerModelParams()
    raw_res = float(np.clip(float(mu_raw_standalone_home) - float(mu_mkt_home), -p.max_raw_residual_pts, p.max_raw_residual_pts))
    shrunk_res = float(p.anchor_alpha) * raw_res
    return float(mu_mkt_home) + shrunk_res, shrunk_res
