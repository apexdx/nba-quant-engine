"""Strictly causal walk-forward NBA margin & winner models (Phase 1 A/B1-B4 & Phase 1.5 C1-C4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from pipeline_common import SIGMA_MARGIN, compute_prior_weight, compute_recent_weight

MODEL_NAMES = [
    "baseline_A",
    "sos_ridge_B1",
    "player_impact_B2",
    "context_4f_B3",
    "dynamic_sigma_B4",
]

PHASE1_5_MODEL_NAMES = [
    "baseline_A",
    "phase1_B3",
    "v2_sos_decoupled_C1",
    "v2_blowout_damped_C2",
    "v2_roster_inj_C3",
    "v2_full_context_C4",
]


@dataclass(frozen=True)
class RidgeModelConfig:
    """Hyperparameters for the causal Bayesian Ridge SOS and injury models."""

    half_life_days: float = 45.0
    lambda_eff: float = 10.0
    lambda_pace: float = 12.0
    lambda_ff: float = 16.0
    prior_reversion: float = 0.65
    prior_pace_reversion: float = 0.70
    prior_ff_reversion: float = 0.55
    default_hca_ortg: float = 2.6
    lambda_hca: float = 15.0
    # Phase 1.5 decoupled prior & blowout-damping settings
    prior_decay_games: float = 35.0
    lambda_prior0: float = 10.0
    lambda_zero: float = 3.0
    lambda_hca_v2: float = 8.0
    blowout_cap_ortg: float = 22.0
    team_hca_shrink_games: float = 80.0
    rolling_sigma_window: int = 800
    # Player impact parameters
    min_mpg_b2: float = 14.0
    gmsc_replacement_36: float = 8.5
    pm_shrink_mins: float = 800.0
    box_shrink_mins: float = 250.0
    max_player_inj_pts: float = 4.5
    max_team_inj_pts: float = 7.5
    # Phase 1.5 unclamped star headroom
    max_player_inj_pts_v2: float = 6.0
    max_team_inj_pts_v2: float = 10.0
    # Contextual residual ridge penalty (fitted on prior seasons)
    lambda_context: float = 250.0
    # Dynamic sigma prior regularization (Phase 1)
    sigma_reg: float = 10.0


def symmetric_baseline_rest_adj(
    h_rest: int,
    a_rest: int,
    h_3in4: bool,
    a_3in4: bool,
) -> float:
    """Symmetric version of pipeline_common.compute_sides_rest_adj (Home minus Away)."""
    rest_diff = int(h_rest) - int(a_rest)
    adj = float(np.clip(rest_diff * 0.4, -1.6, 1.6))
    if h_3in4 and int(a_rest) >= 2:
        adj -= 0.8
    if a_3in4 and int(h_rest) >= 2:
        adj += 0.8
    return adj


def damp_blowout_ortg(
    y_home: np.ndarray,
    y_away: np.ndarray,
    cap: float = 22.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Softly compress extreme single-game ORtg differentials to reduce garbage-time distortion.

    Preserves total scoring average 0.5*(y_home + y_away) and exact Home/Away antisymmetry.
    """
    yh = np.asarray(y_home, dtype=float)
    ya = np.asarray(y_away, dtype=float)
    mean_o = 0.5 * (yh + ya)
    diff_o = yh - ya
    damped_diff = float(cap) * np.tanh(diff_o / float(cap))
    return mean_o + 0.5 * damped_diff, mean_o - 0.5 * damped_diff


def solve_asymmetric_ridge(
    home_idx: np.ndarray,
    away_idx: np.ndarray,
    y_home: np.ndarray,
    y_away: np.ndarray,
    weights: np.ndarray,
    n_teams: int,
    prior_off: np.ndarray,
    prior_def: np.ndarray,
    prior_mu: float,
    prior_hca: float,
    lam_team: float,
    lam_hca: float,
    lam_prior_vec: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Solve Bayesian Ridge for offensive & defensive ratings + league mean + HCA.

    Model:
        y_home = mu + off[h] + def[a] + 0.5 * hca
        y_away = mu + off[a] + def[h] - 0.5 * hca
    Note: lower def[k] means fewer points/efficiency allowed (better defense).

    When `lam_prior_vec` is None (Phase 1 behavior):
        Prior precision = lam_team pulling directly toward (prior_off, prior_def).
    When `lam_prior_vec` is provided (Phase 1.5 decoupled prior decay):
        Diagonal precision = lam_team (zero-centered shrinkage) + lam_prior_vec[k] (decaying prior anchor),
        RHS prior pull = lam_prior_vec[k] * prior[k]. When lam_prior_vec[k] == 0, prior_season has EXACT 0 effect.
    """
    n_params = 2 + 2 * n_teams  # [mu, hca, off_0..off_{N-1}, def_0..def_{N-1}]
    if lam_prior_vec is None:
        lp = np.full(n_teams, float(lam_team), dtype=float)
        lz = np.zeros(n_teams, dtype=float)
    else:
        lp = np.asarray(lam_prior_vec, dtype=float)
        lz = np.full(n_teams, float(lam_team), dtype=float)

    if len(home_idx) == 0:
        denom = np.maximum(1e-9, lp + lz)
        scale = lp / denom
        return float(prior_mu), float(prior_hca), (scale * prior_off).copy(), (scale * prior_def).copy()

    A = np.zeros((n_params, n_params), dtype=float)
    b = np.zeros(n_params, dtype=float)

    P_diag = np.empty(n_params, dtype=float)
    P_diag[0] = 1e-4
    P_diag[1] = float(lam_hca)
    P_diag[2 : 2 + n_teams] = lz + lp
    P_diag[2 + n_teams :] = lz + lp
    np.fill_diagonal(A, P_diag)

    b[0] += P_diag[0] * float(prior_mu)
    b[1] += P_diag[1] * float(prior_hca)
    b[2 : 2 + n_teams] += lp * np.asarray(prior_off, dtype=float)
    b[2 + n_teams :] += lp * np.asarray(prior_def, dtype=float)

    w = np.asarray(weights, dtype=float)
    yh = np.asarray(y_home, dtype=float)
    ya = np.asarray(y_away, dtype=float)

    sum_w = float(np.sum(w))
    A[0, 0] += 2.0 * sum_w
    A[1, 1] += 0.5 * sum_w
    b[0] += float(np.sum(w * (yh + ya)))
    b[1] += float(0.5 * np.sum(w * (yh - ya)))

    off_h = 2 + home_idx
    off_a = 2 + away_idx
    def_h = 2 + n_teams + home_idx
    def_a = 2 + n_teams + away_idx

    np.add.at(A, (0, off_h), w)
    np.add.at(A, (off_h, 0), w)
    np.add.at(A, (0, def_a), w)
    np.add.at(A, (def_a, 0), w)
    np.add.at(A, (0, off_a), w)
    np.add.at(A, (off_a, 0), w)
    np.add.at(A, (0, def_h), w)
    np.add.at(A, (def_h, 0), w)

    half_w = 0.5 * w
    np.add.at(A, (1, off_h), half_w)
    np.add.at(A, (off_h, 1), half_w)
    np.add.at(A, (1, def_a), half_w)
    np.add.at(A, (def_a, 1), half_w)
    np.add.at(A, (1, off_a), -half_w)
    np.add.at(A, (off_a, 1), -half_w)
    np.add.at(A, (1, def_h), -half_w)
    np.add.at(A, (def_h, 1), -half_w)

    np.add.at(A, (off_h, off_h), w)
    np.add.at(A, (def_a, def_a), w)
    np.add.at(A, (off_h, def_a), w)
    np.add.at(A, (def_a, off_h), w)

    np.add.at(A, (off_a, off_a), w)
    np.add.at(A, (def_h, def_h), w)
    np.add.at(A, (off_a, def_h), w)
    np.add.at(A, (def_h, off_a), w)

    np.add.at(b, off_h, w * yh)
    np.add.at(b, def_a, w * yh)
    np.add.at(b, off_a, w * ya)
    np.add.at(b, def_h, w * ya)

    theta = np.linalg.solve(A, b)
    mu = float(theta[0])
    hca = float(theta[1])
    off_r = theta[2 : 2 + n_teams].copy()
    def_r = theta[2 + n_teams :].copy()

    off_mean = float(np.mean(off_r))
    def_mean = float(np.mean(def_r))
    off_r -= off_mean
    def_r -= def_mean
    mu += off_mean + def_mean
    return mu, hca, off_r, def_r


def solve_symmetric_pace_ridge(
    home_idx: np.ndarray,
    away_idx: np.ndarray,
    y_game: np.ndarray,
    weights: np.ndarray,
    n_teams: int,
    prior_team: np.ndarray,
    prior_mu: float,
    lam_team: float,
    lam_prior_vec: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Solve Bayesian Ridge for a game-level symmetric quantity: y = mu + r[h] + r[a]."""
    n_params = 1 + n_teams
    if lam_prior_vec is None:
        lp = np.full(n_teams, float(lam_team), dtype=float)
        lz = np.zeros(n_teams, dtype=float)
    else:
        lp = np.asarray(lam_prior_vec, dtype=float)
        lz = np.full(n_teams, float(lam_team), dtype=float)

    if len(home_idx) == 0:
        denom = np.maximum(1e-9, lp + lz)
        return float(prior_mu), ((lp / denom) * prior_team).copy()

    A = np.zeros((n_params, n_params), dtype=float)
    b = np.zeros(n_params, dtype=float)
    P_diag = np.empty(n_params, dtype=float)
    P_diag[0] = 1e-4
    P_diag[1:] = lz + lp
    np.fill_diagonal(A, P_diag)
    b[0] += P_diag[0] * float(prior_mu)
    b[1:] += lp * np.asarray(prior_team, dtype=float)

    w = np.asarray(weights, dtype=float)
    y = np.asarray(y_game, dtype=float)
    h = 1 + home_idx
    a = 1 + away_idx

    A[0, 0] += float(np.sum(w))
    b[0] += float(np.sum(w * y))

    np.add.at(A, (0, h), w)
    np.add.at(A, (h, 0), w)
    np.add.at(A, (0, a), w)
    np.add.at(A, (a, 0), w)

    np.add.at(A, (h, h), w)
    np.add.at(A, (a, a), w)
    np.add.at(A, (h, a), w)
    np.add.at(A, (a, h), w)

    np.add.at(b, h, w * y)
    np.add.at(b, a, w * y)

    theta = np.linalg.solve(A, b)
    mu = float(theta[0])
    r = theta[1:].copy()
    r_mean = float(np.mean(r))
    r -= r_mean
    mu += 2.0 * r_mean
    return mu, r


def _build_prior_season_summary(
    games_df: pd.DataFrame,
    plogs_df: pd.DataFrame,
    team_ids: list[int],
    cfg: RidgeModelConfig,
) -> dict[str, Any]:
    """Compute end-of-season SOS ratings, raw baseline ratings, team HCA, and player profiles."""
    n_teams = len(team_ids)
    tid_to_idx = {tid: i for i, tid in enumerate(team_ids)}

    zeros = np.zeros(n_teams, dtype=float)
    if games_df is None or games_df.empty:
        return {
            "raw_net": zeros.copy(),
            "raw_pace": np.full(n_teams, 99.5),
            "sos_off": zeros.copy(),
            "sos_def": zeros.copy(),
            "sos_mu": 114.0,
            "sos_hca": cfg.default_hca_ortg,
            "sos_off_damped": zeros.copy(),
            "sos_def_damped": zeros.copy(),
            "sos_hca_damped": 2.0,
            "sos_pace_mu": 99.5,
            "sos_pace": zeros.copy(),
            "ff": {k: (zeros.copy(), zeros.copy(), 0.0) for k in ("efg", "tov", "oreb", "ftr")},
            "fg3a_mu": 0.39,
            "fg3a_r": zeros.copy(),
            "team_hca_home_sum": zeros.copy(),
            "team_hca_home_n": zeros.copy(),
            "team_hca_away_sum": zeros.copy(),
            "team_hca_away_n": zeros.copy(),
            "player_prev": {},
        }

    g = games_df[games_df["home_tid"].isin(tid_to_idx) & games_df["away_tid"].isin(tid_to_idx)].copy()
    h_idx = g["home_tid"].map(tid_to_idx).to_numpy(dtype=int)
    a_idx = g["away_tid"].map(tid_to_idx).to_numpy(dtype=int)
    ones = np.ones(len(g), dtype=float)

    raw_net = np.zeros(n_teams, dtype=float)
    raw_pace = np.full(n_teams, 99.5, dtype=float)
    th_h_sum = np.zeros(n_teams, dtype=float)
    th_h_n = np.zeros(n_teams, dtype=float)
    th_a_sum = np.zeros(n_teams, dtype=float)
    th_a_n = np.zeros(n_teams, dtype=float)

    for tid, idx in tid_to_idx.items():
        mh = g["home_tid"] == tid
        ma = g["away_tid"] == tid
        h_nets = (g.loc[mh, "home_ortg"] - g.loc[mh, "away_ortg"]).to_numpy(dtype=float)
        a_nets = (g.loc[ma, "away_ortg"] - g.loc[ma, "home_ortg"]).to_numpy(dtype=float)
        nets = np.concatenate([h_nets, a_nets])
        paces = np.concatenate([
            g.loc[mh, "pace"].to_numpy(dtype=float),
            g.loc[ma, "pace"].to_numpy(dtype=float),
        ])
        if len(nets) > 0:
            raw_net[idx] = float(np.mean(nets))
            raw_pace[idx] = float(np.mean(paces))
        th_h_sum[idx] = float(np.sum(h_nets))
        th_h_n[idx] = float(len(h_nets))
        th_a_sum[idx] = float(np.sum(a_nets))
        th_a_n[idx] = float(len(a_nets))

    yh_raw = g["home_ortg"].to_numpy(dtype=float)
    ya_raw = g["away_ortg"].to_numpy(dtype=float)
    mu_init = float(0.5 * (np.mean(yh_raw) + np.mean(ya_raw)))

    sos_mu, sos_hca, sos_off, sos_def = solve_asymmetric_ridge(
        h_idx, a_idx, yh_raw, ya_raw, ones, n_teams,
        zeros, zeros, mu_init, cfg.default_hca_ortg,
        lam_team=cfg.lambda_eff, lam_hca=cfg.lambda_hca,
    )
    yh_d, ya_d = damp_blowout_ortg(yh_raw, ya_raw, cap=cfg.blowout_cap_ortg)
    _, sos_hca_damped, sos_off_damped, sos_def_damped = solve_asymmetric_ridge(
        h_idx, a_idx, yh_d, ya_d, ones, n_teams,
        zeros, zeros, mu_init, 2.0,
        lam_team=cfg.lambda_zero, lam_hca=cfg.lambda_hca_v2,
    )

    sos_pace_mu, sos_pace = solve_symmetric_pace_ridge(
        h_idx, a_idx, g["pace"].to_numpy(dtype=float), ones, n_teams,
        zeros, float(g["pace"].mean()), lam_team=cfg.lambda_pace,
    )
    fg3a_game = 0.5 * (g["home_fg3a_rate"].to_numpy(dtype=float) + g["away_fg3a_rate"].to_numpy(dtype=float))
    fg3a_mu, fg3a_r = solve_symmetric_pace_ridge(
        h_idx, a_idx, fg3a_game, ones, n_teams,
        zeros, float(np.mean(fg3a_game)), lam_team=cfg.lambda_ff,
    )

    ff_map: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for key, col_h, col_a in [
        ("efg", "home_efg", "away_efg"),
        ("tov", "home_tov_pct", "away_tov_pct"),
        ("oreb", "home_oreb_pct", "away_oreb_pct"),
        ("ftr", "home_ftr", "away_ftr"),
    ]:
        yh = g[col_h].to_numpy(dtype=float)
        ya = g[col_a].to_numpy(dtype=float)
        mu_f, _, off_f, def_f = solve_asymmetric_ridge(
            h_idx, a_idx, yh, ya, ones, n_teams,
            zeros, zeros, float(0.5 * (np.mean(yh) + np.mean(ya))), 0.0,
            lam_team=cfg.lambda_ff, lam_hca=cfg.lambda_ff,
        )
        ff_map[key] = (off_f, def_f, mu_f)

    player_prev: dict[int, dict[str, Any]] = {}
    if plogs_df is not None and not plogs_df.empty:
        team_margin_36: dict[int, float] = {}
        for tid in team_ids:
            mh = g["home_tid"] == tid
            ma = g["away_tid"] == tid
            margins = np.concatenate([
                g.loc[mh, "home_margin"].to_numpy(dtype=float),
                (-g.loc[ma, "home_margin"]).to_numpy(dtype=float),
            ])
            team_margin_36[tid] = float(np.mean(margins)) * 0.75 if len(margins) > 0 else 0.0

        for pid, grp in plogs_df.groupby("player_id"):
            tot_min = float(grp["min"].sum())
            if tot_min <= 0.0:
                continue
            gp = int(len(grp))
            last_tid = int(grp["team_id"].iloc[-1])
            pts_sum = float(grp["pts"].sum())
            gmsc_sum = float(grp["gmsc"].sum())
            pm_sum = float(grp["plus_minus"].sum())
            tm_m36 = team_margin_36.get(last_tid, 0.0)
            player_prev[int(pid)] = {
                "gp": gp,
                "team_id": last_tid,
                "min_sum": tot_min,
                "mpg": tot_min / gp,
                "ppg": pts_sum / gp,
                "gmsc_36": gmsc_sum * 36.0 / tot_min,
                "pm_diff_36": (pm_sum * 36.0 / tot_min) - tm_m36,
            }

    return {
        "raw_net": raw_net,
        "raw_pace": raw_pace,
        "sos_off": sos_off,
        "sos_def": sos_def,
        "sos_mu": sos_mu,
        "sos_hca": sos_hca,
        "sos_off_damped": sos_off_damped,
        "sos_def_damped": sos_def_damped,
        "sos_hca_damped": sos_hca_damped,
        "sos_pace_mu": sos_pace_mu,
        "sos_pace": sos_pace,
        "ff": ff_map,
        "fg3a_mu": fg3a_mu,
        "fg3a_r": fg3a_r,
        "team_hca_home_sum": th_h_sum,
        "team_hca_home_n": th_h_n,
        "team_hca_away_sum": th_a_sum,
        "team_hca_away_n": th_a_n,
        "player_prev": player_prev,
    }


def _player_impact_pts(
    pid: int,
    team_id: int,
    team_avg_margin_36: float,
    st: dict[str, Any] | None,
    prev_p: dict[str, Any] | None,
    cfg: RidgeModelConfig,
    max_player_pts: float,
) -> tuple[float, float]:
    """Return (capped_impact_pts, mpg) strictly from prior+current pre-game stats."""
    curr_gp_t = st["team_gp"].get(team_id, 0) if st is not None else 0
    curr_min_t = st["team_min"].get(team_id, 0.0) if st is not None else 0.0
    tot_min_all = st["all_min"] if st is not None else 0.0
    all_gp = sum(st["team_gp"].values()) if st is not None else 0

    if tot_min_all > 0.0 and st is not None:
        gmsc_36_curr = st["all_gmsc"] * 36.0 / max(1.0, tot_min_all)
        pm_diff_36_curr = (st["all_pm"] * 36.0 / max(1.0, tot_min_all)) - team_avg_margin_36
        mpg_curr = (curr_min_t / curr_gp_t) if curr_gp_t > 0 else (tot_min_all / max(1, all_gp))
    else:
        gmsc_36_curr = cfg.gmsc_replacement_36
        pm_diff_36_curr = 0.0
        mpg_curr = 0.0

    if prev_p is not None and prev_p["min_sum"] > 0:
        eff_prev_min = 0.75 * prev_p["min_sum"]
        eff_tot_min = tot_min_all + eff_prev_min
        gmsc_36 = (tot_min_all * gmsc_36_curr + eff_prev_min * prev_p["gmsc_36"]) / eff_tot_min
        pm_diff_36 = (tot_min_all * pm_diff_36_curr + eff_prev_min * prev_p["pm_diff_36"]) / eff_tot_min
        n_c = curr_gp_t if curr_gp_t > 0 else all_gp
        mpg = (n_c * mpg_curr + 0.5 * prev_p["gp"] * prev_p["mpg"]) / max(1e-9, n_c + 0.5 * prev_p["gp"])
    else:
        eff_tot_min = tot_min_all
        gmsc_36 = gmsc_36_curr
        pm_diff_36 = pm_diff_36_curr
        mpg = mpg_curr

    if eff_tot_min <= 0.0 or mpg < cfg.min_mpg_b2:
        return 0.0, mpg

    w_box = eff_tot_min / (eff_tot_min + cfg.box_shrink_mins)
    w_pm = eff_tot_min / (eff_tot_min + cfg.pm_shrink_mins)
    box_val_36 = w_box * (gmsc_36 - cfg.gmsc_replacement_36) * 0.42
    pm_val_36 = w_pm * float(np.clip(pm_diff_36, -12.0, 12.0)) * 0.35
    impact_36 = 0.68 * box_val_36 + 0.32 * pm_val_36
    raw_pts = max(0.0, impact_36 * (mpg / 36.0))
    return min(max_player_pts, raw_pts), mpg


def _compute_baseline_and_b2_injuries_for_game(
    team_id: int,
    team_gp: int,
    team_w_sum: float,
    team_avg_margin_36: float,
    active_pids: set[int],
    team_roster_pids: set[int],
    player_state: dict[int, dict[str, Any]],
    player_prev: dict[int, dict[str, Any]],
    curr_date: pd.Timestamp,
    cfg: RidgeModelConfig,
) -> tuple[float, float, list[dict[str, float]]]:
    """Compute strictly causal Phase 1 Baseline-A (PPG) and B2 (Player-Impact) injury losses."""
    a_loss = 0.0
    b2_loss = 0.0
    details: list[dict[str, float]] = []

    half_life = cfg.half_life_days
    w_prior_ridge = cfg.lambda_eff
    w_prior_base = compute_prior_weight(team_gp)
    w_rec_base = compute_recent_weight(team_gp)

    for pid in team_roster_pids:
        if pid in active_pids:
            continue
        st = player_state.get(pid)
        if st is None or st["latest_tid"] != team_id:
            continue

        curr_gp = st["team_gp"].get(team_id, 0)
        curr_min = st["team_min"].get(team_id, 0.0)
        if curr_gp <= 0 or curr_min <= 0.0:
            continue

        days_inactive = float((curr_date - st["last_date"]).days)
        prev_p = player_prev.get(pid)
        same_prev = prev_p is not None and prev_p["team_id"] == team_id

        # --- Model A (Baseline PPG-only active-share deduction) ---
        curr_share_a = min(1.0, curr_gp / float(max(1, team_gp)))
        prev_share_a = min(1.0, prev_p["gp"] / 65.0) if same_prev else 0.0
        w_curr_a = (1.0 - w_prior_base - w_rec_base) if days_inactive > 35.0 else (1.0 - w_prior_base)
        active_share_a = max(0.0, w_curr_a) * curr_share_a + w_prior_base * prev_share_a

        mpg_curr = curr_min / curr_gp
        ppg_curr = st["team_pts"][team_id] / curr_gp
        if same_prev and curr_gp < 10:
            alpha_p = curr_gp / (curr_gp + 10.0)
            mpg_a = alpha_p * mpg_curr + (1.0 - alpha_p) * prev_p["mpg"]
            ppg_a = alpha_p * ppg_curr + (1.0 - alpha_p) * prev_p["ppg"]
        else:
            mpg_a, ppg_a = mpg_curr, ppg_curr

        if active_share_a > 0.0 and mpg_a >= 18.0 and ppg_a >= 10.0:
            raw_psv = min(3.2, max(0.5, (ppg_a - 8.0) * 0.14))
            a_loss += raw_psv * active_share_a

        # --- Model B2 (Phase 1 Player-Impact) ---
        p_dates = st["team_dates"].get(team_id, [])
        if p_dates:
            dt_days = np.array([(curr_date - d).days for d in p_dates], dtype=float)
            p_w_sum = float(np.sum(np.power(0.5, dt_days / half_life)))
        else:
            p_w_sum = 0.0

        curr_share_b2 = min(1.0, p_w_sum / max(1e-9, team_w_sum)) if team_w_sum > 0.0 else 0.0
        prev_share_b2 = min(1.0, prev_p["gp"] / 65.0) if same_prev else 0.0
        baked_share_b2 = (
            team_w_sum * curr_share_b2 + w_prior_ridge * cfg.prior_reversion * prev_share_b2
        ) / max(1e-9, team_w_sum + w_prior_ridge)

        if baked_share_b2 <= 0.02:
            continue

        raw_pts, mpg_b2 = _player_impact_pts(
            pid, team_id, team_avg_margin_36, st, prev_p, cfg, cfg.max_player_inj_pts
        )
        player_pts = raw_pts * baked_share_b2
        if player_pts > 0.05:
            b2_loss += player_pts
            details.append({"player_id": float(pid), "impact_pts": float(player_pts), "mpg": float(mpg_b2)})

    a_capped = min(5.5, a_loss)
    b2_capped = min(cfg.max_team_inj_pts, b2_loss)
    if b2_loss > cfg.max_team_inj_pts and b2_loss > 0:
        scale = cfg.max_team_inj_pts / b2_loss
        for d in details:
            d["impact_pts"] *= scale
    return a_capped, b2_capped, details


def _compute_v2_roster_and_injuries_for_game(
    team_id: int,
    team_gp: int,
    team_w_sum: float,
    lam_prior_team: float,
    lam_zero: float,
    half_life: float,
    team_avg_margin_36: float,
    active_pids: set[int],
    team_roster_pids: set[int],
    player_state: dict[int, dict[str, Any]],
    player_prev: dict[int, dict[str, Any]],
    curr_date: pd.Timestamp,
    cfg: RidgeModelConfig,
) -> tuple[float, float, list[dict[str, float]]]:
    """Phase 1.5 causal roster-shock calculator: absences/departed trades + returning/incoming players.

    Returns:
        (absence_and_departure_loss_pts, incoming_and_return_credit_pts, absence_details_for_wat_stress)
    """
    inj_loss = 0.0
    ret_credit = 0.0
    details: list[dict[str, float]] = []

    denom = max(1e-9, team_w_sum + lam_prior_team + lam_zero)

    def _baked_share(pid: int, st: dict[str, Any] | None, prev_p: dict[str, Any] | None) -> float:
        p_dates = st["team_dates"].get(team_id, []) if st is not None else []
        if p_dates:
            dt_days = np.array([(curr_date - d).days for d in p_dates], dtype=float)
            p_w = float(np.sum(np.power(0.5, dt_days / half_life)))
        else:
            p_w = 0.0
        same_prev = prev_p is not None and prev_p["team_id"] == team_id
        prev_share = min(1.0, prev_p["gp"] / 65.0) if same_prev else 0.0
        return float(np.clip((p_w + lam_prior_team * cfg.prior_reversion * prev_share) / denom, 0.0, 1.0))

    # 1. Absences (OUT tonight) & mid-season departed trades still baked into team_id's past games
    for pid in team_roster_pids:
        if pid in active_pids:
            continue
        st = player_state.get(pid)
        if st is None:
            continue
        curr_gp_t = st["team_gp"].get(team_id, 0)
        if curr_gp_t <= 0:
            continue
        prev_p = player_prev.get(pid)
        baked = _baked_share(pid, st, prev_p)
        if baked <= 0.02:
            continue
        raw_pts, mpg = _player_impact_pts(
            pid, team_id, team_avg_margin_36, st, prev_p, cfg, cfg.max_player_inj_pts_v2
        )
        if raw_pts <= 0.05:
            continue
        impact = raw_pts * baked
        inj_loss += impact
        # Only track current-team absences (not departed trades) as WAT Q-maskable events
        if st["latest_tid"] == team_id:
            details.append({"player_id": float(pid), "impact_pts": float(impact), "mpg": float(mpg)})

    # 2. Causal incoming trades / offseason transfers / returning-from-injury stars PLAYING tonight
    for pid in active_pids:
        st = player_state.get(pid)
        prev_p = player_prev.get(pid)
        if st is None and prev_p is None:
            continue
        baked = _baked_share(pid, st, prev_p)
        if baked >= 0.65:
            continue

        is_transfer = (
            (st is not None and st["latest_tid"] != team_id)  # first game after mid-season trade
            or (prev_p is not None and prev_p["team_id"] != team_id and team_gp < cfg.prior_decay_games)
            or (st is not None and len(st["team_gp"]) >= 2 and st["team_gp"].get(team_id, 0) <= 12)
        )
        is_returning_injury = (
            st is not None
            and st["latest_tid"] == team_id
            and (curr_date - st["last_date"]).days >= 10
        )
        if not (is_transfer or is_returning_injury):
            continue

        raw_pts, _ = _player_impact_pts(
            pid, team_id, team_avg_margin_36, st, prev_p, cfg, cfg.max_player_inj_pts_v2
        )
        if raw_pts <= 0.25:
            continue
        unbaked_credit = raw_pts * (1.0 - baked)
        ret_credit += unbaked_credit

    inj_capped = min(cfg.max_team_inj_pts_v2, inj_loss)
    if inj_loss > cfg.max_team_inj_pts_v2 and inj_loss > 0:
        scale = cfg.max_team_inj_pts_v2 / inj_loss
        for d in details:
            d["impact_pts"] *= scale
    ret_capped = min(cfg.max_team_inj_pts_v2, ret_credit)
    return inj_capped, ret_capped, details


def generate_season_raw_features(
    games_df: pd.DataFrame,
    plogs_df: pd.DataFrame,
    prior_summary: dict[str, Any],
    team_ids: list[int],
    cfg: RidgeModelConfig,
) -> pd.DataFrame:
    """Strictly causal Phase 1 date-by-date feature & base prediction generator for one NBA season."""
    if games_df is None or games_df.empty:
        return pd.DataFrame()

    tid_to_idx = {tid: i for i, tid in enumerate(team_ids)}
    n_teams = len(team_ids)

    g_all = games_df[games_df["home_tid"].isin(tid_to_idx) & games_df["away_tid"].isin(tid_to_idx)].copy()
    g_all = g_all.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if g_all.empty:
        return pd.DataFrame()

    plogs_by_gid: dict[str, list[tuple[int, int, float, float, float, float]]] = {}
    if plogs_df is not None and not plogs_df.empty:
        for row in plogs_df.itertuples(index=False):
            plogs_by_gid.setdefault(str(row.game_id), []).append(
                (int(row.team_id), int(row.player_id), float(row.min), float(row.pts), float(row.plus_minus), float(row.gmsc))
            )

    prior_off = cfg.prior_reversion * prior_summary["sos_off"]
    prior_def = cfg.prior_reversion * prior_summary["sos_def"]
    prior_mu = float(prior_summary["sos_mu"])
    prior_hca = float(prior_summary["sos_hca"])
    prior_pace_mu = float(prior_summary["sos_pace_mu"])
    prior_pace_r = cfg.prior_pace_reversion * prior_summary["sos_pace"]
    prior_fg3a_mu = float(prior_summary["fg3a_mu"])
    prior_fg3a_r = cfg.prior_ff_reversion * prior_summary["fg3a_r"]
    prior_ff = {
        k: (cfg.prior_ff_reversion * v[0], cfg.prior_ff_reversion * v[1], float(v[2]))
        for k, v in prior_summary["ff"].items()
    }
    raw_net_prev = prior_summary["raw_net"]
    raw_pace_prev = prior_summary["raw_pace"]
    player_prev = prior_summary["player_prev"]

    past_dates: list[pd.Timestamp] = []
    past_h_idx: list[int] = []
    past_a_idx: list[int] = []
    past_h_ortg: list[float] = []
    past_a_ortg: list[float] = []
    past_pace: list[float] = []
    past_fg3a: list[float] = []
    past_ff: dict[str, tuple[list[float], list[float]]] = {
        k: ([], []) for k in ("efg", "tov", "oreb", "ftr")
    }

    team_nets: list[list[float]] = [[] for _ in range(n_teams)]
    team_paces: list[list[float]] = [[] for _ in range(n_teams)]
    team_margins: list[list[float]] = [[] for _ in range(n_teams)]
    team_game_dates: list[list[pd.Timestamp]] = [[] for _ in range(n_teams)]
    team_roster_pids: dict[int, set[int]] = {tid: set() for tid in team_ids}
    player_state: dict[int, dict[str, Any]] = {}

    records: list[dict[str, Any]] = []
    unique_dates = g_all["game_date"].drop_duplicates().sort_values().tolist()

    for curr_date in unique_dates:
        day_games = g_all[g_all["game_date"] == curr_date]

        if past_dates:
            dt_days = np.array([(curr_date - d).days for d in past_dates], dtype=float)
            w = np.power(0.5, dt_days / cfg.half_life_days)
            h_arr = np.asarray(past_h_idx, dtype=int)
            a_arr = np.asarray(past_a_idx, dtype=int)
            yh_arr = np.asarray(past_h_ortg, dtype=float)
            ya_arr = np.asarray(past_a_ortg, dtype=float)
            p_arr = np.asarray(past_pace, dtype=float)
            fg3_arr = np.asarray(past_fg3a, dtype=float)

            _, hca_fit, off_r, def_r = solve_asymmetric_ridge(
                h_arr, a_arr, yh_arr, ya_arr, w, n_teams,
                prior_off, prior_def, prior_mu, prior_hca,
                lam_team=cfg.lambda_eff, lam_hca=cfg.lambda_hca,
            )
            pace_mu, pace_r = solve_symmetric_pace_ridge(
                h_arr, a_arr, p_arr, w, n_teams,
                prior_pace_r, prior_pace_mu, lam_team=cfg.lambda_pace,
            )
            fg3a_mu, fg3a_r = solve_symmetric_pace_ridge(
                h_arr, a_arr, fg3_arr, w, n_teams,
                prior_fg3a_r, prior_fg3a_mu, lam_team=cfg.lambda_ff,
            )
            ff_solved: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for k in ("efg", "tov", "oreb", "ftr"):
                po_f, pd_f, pm_f = prior_ff[k]
                _, _, o_f, d_f = solve_asymmetric_ridge(
                    h_arr, a_arr,
                    np.asarray(past_ff[k][0], dtype=float),
                    np.asarray(past_ff[k][1], dtype=float),
                    w, n_teams, po_f, pd_f, pm_f, 0.0,
                    lam_team=cfg.lambda_ff, lam_hca=cfg.lambda_ff,
                )
                ff_solved[k] = (o_f, d_f)
        else:
            hca_fit = prior_hca
            off_r = prior_off.copy()
            def_r = prior_def.copy()
            pace_mu = prior_pace_mu
            pace_r = prior_pace_r.copy()
            fg3a_mu = prior_fg3a_mu
            fg3a_r = prior_fg3a_r.copy()
            ff_solved = {k: (prior_ff[k][0].copy(), prior_ff[k][1].copy()) for k in ("efg", "tov", "oreb", "ftr")}

        team_w_sums = np.zeros(n_teams, dtype=float)
        for idx in range(n_teams):
            if team_game_dates[idx]:
                d_arr = np.array([(curr_date - d).days for d in team_game_dates[idx]], dtype=float)
                team_w_sums[idx] = float(np.sum(np.power(0.5, d_arr / cfg.half_life_days)))

        for row in day_games.itertuples(index=False):
            gid = str(row.game_id)
            h_tid = int(row.home_tid)
            a_tid = int(row.away_tid)
            hi = tid_to_idx[h_tid]
            ai = tid_to_idx[a_tid]

            h_gp = len(team_nets[hi])
            a_gp = len(team_nets[ai])

            def _base_quality(idx: int) -> tuple[float, float]:
                gp = len(team_nets[idx])
                wp = compute_prior_weight(gp)
                wr = compute_recent_weight(gp)
                wc = max(0.0, 1.0 - wp - wr)
                c_net = float(np.mean(team_nets[idx])) if gp > 0 else float(raw_net_prev[idx])
                l10_net = float(np.mean(team_nets[idx][-10:])) if gp > 0 else c_net
                c_pace = float(np.mean(team_paces[idx])) if gp > 0 else float(raw_pace_prev[idx])
                l10_pace = float(np.mean(team_paces[idx][-10:])) if gp > 0 else c_pace
                eff_net = wc * c_net + wp * float(raw_net_prev[idx]) + wr * l10_net
                eff_pace = wc * c_pace + wp * float(raw_pace_prev[idx]) + wr * l10_pace
                return eff_net, eff_pace

            h_net_a, h_pace_a = _base_quality(hi)
            a_net_a, a_pace_a = _base_quality(ai)
            pace_a = 0.5 * (h_pace_a + a_pace_a)
            rest_adj_a = symmetric_baseline_rest_adj(row.home_rest, row.away_rest, row.home_3in4, row.away_3in4)

            game_plogs = plogs_by_gid.get(gid, [])
            h_active = {pid for tid, pid, *_ in game_plogs if tid == h_tid}
            a_active = {pid for tid, pid, *_ in game_plogs if tid == a_tid}

            h_m36 = (float(np.mean(team_margins[hi])) * 0.75) if team_margins[hi] else 0.0
            a_m36 = (float(np.mean(team_margins[ai])) * 0.75) if team_margins[ai] else 0.0

            h_inj_a, h_inj_b2, h_inj_details = _compute_baseline_and_b2_injuries_for_game(
                h_tid, h_gp, team_w_sums[hi], h_m36, h_active, team_roster_pids[h_tid],
                player_state, player_prev, curr_date, cfg,
            )
            a_inj_a, a_inj_b2, a_inj_details = _compute_baseline_and_b2_injuries_for_game(
                a_tid, a_gp, team_w_sums[ai], a_m36, a_active, team_roster_pids[a_tid],
                player_state, player_prev, curr_date, cfg,
            )

            net_inj_a = a_inj_a - h_inj_a
            net_inj_b2 = a_inj_b2 - h_inj_b2
            mu_baseline_a = (h_net_a - a_net_a) * (pace_a / 100.0) + 2.0 + rest_adj_a + net_inj_a

            pace_b = float(np.clip(pace_mu + pace_r[hi] + pace_r[ai], 88.0, 112.0))
            fg3a_b = float(np.clip(fg3a_mu + fg3a_r[hi] + fg3a_r[ai], 0.25, 0.55))
            net_sos_diff = (off_r[hi] - def_r[hi]) - (off_r[ai] - def_r[ai])
            mu_b1 = (net_sos_diff + hca_fit) * (pace_b / 100.0)

            efg_o, efg_d = ff_solved["efg"]
            tov_o, tov_d = ff_solved["tov"]
            oreb_o, oreb_d = ff_solved["oreb"]
            ftr_o, ftr_d = ff_solved["ftr"]

            efg_edge = (efg_o[hi] + efg_d[ai]) - (efg_o[ai] + efg_d[hi])
            tov_edge = (tov_o[ai] + tov_d[hi]) - (tov_o[hi] + tov_d[ai])
            oreb_edge = (oreb_o[hi] + oreb_d[ai]) - (oreb_o[ai] + oreb_d[hi])
            ftr_edge = (ftr_o[hi] + ftr_d[ai]) - (ftr_o[ai] + ftr_d[hi])

            records.append({
                "game_id": gid,
                "game_date": curr_date,
                "season": str(row.season),
                "home_tid": h_tid,
                "away_tid": a_tid,
                "home_tri": str(row.home_tri),
                "away_tri": str(row.away_tri),
                "home_gp": h_gp,
                "away_gp": a_gp,
                "actual_margin": float(row.home_margin),
                "home_win": int(row.home_win),
                "mu_baseline_A": float(mu_baseline_a),
                "sigma_baseline_A": float(SIGMA_MARGIN),
                "mu_sos_ridge_B1": float(mu_b1),
                "raw_net_inj_B2": float(net_inj_b2),
                "h_inj_B2": float(h_inj_b2),
                "a_inj_B2": float(a_inj_b2),
                "h_inj_details": h_inj_details,
                "a_inj_details": a_inj_details,
                "pace_pred": pace_b,
                "fg3a_pred": fg3a_b,
                "rest_diff": float(np.clip(int(row.home_rest) - int(row.away_rest), -3, 3)),
                "b2b_diff": float(int(row.away_b2b) - int(row.home_b2b)),
                "three_in_four_diff": float(int(row.away_3in4) - int(row.home_3in4)),
                "away_road_fatigue": float(min(5, max(0, int(row.away_road_trip_len) - 1))),
                "efg_edge": float(efg_edge),
                "tov_edge": float(tov_edge),
                "oreb_edge": float(oreb_edge),
                "ftr_edge": float(ftr_edge),
            })

        for row in day_games.itertuples(index=False):
            gid = str(row.game_id)
            h_tid = int(row.home_tid)
            a_tid = int(row.away_tid)
            hi = tid_to_idx[h_tid]
            ai = tid_to_idx[a_tid]

            past_dates.append(curr_date)
            past_h_idx.append(hi)
            past_a_idx.append(ai)
            past_h_ortg.append(float(row.home_ortg))
            past_a_ortg.append(float(row.away_ortg))
            past_pace.append(float(row.pace))
            past_fg3a.append(0.5 * (float(row.home_fg3a_rate) + float(row.away_fg3a_rate)))

            past_ff["efg"][0].append(float(row.home_efg))
            past_ff["efg"][1].append(float(row.away_efg))
            past_ff["tov"][0].append(float(row.home_tov_pct))
            past_ff["tov"][1].append(float(row.away_tov_pct))
            past_ff["oreb"][0].append(float(row.home_oreb_pct))
            past_ff["oreb"][1].append(float(row.away_oreb_pct))
            past_ff["ftr"][0].append(float(row.home_ftr))
            past_ff["ftr"][1].append(float(row.away_ftr))

            net_h = float(row.home_ortg) - float(row.away_ortg)
            team_nets[hi].append(net_h)
            team_nets[ai].append(-net_h)
            team_paces[hi].append(float(row.pace))
            team_paces[ai].append(float(row.pace))
            team_margins[hi].append(float(row.home_margin))
            team_margins[ai].append(-float(row.home_margin))
            team_game_dates[hi].append(curr_date)
            team_game_dates[ai].append(curr_date)

            for tid, pid, p_min, p_pts, p_pm, p_gmsc in plogs_by_gid.get(gid, []):
                if tid not in team_roster_pids:
                    continue
                team_roster_pids[tid].add(pid)
                st = player_state.get(pid)
                if st is None:
                    st = {
                        "latest_tid": tid,
                        "last_date": curr_date,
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
                st["last_date"] = curr_date
                st["all_min"] += p_min
                st["all_gmsc"] += p_gmsc
                st["all_pm"] += p_pm
                st["team_gp"][tid] = st["team_gp"].get(tid, 0) + 1
                st["team_min"][tid] = st["team_min"].get(tid, 0.0) + p_min
                st["team_pts"][tid] = st["team_pts"].get(tid, 0.0) + p_pts
                st["team_dates"].setdefault(tid, []).append(curr_date)

    return pd.DataFrame(records)


def generate_season_v2_features(
    games_df: pd.DataFrame,
    plogs_df: pd.DataFrame,
    prior_summary: dict[str, Any],
    team_ids: list[int],
    cfg: RidgeModelConfig,
    half_life_days: float,
    lam_zero: float,
    c2_only: bool = False,
) -> pd.DataFrame:
    """Strictly causal Phase 1.5 daily feature generator (C1 decoupled, C2 blowout-damped, C3 roster/inj, C4 team HCA)."""
    if games_df is None or games_df.empty:
        return pd.DataFrame()

    tid_to_idx = {tid: i for i, tid in enumerate(team_ids)}
    n_teams = len(team_ids)

    g_all = games_df[games_df["home_tid"].isin(tid_to_idx) & games_df["away_tid"].isin(tid_to_idx)].copy()
    g_all = g_all.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if g_all.empty:
        return pd.DataFrame()

    plogs_by_gid: dict[str, list[tuple[int, int, float, float, float, float]]] = {}
    if not c2_only and plogs_df is not None and not plogs_df.empty:
        for row in plogs_df.itertuples(index=False):
            plogs_by_gid.setdefault(str(row.game_id), []).append(
                (int(row.team_id), int(row.player_id), float(row.min), float(row.pts), float(row.plus_minus), float(row.gmsc))
            )

    # Prior season parameters (adaptive HCA prior shrunk gently toward 2.0)
    prior_off_c1 = cfg.prior_reversion * prior_summary["sos_off"]
    prior_def_c1 = cfg.prior_reversion * prior_summary["sos_def"]
    prior_off_c2 = cfg.prior_reversion * prior_summary["sos_off_damped"]
    prior_def_c2 = cfg.prior_reversion * prior_summary["sos_def_damped"]
    prior_mu = float(prior_summary["sos_mu"])
    prior_hca_c1 = 0.75 * float(prior_summary["sos_hca"]) + 0.25 * 2.0
    prior_hca_c2 = 0.75 * float(prior_summary["sos_hca_damped"]) + 0.25 * 2.0
    prior_pace_mu = float(prior_summary["sos_pace_mu"])
    prior_pace_r = cfg.prior_pace_reversion * prior_summary["sos_pace"]
    prior_ff = {
        k: (cfg.prior_ff_reversion * v[0], cfg.prior_ff_reversion * v[1], float(v[2]))
        for k, v in prior_summary["ff"].items()
    }
    player_prev = prior_summary["player_prev"]

    # Prior team home/away excess HCA counters (decayed by 0.5x vs current season)
    th_h_sum = 0.5 * prior_summary["team_hca_home_sum"].copy()
    th_h_n = 0.5 * prior_summary["team_hca_home_n"].copy()
    th_a_sum = 0.5 * prior_summary["team_hca_away_sum"].copy()
    th_a_n = 0.5 * prior_summary["team_hca_away_n"].copy()

    past_dates: list[pd.Timestamp] = []
    past_h_idx: list[int] = []
    past_a_idx: list[int] = []
    past_h_ortg: list[float] = []
    past_a_ortg: list[float] = []
    past_h_ortg_d: list[float] = []
    past_a_ortg_d: list[float] = []
    past_pace: list[float] = []
    past_ff: dict[str, tuple[list[float], list[float]]] = {
        k: ([], []) for k in ("efg", "tov", "oreb", "ftr")
    }

    team_gp_arr = np.zeros(n_teams, dtype=int)
    team_margins: list[list[float]] = [[] for _ in range(n_teams)]
    team_game_dates: list[list[pd.Timestamp]] = [[] for _ in range(n_teams)]
    team_roster_pids: dict[int, set[int]] = {tid: set() for tid in team_ids}
    player_state: dict[int, dict[str, Any]] = {}

    records: list[dict[str, Any]] = []
    unique_dates = g_all["game_date"].drop_duplicates().sort_values().tolist()

    for curr_date in unique_dates:
        day_games = g_all[g_all["game_date"] == curr_date]

        lam_prior_vec = cfg.lambda_prior0 * np.maximum(0.0, 1.0 - team_gp_arr / float(cfg.prior_decay_games))
        lam_prior_pace = cfg.lambda_pace * np.maximum(0.0, 1.0 - team_gp_arr / float(cfg.prior_decay_games))
        lam_prior_ff = cfg.lambda_ff * np.maximum(0.0, 1.0 - team_gp_arr / float(cfg.prior_decay_games))

        if past_dates:
            dt_days = np.array([(curr_date - d).days for d in past_dates], dtype=float)
            w = np.power(0.5, dt_days / float(half_life_days))
            h_arr = np.asarray(past_h_idx, dtype=int)
            a_arr = np.asarray(past_a_idx, dtype=int)

            _, hca_c1, off_c1, def_c1 = solve_asymmetric_ridge(
                h_arr, a_arr,
                np.asarray(past_h_ortg, dtype=float),
                np.asarray(past_a_ortg, dtype=float),
                w, n_teams, prior_off_c1, prior_def_c1, prior_mu, prior_hca_c1,
                lam_team=lam_zero, lam_hca=cfg.lambda_hca_v2, lam_prior_vec=lam_prior_vec,
            )
            pace_mu, pace_r = solve_symmetric_pace_ridge(
                h_arr, a_arr, np.asarray(past_pace, dtype=float), w, n_teams,
                prior_pace_r, prior_pace_mu, lam_team=4.0, lam_prior_vec=lam_prior_pace,
            )
            if not c2_only:
                _, hca_c2, off_c2, def_c2 = solve_asymmetric_ridge(
                    h_arr, a_arr,
                    np.asarray(past_h_ortg_d, dtype=float),
                    np.asarray(past_a_ortg_d, dtype=float),
                    w, n_teams, prior_off_c2, prior_def_c2, prior_mu, prior_hca_c2,
                    lam_team=lam_zero, lam_hca=cfg.lambda_hca_v2, lam_prior_vec=lam_prior_vec,
                )
                ff_solved: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for k in ("efg", "tov", "oreb", "ftr"):
                    po_f, pd_f, pm_f = prior_ff[k]
                    _, _, o_f, d_f = solve_asymmetric_ridge(
                        h_arr, a_arr,
                        np.asarray(past_ff[k][0], dtype=float),
                        np.asarray(past_ff[k][1], dtype=float),
                        w, n_teams, po_f, pd_f, pm_f, 0.0,
                        lam_team=6.0, lam_hca=cfg.lambda_ff, lam_prior_vec=lam_prior_ff,
                    )
                    ff_solved[k] = (o_f, d_f)
        else:
            denom0 = np.maximum(1e-9, lam_prior_vec + lam_zero)
            scale0 = lam_prior_vec / denom0
            hca_c1 = prior_hca_c1
            off_c1 = scale0 * prior_off_c1
            def_c1 = scale0 * prior_def_c1
            pace_mu = prior_pace_mu
            pace_r = (lam_prior_pace / np.maximum(1e-9, lam_prior_pace + 4.0)) * prior_pace_r
            if not c2_only:
                hca_c2 = prior_hca_c2
                off_c2 = scale0 * prior_off_c2
                def_c2 = scale0 * prior_def_c2
                ff_solved = {
                    k: (
                        (lam_prior_ff / np.maximum(1e-9, lam_prior_ff + 6.0)) * prior_ff[k][0],
                        (lam_prior_ff / np.maximum(1e-9, lam_prior_ff + 6.0)) * prior_ff[k][1],
                    )
                    for k in ("efg", "tov", "oreb", "ftr")
                }

        if not c2_only:
            team_w_sums = np.zeros(n_teams, dtype=float)
            for idx in range(n_teams):
                if team_game_dates[idx]:
                    d_arr = np.array([(curr_date - d).days for d in team_game_dates[idx]], dtype=float)
                    team_w_sums[idx] = float(np.sum(np.power(0.5, d_arr / float(half_life_days))))

            eff_n_hca = np.minimum(th_h_n, th_a_n)
            raw_team_hca = np.where(
                eff_n_hca > 0.0,
                0.5 * ((th_h_sum / np.maximum(1e-9, th_h_n)) - (th_a_sum / np.maximum(1e-9, th_a_n))) - hca_c1,
                0.0,
            )
            shrunk_team_hca = raw_team_hca * (eff_n_hca / (eff_n_hca + cfg.team_hca_shrink_games))

        for row in day_games.itertuples(index=False):
            gid = str(row.game_id)
            h_tid = int(row.home_tid)
            a_tid = int(row.away_tid)
            hi = tid_to_idx[h_tid]
            ai = tid_to_idx[a_tid]

            h_gp = int(team_gp_arr[hi])
            a_gp = int(team_gp_arr[ai])
            pace_p = float(np.clip(pace_mu + pace_r[hi] + pace_r[ai], 88.0, 112.0))
            mu_c1 = ((off_c1[hi] - def_c1[hi]) - (off_c1[ai] - def_c1[ai]) + hca_c1) * (pace_p / 100.0)

            if c2_only:
                records.append({
                    "game_id": gid,
                    "home_gp": h_gp,
                    "away_gp": a_gp,
                    "actual_margin": float(row.home_margin),
                    "mu_v2_sos_decoupled_C1": float(mu_c1),
                })
                continue

            mu_c2 = ((off_c2[hi] - def_c2[hi]) - (off_c2[ai] - def_c2[ai]) + hca_c2) * (pace_p / 100.0)

            game_plogs = plogs_by_gid.get(gid, [])
            h_active = {pid for tid, pid, *_ in game_plogs if tid == h_tid}
            a_active = {pid for tid, pid, *_ in game_plogs if tid == a_tid}

            h_m36 = (float(np.mean(team_margins[hi])) * 0.75) if team_margins[hi] else 0.0
            a_m36 = (float(np.mean(team_margins[ai])) * 0.75) if team_margins[ai] else 0.0

            h_inj_v2, h_ret_v2, h_inj_det = _compute_v2_roster_and_injuries_for_game(
                h_tid, h_gp, team_w_sums[hi], float(lam_prior_vec[hi]), lam_zero, half_life_days,
                h_m36, h_active, team_roster_pids[h_tid], player_state, player_prev, curr_date, cfg,
            )
            a_inj_v2, a_ret_v2, a_inj_det = _compute_v2_roster_and_injuries_for_game(
                a_tid, a_gp, team_w_sums[ai], float(lam_prior_vec[ai]), lam_zero, half_life_days,
                a_m36, a_active, team_roster_pids[a_tid], player_state, player_prev, curr_date, cfg,
            )

            efg_o, efg_d = ff_solved["efg"]
            tov_o, tov_d = ff_solved["tov"]
            oreb_o, oreb_d = ff_solved["oreb"]
            ftr_o, ftr_d = ff_solved["ftr"]

            records.append({
                "game_id": gid,
                "game_date": curr_date,
                "season": str(row.season),
                "home_tid": h_tid,
                "away_tid": a_tid,
                "home_tri": str(row.home_tri),
                "away_tri": str(row.away_tri),
                "home_gp": h_gp,
                "away_gp": a_gp,
                "actual_margin": float(row.home_margin),
                "home_win": int(row.home_win),
                "mu_v2_sos_decoupled_C1": float(mu_c1),
                "mu_v2_blowout_damped_C2": float(mu_c2),
                "raw_net_inj_C3": float(a_inj_v2 - h_inj_v2),
                "raw_net_ret_C3": float(h_ret_v2 - a_ret_v2),
                "h_inj_v2": float(h_inj_v2),
                "a_inj_v2": float(a_inj_v2),
                "h_ret_v2": float(h_ret_v2),
                "a_ret_v2": float(a_ret_v2),
                "h_inj_details_v2": h_inj_det,
                "a_inj_details_v2": a_inj_det,
                "team_hca_edge": float(shrunk_team_hca[hi]),
                "pace_pred_v2": pace_p,
                "rest_diff": float(np.clip(int(row.home_rest) - int(row.away_rest), -3, 3)),
                "b2b_diff": float(int(row.away_b2b) - int(row.home_b2b)),
                "three_in_four_diff": float(int(row.away_3in4) - int(row.home_3in4)),
                "away_road_fatigue": float(min(5, max(0, int(row.away_road_trip_len) - 1))),
                "efg_edge_v2": float((efg_o[hi] + efg_d[ai]) - (efg_o[ai] + efg_d[hi])),
                "tov_edge_v2": float((tov_o[ai] + tov_d[hi]) - (tov_o[hi] + tov_d[ai])),
                "oreb_edge_v2": float((oreb_o[hi] + oreb_d[ai]) - (oreb_o[ai] + oreb_d[hi])),
                "ftr_edge_v2": float((ftr_o[hi] + ftr_d[ai]) - (ftr_o[ai] + ftr_d[hi])),
            })

        # Strictly update state AFTER all games on curr_date are scored
        for row in day_games.itertuples(index=False):
            gid = str(row.game_id)
            h_tid = int(row.home_tid)
            a_tid = int(row.away_tid)
            hi = tid_to_idx[h_tid]
            ai = tid_to_idx[a_tid]

            yh = float(row.home_ortg)
            ya = float(row.away_ortg)

            past_dates.append(curr_date)
            past_h_idx.append(hi)
            past_a_idx.append(ai)
            past_h_ortg.append(yh)
            past_a_ortg.append(ya)
            past_pace.append(float(row.pace))
            team_gp_arr[hi] += 1
            team_gp_arr[ai] += 1

            if c2_only:
                continue

            yh_d, ya_d = damp_blowout_ortg(np.array([yh]), np.array([ya]), cap=cfg.blowout_cap_ortg)
            past_h_ortg_d.append(float(yh_d[0]))
            past_a_ortg_d.append(float(ya_d[0]))

            past_ff["efg"][0].append(float(row.home_efg))
            past_ff["efg"][1].append(float(row.away_efg))
            past_ff["tov"][0].append(float(row.home_tov_pct))
            past_ff["tov"][1].append(float(row.away_tov_pct))
            past_ff["oreb"][0].append(float(row.home_oreb_pct))
            past_ff["oreb"][1].append(float(row.away_oreb_pct))
            past_ff["ftr"][0].append(float(row.home_ftr))
            past_ff["ftr"][1].append(float(row.away_ftr))

            net_h = yh - ya
            th_h_sum[hi] += net_h
            th_h_n[hi] += 1.0
            th_a_sum[ai] += -net_h
            th_a_n[ai] += 1.0

            team_margins[hi].append(float(row.home_margin))
            team_margins[ai].append(-float(row.home_margin))
            team_game_dates[hi].append(curr_date)
            team_game_dates[ai].append(curr_date)

            for tid, pid, p_min, p_pts, p_pm, p_gmsc in plogs_by_gid.get(gid, []):
                if tid not in team_roster_pids:
                    continue
                team_roster_pids[tid].add(pid)
                st = player_state.get(pid)
                if st is None:
                    st = {
                        "latest_tid": tid,
                        "last_date": curr_date,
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
                st["last_date"] = curr_date
                st["all_min"] += p_min
                st["all_gmsc"] += p_gmsc
                st["all_pm"] += p_pm
                st["team_gp"][tid] = st["team_gp"].get(tid, 0) + 1
                st["team_min"][tid] = st["team_min"].get(tid, 0.0) + p_min
                st["team_pts"][tid] = st["team_pts"].get(tid, 0.0) + p_pts
                st["team_dates"].setdefault(tid, []).append(curr_date)

    return pd.DataFrame(records)


_CTX_FEATURE_COLS = [
    "rest_diff",
    "b2b_diff",
    "three_in_four_diff",
    "away_road_fatigue",
    "efg_edge",
    "tov_edge",
    "oreb_edge",
    "ftr_edge",
]

_CTX_FEATURE_COLS_V2 = [
    "rest_diff",
    "b2b_diff",
    "three_in_four_diff",
    "away_road_fatigue",
    "efg_edge_v2",
    "tov_edge_v2",
    "oreb_edge_v2",
    "ftr_edge_v2",
    "team_hca_edge",
]


def _fit_injury_scale(train_df: pd.DataFrame) -> float:
    """Fit regularized scalar multiplier for B2 injury impact strictly on prior seasons."""
    if train_df is None or train_df.empty:
        return 1.0
    x = train_df["raw_net_inj_B2"].to_numpy(dtype=float)
    y = train_df["actual_margin"].to_numpy(dtype=float) - train_df["mu_sos_ridge_B1"].to_numpy(dtype=float)
    lam = 800.0
    beta = (float(np.dot(x, y)) + lam * 1.0) / (float(np.dot(x, x)) + lam)
    return float(np.clip(beta, 0.25, 1.75))


def _fit_v2_roster_scales(train_df: pd.DataFrame) -> tuple[float, float]:
    """Fit regularized (beta_inj, beta_ret) multipliers for C3 strictly on prior seasons (built on C1)."""
    if train_df is None or len(train_df) < 100:
        return 1.0, 0.35
    x1 = train_df["raw_net_inj_C3"].to_numpy(dtype=float)
    x2 = train_df["raw_net_ret_C3"].to_numpy(dtype=float)
    y = train_df["actual_margin"].to_numpy(dtype=float) - train_df["mu_v2_sos_decoupled_C1"].to_numpy(dtype=float)
    X = np.column_stack([x1, x2])
    P = np.diag([500.0, 500.0])
    prior = np.array([1.0, 0.35], dtype=float)
    beta = np.linalg.solve(X.T @ X + P, X.T @ y + P @ prior)
    return float(np.clip(beta[0], 0.25, 2.0)), float(np.clip(beta[1], 0.0, 1.5))


def _fit_context_ridge(
    train_df: pd.DataFrame,
    lam: float,
    feature_cols: list[str] = _CTX_FEATURE_COLS,
    base_mu_col: str = "mu_player_impact_B2",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit L2-regularized contextual/Four-Factors residual layer strictly on prior seasons."""
    k = len(feature_cols)
    if train_df is None or len(train_df) < 100:
        return np.zeros(k), np.zeros(k), np.ones(k)
    X_raw = train_df[feature_cols].to_numpy(dtype=float)
    mu_x = np.mean(X_raw, axis=0)
    sd_x = np.std(X_raw, axis=0)
    sd_x = np.where(sd_x > 1e-6, sd_x, 1.0)
    X = (X_raw - mu_x) / sd_x
    y = train_df["actual_margin"].to_numpy(dtype=float) - train_df[base_mu_col].to_numpy(dtype=float)
    beta = np.linalg.solve(X.T @ X + lam * np.eye(k), X.T @ y)
    return beta, mu_x, sd_x


def _fit_dynamic_sigma(train_df: pd.DataFrame, reg: float = 10.0) -> dict[str, float]:
    """Fit heteroskedastic Gaussian variance model strictly on prior seasons' B3 residuals."""
    if train_df is None or len(train_df) < 150:
        return {"sigma0_sq": SIGMA_MARGIN ** 2, "c_pace": 0.0, "c_3pa": 0.0, "c_abs_mu": 0.0}

    resid = train_df["actual_margin"].to_numpy(dtype=float) - train_df["mu_context_4f_B3"].to_numpy(dtype=float)
    r2 = resid ** 2
    emp_var = float(np.mean(r2))
    pace_c = train_df["pace_pred"].to_numpy(dtype=float) - 99.0
    fg3_c = (train_df["fg3a_pred"].to_numpy(dtype=float) - 0.39) * 10.0
    abs_mu_c = np.abs(train_df["mu_context_4f_B3"].to_numpy(dtype=float)) - 5.0

    def _nll(params: np.ndarray) -> float:
        s0_sq, cp, c3, cm = params
        var = np.clip(s0_sq + cp * pace_c + c3 * fg3_c + cm * abs_mu_c, 10.5 ** 2, 18.0 ** 2)
        nll = 0.5 * float(np.mean(np.log(var) + r2 / var))
        penalty = (reg / len(r2)) * (cp ** 2 + c3 ** 2 + cm ** 2)
        return nll + penalty

    res = minimize(
        _nll,
        x0=np.array([emp_var, 0.0, 0.0, 0.0], dtype=float),
        method="L-BFGS-B",
        bounds=[(11.0 ** 2, 16.5 ** 2), (-5.0, 5.0), (-15.0, 15.0), (-3.0, 3.0)],
    )
    if res.success and np.all(np.isfinite(res.x)):
        s0_sq, cp, c3, cm = [float(v) for v in res.x]
    else:
        s0_sq, cp, c3, cm = float(np.clip(emp_var, 11.0 ** 2, 16.5 ** 2)), 0.0, 0.0, 0.0
    return {"sigma0_sq": s0_sq, "c_pace": cp, "c_3pa": c3, "c_abs_mu": cm}


def predict_dynamic_sigma(
    df: pd.DataFrame,
    sigma_params: dict[str, float],
    inj_var: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Compute game-specific margin SD from pre-game pace, 3PA rate, |mu|, and injury variance."""
    pace_c = df["pace_pred"].to_numpy(dtype=float) - 99.0
    fg3_c = (df["fg3a_pred"].to_numpy(dtype=float) - 0.39) * 10.0
    abs_mu_c = np.abs(df["mu_context_4f_B3"].to_numpy(dtype=float)) - 5.0
    base_var = np.clip(
        sigma_params["sigma0_sq"]
        + sigma_params["c_pace"] * pace_c
        + sigma_params["c_3pa"] * fg3_c
        + sigma_params["c_abs_mu"] * abs_mu_c,
        10.5 ** 2,
        18.0 ** 2,
    )
    return np.sqrt(base_var + np.asarray(inj_var, dtype=float))


def compute_causal_rolling_sigma(
    df_season: pd.DataFrame,
    mu_col: str,
    prior_residuals: np.ndarray,
    window: int = 800,
) -> np.ndarray:
    """Compute strictly causal trailing-window empirical margin SD (using only games on dates < curr_date)."""
    n = len(df_season)
    out = np.empty(n, dtype=float)
    buf = list(prior_residuals[-window:]) if len(prior_residuals) > 0 else []

    dates = df_season["game_date"].to_numpy()
    y = df_season["actual_margin"].to_numpy(dtype=float)
    mu = df_season[mu_col].to_numpy(dtype=float)

    uniq_dates = pd.unique(dates)
    for dt in uniq_dates:
        idx = np.where(dates == dt)[0]
        if len(buf) >= 30:
            sd_now = float(np.clip(np.sqrt(np.mean(np.square(buf[-window:]))), 11.0, 17.5))
        else:
            sd_now = SIGMA_MARGIN
        out[idx] = sd_now
        # Update buffer strictly AFTER scoring all games on date dt
        buf.extend((y[idx] - mu[idx]).tolist())
    return out


def run_walkforward_backtest(
    games_by_season: dict[str, pd.DataFrame],
    plogs_by_season: dict[str, pd.DataFrame],
    seed_season: str,
    eval_seasons: list[str],
    cfg: RidgeModelConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Phase 1 strictly expanding out-of-sample walk-forward backtest (Models A & B1-B4)."""
    cfg = cfg or RidgeModelConfig()
    all_seasons = [seed_season, *eval_seasons]

    tid_set: set[int] = set()
    for s in all_seasons:
        g = games_by_season.get(s)
        if g is not None and not g.empty:
            tid_set.update(int(x) for x in g["home_tid"].unique())
            tid_set.update(int(x) for x in g["away_tid"].unique())
    team_ids = sorted(tid_set)

    prior_summary = _build_prior_season_summary(pd.DataFrame(), pd.DataFrame(), team_ids, cfg)
    raw_by_season: dict[str, pd.DataFrame] = {}

    for s in all_seasons:
        g_s = games_by_season.get(s, pd.DataFrame())
        p_s = plogs_by_season.get(s, pd.DataFrame())
        raw_by_season[s] = generate_season_raw_features(g_s, p_s, prior_summary, team_ids, cfg)
        prior_summary = _build_prior_season_summary(g_s, p_s, team_ids, cfg)

    train_frames: list[pd.DataFrame] = []
    seed_df = raw_by_season.get(seed_season, pd.DataFrame()).copy()
    if not seed_df.empty:
        seed_df["mu_player_impact_B2"] = seed_df["mu_sos_ridge_B1"] + seed_df["raw_net_inj_B2"]
        seed_df["mu_context_4f_B3"] = seed_df["mu_player_impact_B2"]
        train_frames.append(seed_df)

    eval_frames: list[pd.DataFrame] = []
    fitted_params_by_season: dict[str, Any] = {}

    for s in eval_seasons:
        df_s = raw_by_season.get(s, pd.DataFrame()).copy()
        if df_s.empty:
            continue

        train_df = pd.concat(train_frames, ignore_index=True) if train_frames else pd.DataFrame()
        train_fit = train_df[(train_df["home_gp"] >= 3) & (train_df["away_gp"] >= 3)] if not train_df.empty else train_df

        beta_inj = _fit_injury_scale(train_fit)
        if not train_fit.empty:
            train_fit = train_fit.copy()
            train_fit["mu_player_impact_B2"] = train_fit["mu_sos_ridge_B1"] + beta_inj * train_fit["raw_net_inj_B2"]
        beta_ctx, mu_x, sd_x = _fit_context_ridge(train_fit, lam=cfg.lambda_context)

        if not train_fit.empty:
            X_tr = (train_fit[_CTX_FEATURE_COLS].to_numpy(dtype=float) - mu_x) / sd_x
            train_fit["mu_context_4f_B3"] = train_fit["mu_player_impact_B2"] + X_tr @ beta_ctx

        emp_sigma_b1 = float(
            np.sqrt(np.mean((train_fit["actual_margin"] - train_fit["mu_sos_ridge_B1"]) ** 2))
        ) if not train_fit.empty else SIGMA_MARGIN
        emp_sigma_b2 = float(
            np.sqrt(np.mean((train_fit["actual_margin"] - train_fit["mu_player_impact_B2"]) ** 2))
        ) if not train_fit.empty else SIGMA_MARGIN
        emp_sigma_b3 = float(
            np.sqrt(np.mean((train_fit["actual_margin"] - train_fit["mu_context_4f_B3"]) ** 2))
        ) if not train_fit.empty else SIGMA_MARGIN
        sigma_params = _fit_dynamic_sigma(train_fit, reg=cfg.sigma_reg)

        df_s["beta_inj"] = beta_inj
        df_s["sigma_sos_ridge_B1"] = emp_sigma_b1
        df_s["mu_player_impact_B2"] = df_s["mu_sos_ridge_B1"] + beta_inj * df_s["raw_net_inj_B2"]
        df_s["sigma_player_impact_B2"] = emp_sigma_b2

        X_ev = (df_s[_CTX_FEATURE_COLS].to_numpy(dtype=float) - mu_x) / sd_x
        df_s["mu_context_4f_B3"] = df_s["mu_player_impact_B2"] + X_ev @ beta_ctx
        df_s["sigma_context_4f_B3"] = emp_sigma_b3

        df_s["mu_dynamic_sigma_B4"] = df_s["mu_context_4f_B3"]
        df_s["sigma_dynamic_sigma_B4"] = predict_dynamic_sigma(df_s, sigma_params, inj_var=0.0)

        for m in MODEL_NAMES:
            df_s[f"p_home_{m}"] = norm.cdf(df_s[f"mu_{m}"].to_numpy(dtype=float) / df_s[f"sigma_{m}"].to_numpy(dtype=float))

        fitted_params_by_season[s] = {
            "beta_inj": round(beta_inj, 4),
            "emp_sigma_B1": round(emp_sigma_b1, 3),
            "emp_sigma_B2": round(emp_sigma_b2, 3),
            "emp_sigma_B3": round(emp_sigma_b3, 3),
            "ctx_weights": {col: round(float(b), 4) for col, b in zip(_CTX_FEATURE_COLS, beta_ctx)},
            "dynamic_sigma_params": {k: round(float(v), 4) for k, v in sigma_params.items()},
        }

        eval_frames.append(df_s)
        train_frames.append(df_s)

    combined = pd.concat(eval_frames, ignore_index=True) if eval_frames else pd.DataFrame()
    return combined, fitted_params_by_season


def run_phase1_5_walkforward_backtest(
    games_by_season: dict[str, pd.DataFrame],
    plogs_by_season: dict[str, pd.DataFrame],
    seed_season: str,
    eval_seasons: list[str],
    cfg: RidgeModelConfig | None = None,
    cv_half_lives: tuple[float, ...] = (45.0, 75.0, 120.0),
    cv_lam_zeros: tuple[float, ...] = (1.0, 2.0, 4.0),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Phase 1.5 strictly causal walk-forward ablation (baseline_A, phase1_B3, C1-C4).

    Nested prior-season CV tunes (half_life_days, lam_zero) strictly on completed prior seasons
    before generating C1-C4 predictions for each evaluation season. C2 (blowout damping) is
    reported as a standalone negative ablation; C3 and C4 build directly on un-damped C1.
    """
    cfg = cfg or RidgeModelConfig()
    all_seasons = [seed_season, *eval_seasons]

    # 1. Run Phase 1 references (baseline_A and phase1_B3) cleanly
    p1_df, _ = run_walkforward_backtest(
        games_by_season, plogs_by_season, seed_season=seed_season, eval_seasons=eval_seasons, cfg=cfg
    )

    tid_set: set[int] = set()
    for s in all_seasons:
        g = games_by_season.get(s)
        if g is not None and not g.empty:
            tid_set.update(int(x) for x in g["home_tid"].unique())
            tid_set.update(int(x) for x in g["away_tid"].unique())
    team_ids = sorted(tid_set)

    # Precompute end-of-season summaries strictly chronologically (summary[i] = summary before season i)
    prior_before_season: dict[str, dict[str, Any]] = {}
    running_prior = _build_prior_season_summary(pd.DataFrame(), pd.DataFrame(), team_ids, cfg)
    for s in all_seasons:
        prior_before_season[s] = running_prior
        g_s = games_by_season.get(s, pd.DataFrame())
        p_s = plogs_by_season.get(s, pd.DataFrame())
        running_prior = _build_prior_season_summary(g_s, p_s, team_ids, cfg)

    # Cache fast C1-only CV grid runs separately from full feature runs (exact identical C1 scores, ~15x faster)
    c1_grid_cache: dict[tuple[str, float, float], pd.DataFrame] = {}
    full_v2_cache: dict[tuple[str, float, float], pd.DataFrame] = {}

    def _get_v2_c1_only(s: str, hl: float, lz: float) -> pd.DataFrame:
        key = (s, float(hl), float(lz))
        if key not in c1_grid_cache:
            c1_grid_cache[key] = generate_season_v2_features(
                games_by_season.get(s, pd.DataFrame()),
                plogs_by_season.get(s, pd.DataFrame()),
                prior_before_season[s],
                team_ids,
                cfg,
                half_life_days=hl,
                lam_zero=lz,
                c2_only=True,
            )
        return c1_grid_cache[key]

    def _get_v2_season(s: str, hl: float, lz: float) -> pd.DataFrame:
        key = (s, float(hl), float(lz))
        if key not in full_v2_cache:
            full_v2_cache[key] = generate_season_v2_features(
                games_by_season.get(s, pd.DataFrame()),
                plogs_by_season.get(s, pd.DataFrame()),
                prior_before_season[s],
                team_ids,
                cfg,
                half_life_days=hl,
                lam_zero=lz,
                c2_only=False,
            )
        return full_v2_cache[key]

    completed_prior_seasons = [seed_season]
    prior_resid_c1 = np.array([], dtype=float)
    prior_resid_c2 = np.array([], dtype=float)
    prior_resid_c3 = np.array([], dtype=float)
    prior_resid_c4 = np.array([], dtype=float)

    eval_frames: list[pd.DataFrame] = []
    fitted_params_by_season: dict[str, Any] = {}

    for s in eval_seasons:
        g_s = games_by_season.get(s, pd.DataFrame())
        if g_s.empty:
            continue

        # 2. Nested prior-season CV: select best (half_life, lam_zero) on un-damped C1 strictly on completed_prior_seasons
        best_score = float("inf")
        best_hl, best_lz = cv_half_lives[0], cv_lam_zeros[0]
        cv_grid_scores: dict[str, float] = {}

        for hl in cv_half_lives:
            for lz in cv_lam_zeros:
                tr_list = [_get_v2_c1_only(ps, hl, lz) for ps in completed_prior_seasons]
                tr_all = pd.concat([d for d in tr_list if not d.empty], ignore_index=True)
                tr_sub = tr_all[(tr_all["home_gp"] >= 3) & (tr_all["away_gp"] >= 3)]
                if tr_sub.empty:
                    continue
                err = tr_sub["actual_margin"].to_numpy(dtype=float) - tr_sub["mu_v2_sos_decoupled_C1"].to_numpy(dtype=float)
                rmse_cv = float(np.sqrt(np.mean(err ** 2)))
                cv_grid_scores[f"hl{int(hl)}_lz{lz:g}"] = round(rmse_cv, 4)
                if rmse_cv < best_score:
                    best_score = rmse_cv
                    best_hl, best_lz = hl, lz

        # 3. Fit C3 (beta_inj, beta_ret) and C4 context ridge strictly on completed_prior_seasons using chosen (hl, lz)
        tr_list = [_get_v2_season(ps, best_hl, best_lz) for ps in completed_prior_seasons]
        train_df = pd.concat([d for d in tr_list if not d.empty], ignore_index=True)
        train_fit = train_df[(train_df["home_gp"] >= 3) & (train_df["away_gp"] >= 3)].copy()

        beta_inj_v2, beta_ret_v2 = _fit_v2_roster_scales(train_fit)
        train_fit["mu_v2_roster_inj_C3"] = (
            train_fit["mu_v2_sos_decoupled_C1"]
            + beta_inj_v2 * train_fit["raw_net_inj_C3"]
            + beta_ret_v2 * train_fit["raw_net_ret_C3"]
        )
        beta_ctx_v2, mu_x_v2, sd_x_v2 = _fit_context_ridge(
            train_fit,
            lam=cfg.lambda_context,
            feature_cols=_CTX_FEATURE_COLS_V2,
            base_mu_col="mu_v2_roster_inj_C3",
        )
        X_tr_v2 = (train_fit[_CTX_FEATURE_COLS_V2].to_numpy(dtype=float) - mu_x_v2) / sd_x_v2
        train_fit["mu_v2_full_context_C4"] = train_fit["mu_v2_roster_inj_C3"] + X_tr_v2 @ beta_ctx_v2

        # Seed causal rolling sigma buffers from seed_season on first eval season
        if len(prior_resid_c4) == 0 and not train_fit.empty:
            prior_resid_c1 = (train_fit["actual_margin"] - train_fit["mu_v2_sos_decoupled_C1"]).to_numpy(dtype=float)
            prior_resid_c2 = (train_fit["actual_margin"] - train_fit["mu_v2_blowout_damped_C2"]).to_numpy(dtype=float)
            prior_resid_c3 = (train_fit["actual_margin"] - train_fit["mu_v2_roster_inj_C3"]).to_numpy(dtype=float)
            prior_resid_c4 = (train_fit["actual_margin"] - train_fit["mu_v2_full_context_C4"]).to_numpy(dtype=float)

        # 4. Predict season s strictly out-of-sample
        df_v2 = _get_v2_season(s, best_hl, best_lz).copy()
        df_v2["beta_inj_v2"] = beta_inj_v2
        df_v2["beta_ret_v2"] = beta_ret_v2
        df_v2["mu_v2_roster_inj_C3"] = (
            df_v2["mu_v2_sos_decoupled_C1"]
            + beta_inj_v2 * df_v2["raw_net_inj_C3"]
            + beta_ret_v2 * df_v2["raw_net_ret_C3"]
        )
        X_ev_v2 = (df_v2[_CTX_FEATURE_COLS_V2].to_numpy(dtype=float) - mu_x_v2) / sd_x_v2
        df_v2["mu_v2_full_context_C4"] = df_v2["mu_v2_roster_inj_C3"] + X_ev_v2 @ beta_ctx_v2

        # Era-adaptive causal rolling sigma (trailing 800 prior out-of-sample games, strictly < curr_date)
        df_v2["sigma_v2_sos_decoupled_C1"] = compute_causal_rolling_sigma(
            df_v2, "mu_v2_sos_decoupled_C1", prior_resid_c1, window=cfg.rolling_sigma_window
        )
        df_v2["sigma_v2_blowout_damped_C2"] = compute_causal_rolling_sigma(
            df_v2, "mu_v2_blowout_damped_C2", prior_resid_c2, window=cfg.rolling_sigma_window
        )
        df_v2["sigma_v2_roster_inj_C3"] = compute_causal_rolling_sigma(
            df_v2, "mu_v2_roster_inj_C3", prior_resid_c3, window=cfg.rolling_sigma_window
        )
        df_v2["sigma_v2_full_context_C4"] = compute_causal_rolling_sigma(
            df_v2, "mu_v2_full_context_C4", prior_resid_c4, window=cfg.rolling_sigma_window
        )

        for m in ("v2_sos_decoupled_C1", "v2_blowout_damped_C2", "v2_roster_inj_C3", "v2_full_context_C4"):
            df_v2[f"p_home_{m}"] = norm.cdf(
                df_v2[f"mu_{m}"].to_numpy(dtype=float) / df_v2[f"sigma_{m}"].to_numpy(dtype=float)
            )

        # Merge Phase 1 references (baseline_A and phase1_B3) by game_id for apples-to-apples comparison
        p1_s = p1_df[p1_df["season"] == s][
            [
                "game_id",
                "mu_baseline_A", "sigma_baseline_A", "p_home_baseline_A",
                "mu_context_4f_B3", "sigma_context_4f_B3", "p_home_context_4f_B3",
            ]
        ].rename(columns={
            "mu_context_4f_B3": "mu_phase1_B3",
            "sigma_context_4f_B3": "sigma_phase1_B3",
            "p_home_context_4f_B3": "p_home_phase1_B3",
        })
        merged_s = df_v2.merge(p1_s, on="game_id", how="inner")

        # Update causal residual buffers with season s's out-of-sample residuals for next season
        prior_resid_c1 = np.concatenate([prior_resid_c1, (merged_s["actual_margin"] - merged_s["mu_v2_sos_decoupled_C1"]).to_numpy(dtype=float)])
        prior_resid_c2 = np.concatenate([prior_resid_c2, (merged_s["actual_margin"] - merged_s["mu_v2_blowout_damped_C2"]).to_numpy(dtype=float)])
        prior_resid_c3 = np.concatenate([prior_resid_c3, (merged_s["actual_margin"] - merged_s["mu_v2_roster_inj_C3"]).to_numpy(dtype=float)])
        prior_resid_c4 = np.concatenate([prior_resid_c4, (merged_s["actual_margin"] - merged_s["mu_v2_full_context_C4"]).to_numpy(dtype=float)])

        fitted_params_by_season[s] = {
            "cv_selected_half_life": best_hl,
            "cv_selected_lam_zero": best_lz,
            "cv_best_prior_rmse": round(best_score, 4),
            "cv_grid_scores": cv_grid_scores,
            "beta_inj_v2": round(beta_inj_v2, 4),
            "beta_ret_v2": round(beta_ret_v2, 4),
            "mean_rolling_sigma_C4": round(float(merged_s["sigma_v2_full_context_C4"].mean()), 3),
            "ctx_weights_v2": {col: round(float(b), 4) for col, b in zip(_CTX_FEATURE_COLS_V2, beta_ctx_v2)},
        }

        eval_frames.append(merged_s)
        completed_prior_seasons.append(s)

    combined = pd.concat(eval_frames, ignore_index=True) if eval_frames else pd.DataFrame()
    return combined, fitted_params_by_season
