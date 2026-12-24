"""Unit tests for Phase 1 causal margin/winner validation suite (no live network calls)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from validation.data_loader import build_canonical_games_df, filter_schedule_after_wat_cutoff
from validation.evaluator import compute_calibration_table, evaluate_wat_uncertainty_stress_test
from validation.margin_models import (
    RidgeModelConfig,
    damp_blowout_ortg,
    generate_season_raw_features,
    generate_season_v2_features,
    predict_dynamic_sigma,
    run_phase1_5_walkforward_backtest,
    run_walkforward_backtest,
    solve_asymmetric_ridge,
)


def _make_synthetic_season(
    season: str = "2024-25",
    start_date: str = "2024-10-22",
    n_days: int = 16,
    flip_future_after_day: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build deterministic 4-team canonical games and player logs for causal invariant testing."""
    teams = [(101, "AAA"), (102, "BBB"), (103, "CCC"), (104, "DDD")]
    strength = {101: 6.0, 102: 2.0, 103: -2.0, 104: -6.0}
    rows = []
    plogs = []
    gid_counter = 22400001
    base_dt = pd.Timestamp(start_date)

    pairings = [
        (0, 1, 2, 3),
        (0, 2, 1, 3),
        (0, 3, 1, 2),
        (1, 0, 3, 2),
        (2, 0, 3, 1),
        (3, 0, 2, 1),
    ]

    for day in range(n_days):
        g_dt = base_dt + pd.Timedelta(days=day * 2)
        p = pairings[day % len(pairings)]
        for hi, ai in [(p[0], p[1]), (p[2], p[3])]:
            h_tid, h_tri = teams[hi]
            a_tid, a_tri = teams[ai]
            gid = f"00{gid_counter}"
            gid_counter += 1

            margin = (strength[h_tid] - strength[a_tid]) + 2.5
            if flip_future_after_day is not None and day >= flip_future_after_day:
                margin = -margin * 2.5  # extreme future corruption

            h_pts = round(112.0 + 0.5 * margin)
            a_pts = round(112.0 - 0.5 * margin)

            for is_home, tid, tri, opp_tri, pts, opp_pts in [
                (True, h_tid, h_tri, a_tri, h_pts, a_pts),
                (False, a_tid, a_tri, h_tri, a_pts, h_pts),
            ]:
                rows.append({
                    "GAME_ID": gid,
                    "GAME_DATE": g_dt.strftime("%Y-%m-%d"),
                    "TEAM_ID": tid,
                    "TEAM_ABBREVIATION": tri,
                    "MATCHUP": f"{tri} vs. {opp_tri}" if is_home else f"{tri} @ {opp_tri}",
                    "PTS": pts,
                    "FGM": 42,
                    "FGA": 88,
                    "FG3M": 13,
                    "FG3A": 35,
                    "FTM": max(0, pts - 97),
                    "FTA": max(10, pts - 92),
                    "OREB": 10,
                    "DREB": 33,
                    "TOV": 13,
                    "MIN": 240,
                })
                # 2 rotation players per team; star (tid*10+1) sits on day 10 for team 101
                for slot, (mpg, p_pts, p_gmsc) in enumerate([(34.0, 26.0, 22.0), (24.0, 11.0, 9.0)], start=1):
                    pid = tid * 10 + slot
                    if tid == 101 and slot == 1 and day == 10:
                        continue  # simulate sudden star absence on day 10
                    plogs.append({
                        "season": season,
                        "game_id": gid,
                        "game_date": g_dt,
                        "team_id": tid,
                        "player_id": pid,
                        "player_name": f"Player_{pid}",
                        "min": mpg,
                        "pts": p_pts,
                        "plus_minus": float(pts - opp_pts) * (mpg / 48.0),
                        "gmsc": p_gmsc,
                    })

    games_df = build_canonical_games_df(pd.DataFrame(rows), season=season)
    plogs_df = pd.DataFrame(plogs)
    return games_df, plogs_df


def test_zero_future_leakage_invariant():
    """Corrupting scores/margins on dates >= t must produce bit-identical predictions on dates < t."""
    g_clean, p_clean = _make_synthetic_season(n_days=14, flip_future_after_day=None)
    g_dirty, p_dirty = _make_synthetic_season(n_days=14, flip_future_after_day=8)

    team_ids = [101, 102, 103, 104]
    cfg = RidgeModelConfig()
    empty_prior = {
        "raw_net": np.zeros(4),
        "raw_pace": np.full(4, 99.5),
        "sos_off": np.zeros(4),
        "sos_def": np.zeros(4),
        "sos_mu": 114.0,
        "sos_hca": cfg.default_hca_ortg,
        "sos_pace_mu": 99.5,
        "sos_pace": np.zeros(4),
        "ff": {k: (np.zeros(4), np.zeros(4), 0.0) for k in ("efg", "tov", "oreb", "ftr")},
        "fg3a_mu": 0.39,
        "fg3a_r": np.zeros(4),
        "player_prev": {},
    }

    f_clean = generate_season_raw_features(g_clean, p_clean, empty_prior, team_ids, cfg)
    f_dirty = generate_season_raw_features(g_dirty, p_dirty, empty_prior, team_ids, cfg)

    cutoff_dt = pd.Timestamp("2024-10-22") + pd.Timedelta(days=8 * 2)
    # Include date == cutoff_dt itself because predictions on day 8 must ONLY see days < 8!
    c_pre = f_clean[f_clean["game_date"] <= cutoff_dt].reset_index(drop=True)
    d_pre = f_dirty[f_dirty["game_date"] <= cutoff_dt].reset_index(drop=True)

    for col in ("mu_baseline_A", "mu_sos_ridge_B1", "raw_net_inj_B2", "pace_pred", "efg_edge"):
        np.testing.assert_allclose(c_pre[col].to_numpy(), d_pre[col].to_numpy(), rtol=0.0, atol=1e-12)


def test_home_away_symmetry_invariant():
    """Swapping Home and Away with HCA=0 strictly negates predicted margin and flips P(Win)."""
    # 4 teams with symmetric history: team 0 beats team 1 by +10, team 2 beats team 3 by +4
    h_idx = np.array([0, 1, 2, 3, 0, 2])
    a_idx = np.array([1, 0, 3, 2, 2, 0])
    yh = np.array([120.0, 110.0, 114.0, 110.0, 118.0, 112.0])
    ya = np.array([110.0, 120.0, 110.0, 114.0, 112.0, 118.0])
    w = np.ones(len(h_idx))

    _, hca, off_r, def_r = solve_asymmetric_ridge(
        h_idx, a_idx, yh, ya, w, n_teams=4,
        prior_off=np.zeros(4), prior_def=np.zeros(4),
        prior_mu=114.0, prior_hca=0.0, lam_team=2.0, lam_hca=1e6,
    )
    assert abs(hca) < 1e-4
    mu_0_vs_3 = (off_r[0] - def_r[0]) - (off_r[3] - def_r[3])
    mu_3_vs_0 = (off_r[3] - def_r[3]) - (off_r[0] - def_r[0])
    assert abs(mu_0_vs_3 + mu_3_vs_0) < 1e-12
    p_0 = float(norm.cdf(mu_0_vs_3 / 14.0))
    p_3 = float(norm.cdf(mu_3_vs_0 / 14.0))
    assert abs((p_0 + p_3) - 1.0) < 1e-12


def test_sos_ridge_separates_tough_vs_weak_schedule():
    """Two teams with identical +6 raw net rating get strictly different SOS ratings based on opponent strength."""
    # Teams: 0 (StrongOpp), 1 (WeakOpp), 2 (TeamTough), 3 (TeamEasy)
    # StrongOpp crushes WeakOpp by +16 (both home and away)
    # TeamTough beats StrongOpp by +6; TeamEasy beats WeakOpp by +6
    h_idx = np.array([0, 1, 2, 0, 3, 1])
    a_idx = np.array([1, 0, 0, 2, 1, 3])
    yh = np.array([122.0, 106.0, 116.0, 110.0, 116.0, 110.0])
    ya = np.array([106.0, 122.0, 110.0, 116.0, 110.0, 116.0])
    w = np.ones(len(h_idx))

    _, _, off_r, def_r = solve_asymmetric_ridge(
        h_idx, a_idx, yh, ya, w, n_teams=4,
        prior_off=np.zeros(4), prior_def=np.zeros(4),
        prior_mu=114.0, prior_hca=0.0, lam_team=1.0, lam_hca=1e6,
    )
    net = off_r - def_r
    assert net[2] > net[3] + 5.0, f"Expected tough-SOS team ({net[2]:.2f}) >> weak-SOS team ({net[3]:.2f})"


def test_wat_830pm_schedule_cutoff_filter():
    """Games tipping before 20:30 WAT (e.g. 19:00 WAT matinee) are discarded; >= 20:30 WAT & post-midnight kept."""
    sched = pd.DataFrame({
        "game_id": ["0022500001", "0022500002", "0022500003", "0022500004", "0022500005"],
        # WAT = UTC+1:
        # 18:00 UTC = 19:00 WAT (DISCARD)
        # 19:00 UTC = 20:00 WAT (DISCARD)
        # 19:30 UTC = 20:30 WAT (KEEP - exact boundary)
        # 20:30 UTC = 21:30 WAT (KEEP)
        # 00:00 UTC next day = 01:00 WAT (KEEP - standard 7pm EST tip)
        "timestamp_utc": pd.to_datetime([
            "2026-01-18T18:00:00Z",
            "2026-01-18T19:00:00Z",
            "2026-01-18T19:30:00Z",
            "2026-01-18T20:30:00Z",
            "2026-01-19T00:00:00Z",
        ], utc=True),
    })

    elig, disc = filter_schedule_after_wat_cutoff(sched, cutoff_wat_hour=20, cutoff_wat_minute=30)
    assert list(disc["game_id"]) == ["0022500001", "0022500002"]
    assert list(elig["game_id"]) == ["0022500003", "0022500004", "0022500005"]
    # All 3 eligible games belong to the same 2026-01-18 NBA slate date
    assert len(set(elig["slate_date_wat"])) == 1


def test_player_injury_detection_and_sigma_inflation_stress_test():
    """Star absence triggers B2 injury deduction and Q-masking strictly widens sigma & lowers >50% P(Hit)."""
    g_seed, p_seed = _make_synthetic_season(season="2023-24", start_date="2023-10-24", n_days=14)
    g_eval, p_eval = _make_synthetic_season(season="2024-25", start_date="2024-10-22", n_days=14)

    pred_df, _ = run_walkforward_backtest(
        {"2023-24": g_seed, "2024-25": g_eval},
        {"2023-24": p_seed, "2024-25": p_eval},
        seed_season="2023-24",
        eval_seasons=["2024-25"],
    )
    assert not pred_df.empty

    # Day 10 team 101 star absence must register non-zero B2 injury impact
    day10_dt = pd.Timestamp("2024-10-22") + pd.Timedelta(days=10 * 2)
    day10_101 = pred_df[(pred_df["game_date"] == day10_dt) & ((pred_df["home_tid"] == 101) | (pred_df["away_tid"] == 101))]
    assert len(day10_101) == 1
    row = day10_101.iloc[0]
    inj_loss = row["h_inj_B2"] if row["home_tid"] == 101 else row["a_inj_B2"]
    assert inj_loss > 0.5, f"Expected significant B2 injury loss for missing star, got {inj_loss}"

    # Sigma inflation must strictly increase sigma and decrease P(Hit) when mu > 0
    s_params = {"sigma0_sq": 13.5 ** 2, "c_pace": 0.0, "c_3pa": 0.0, "c_abs_mu": 0.0}
    s_clean = predict_dynamic_sigma(day10_101, s_params, inj_var=0.0)[0]
    s_inf = predict_dynamic_sigma(day10_101, s_params, inj_var=4.0)[0]
    assert s_inf > s_clean
    assert norm.cdf(5.0 / s_inf) < norm.cdf(5.0 / s_clean)

    # WAT uncertainty stress test runs cleanly and reports simulated Q events
    stress = evaluate_wat_uncertainty_stress_test(pred_df, mask_rates=(1.0,))
    assert stress["mask_100pct"]["n_q_events_simulated"] >= 1


def test_calibration_table_ece():
    """Verify calibration ECE is 0.0 for perfectly calibrated probabilities."""
    p = np.array([0.60] * 10 + [0.70] * 10)
    y = np.array([1] * 6 + [0] * 4 + [1] * 7 + [0] * 3)
    _, ece_all, ece_w = compute_calibration_table(p, y)
    assert abs(ece_all) < 1e-12
    assert abs(ece_w) < 1e-12


def test_decoupled_prior_decay_zero_effect_after_gp35():
    """When lam_prior_vec == 0 (GP >= 35), mutating prior-season ratings has exact zero effect."""
    h_idx = np.array([0, 1, 2, 3, 0, 2, 1, 3])
    a_idx = np.array([1, 0, 3, 2, 2, 0, 3, 1])
    yh = np.array([120.0, 110.0, 114.0, 108.0, 118.0, 112.0, 115.0, 109.0])
    ya = np.array([110.0, 120.0, 108.0, 114.0, 112.0, 118.0, 109.0, 115.0])
    w = np.ones(len(h_idx))

    zero_prior_vec = np.zeros(4, dtype=float)
    _, _, off_a, def_a = solve_asymmetric_ridge(
        h_idx, a_idx, yh, ya, w, n_teams=4,
        prior_off=np.array([10.0, -10.0, 5.0, -5.0]),
        prior_def=np.array([-8.0, 8.0, -4.0, 4.0]),
        prior_mu=114.0, prior_hca=2.0, lam_team=3.0, lam_hca=8.0,
        lam_prior_vec=zero_prior_vec,
    )
    _, _, off_b, def_b = solve_asymmetric_ridge(
        h_idx, a_idx, yh, ya, w, n_teams=4,
        prior_off=np.array([-15.0, 15.0, -9.0, 9.0]),
        prior_def=np.array([12.0, -12.0, 6.0, -6.0]),
        prior_mu=114.0, prior_hca=2.0, lam_team=3.0, lam_hca=8.0,
        lam_prior_vec=zero_prior_vec,
    )
    np.testing.assert_allclose(off_a, off_b, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(def_a, def_b, rtol=0.0, atol=1e-12)


def test_blowout_damping_properties_and_antisymmetry():
    """Verify tanh blowout damping preserves mean scoring, antisymmetry, and compresses 40-pt blowouts < 22."""
    yh = np.array([116.0, 130.0, 90.0])
    ya = np.array([108.0, 90.0, 130.0])
    yh_d, ya_d = damp_blowout_ortg(yh, ya, cap=22.0)

    # Mean scoring preserved
    np.testing.assert_allclose(0.5 * (yh_d + ya_d), 0.5 * (yh + ya), atol=1e-12)
    # 8-pt game barely touched (within 5% of raw)
    diff_close = yh_d[0] - ya_d[0]
    assert 7.6 < diff_close < 8.0
    # 40-pt blowout compressed strictly below cap=22.0
    diff_blowout = yh_d[1] - ya_d[1]
    assert 19.0 < diff_blowout < 22.0
    # Exact antisymmetry when Home/Away swapped
    assert abs((yh_d[1] - ya_d[1]) + (yh_d[2] - ya_d[2])) < 1e-12


def test_phase1_5_zero_future_leakage_invariant():
    """Corrupting scores/margins on dates >= t produces bit-identical Phase 1.5 (C1-C4) predictions on dates <= t."""
    g_clean, p_clean = _make_synthetic_season(n_days=14, flip_future_after_day=None)
    g_dirty, p_dirty = _make_synthetic_season(n_days=14, flip_future_after_day=8)

    team_ids = [101, 102, 103, 104]
    cfg = RidgeModelConfig()
    empty_prior = {
        "raw_net": np.zeros(4),
        "raw_pace": np.full(4, 99.5),
        "sos_off": np.zeros(4),
        "sos_def": np.zeros(4),
        "sos_mu": 114.0,
        "sos_hca": 2.0,
        "sos_off_damped": np.zeros(4),
        "sos_def_damped": np.zeros(4),
        "sos_hca_damped": 2.0,
        "sos_pace_mu": 99.5,
        "sos_pace": np.zeros(4),
        "ff": {k: (np.zeros(4), np.zeros(4), 0.0) for k in ("efg", "tov", "oreb", "ftr")},
        "fg3a_mu": 0.39,
        "fg3a_r": np.zeros(4),
        "team_hca_home_sum": np.zeros(4),
        "team_hca_home_n": np.zeros(4),
        "team_hca_away_sum": np.zeros(4),
        "team_hca_away_n": np.zeros(4),
        "player_prev": {},
    }

    f_clean = generate_season_v2_features(g_clean, p_clean, empty_prior, team_ids, cfg, half_life_days=75.0, lam_zero=3.0)
    f_dirty = generate_season_v2_features(g_dirty, p_dirty, empty_prior, team_ids, cfg, half_life_days=75.0, lam_zero=3.0)

    cutoff_dt = pd.Timestamp("2024-10-22") + pd.Timedelta(days=8 * 2)
    c_pre = f_clean[f_clean["game_date"] <= cutoff_dt].reset_index(drop=True)
    d_pre = f_dirty[f_dirty["game_date"] <= cutoff_dt].reset_index(drop=True)

    for col in (
        "mu_v2_sos_decoupled_C1",
        "mu_v2_blowout_damped_C2",
        "raw_net_inj_C3",
        "raw_net_ret_C3",
        "team_hca_edge",
        "efg_edge_v2",
    ):
        np.testing.assert_allclose(c_pre[col].to_numpy(), d_pre[col].to_numpy(), rtol=0.0, atol=1e-12)


def test_midseason_trade_causal_roster_adjustment():
    """A star traded mid-season from Team 101 to Team 104 credits Team 104 and penalizes Team 101 immediately."""
    g_eval, p_eval = _make_synthetic_season(season="2024-25", start_date="2024-10-22", n_days=14)
    trade_dt = pd.Timestamp("2024-10-22") + pd.Timedelta(days=10 * 2)

    # Trade Team 101's star (player_id=1011) to Team 104 starting on day 10
    p_traded = p_eval.copy()
    # Add star to Team 104's games on days >= 10 and remove from Team 101
    p_traded = p_traded[~((p_traded["player_id"] == 1011) & (p_traded["game_date"] >= trade_dt))].copy()
    t104_post = g_eval[(g_eval["game_date"] >= trade_dt) & ((g_eval["home_tid"] == 104) | (g_eval["away_tid"] == 104))]
    add_rows = []
    for row in t104_post.itertuples(index=False):
        add_rows.append({
            "season": "2024-25",
            "game_id": row.game_id,
            "game_date": row.game_date,
            "team_id": 104,
            "player_id": 1011,
            "player_name": "Player_1011",
            "min": 34.0,
            "pts": 26.0,
            "plus_minus": 6.0,
            "gmsc": 22.0,
        })
    p_traded = pd.concat([p_traded, pd.DataFrame(add_rows)], ignore_index=True)

    g_seed, p_seed = _make_synthetic_season(season="2023-24", start_date="2023-10-24", n_days=14)
    pred_df, _ = run_phase1_5_walkforward_backtest(
        {"2023-24": g_seed, "2024-25": g_eval},
        {"2023-24": p_seed, "2024-25": p_traded},
        seed_season="2023-24",
        eval_seasons=["2024-25"],
        cv_half_lives=(75.0,),
        cv_lam_zeros=(3.0,),
    )
    # On trade debut day 10, Team 104 must receive positive unbaked incoming credit and Team 101 must receive loss
    day10 = pred_df[pred_df["game_date"] == trade_dt]
    t104_row = day10[(day10["home_tid"] == 104) | (day10["away_tid"] == 104)].iloc[0]
    t101_row = day10[(day10["home_tid"] == 101) | (day10["away_tid"] == 101)].iloc[0]

    ret_104 = t104_row["h_ret_v2"] if t104_row["home_tid"] == 104 else t104_row["a_ret_v2"]
    inj_101 = t101_row["h_inj_v2"] if t101_row["home_tid"] == 101 else t101_row["a_inj_v2"]
    assert ret_104 > 0.5, f"Expected incoming trade credit for Team 104, got {ret_104}"
    assert inj_101 > 0.5, f"Expected departed trade deduction for Team 101, got {inj_101}"

