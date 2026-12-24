"""Offline unit tests for Phase 2 Market-Anchored Symmetric NBA Match Winner & Margin Pipeline."""

from __future__ import annotations

import pandas as pd
from scipy.stats import norm

from validation.data_loader import build_canonical_games_df
from winner_pipeline import (
    WinnerModelParams,
    build_live_team_and_player_state,
    calibrate_symmetric_market_margin,
    compute_live_team_injury_shock,
    detect_game_flags,
    evaluate_symmetric_candidate,
    extract_probable_player_names,
    filter_upcoming_after_wat_cutoff,
    grade_entries_from_canonical_games,
    load_ledger,
    rank_board_and_select_top5,
    record_slate_snapshot,
    select_match_pick,
    summarize_shadow_scorecard,
    update_closing_lines_from_frames,
)


def test_symmetric_market_margin_calibration_home_and_away_fav():
    """Home -5.5 favorite and Home +5.5 underdog produce exact mirror margins and identical sigma_mkt."""
    p_fav_ml = float(norm.cdf(5.5 / 13.8))
    mu_h_fav, sig_h_fav = calibrate_symmetric_market_margin(
        p_home_ml=p_fav_ml, home_main_spread=-5.5, p_home_sp=0.50, fallback_sigma=14.11
    )
    mu_a_fav, sig_a_fav = calibrate_symmetric_market_margin(
        p_home_ml=1.0 - p_fav_ml, home_main_spread=+5.5, p_home_sp=0.50, fallback_sigma=14.11
    )
    assert abs(mu_h_fav - 5.5) < 1e-6
    assert abs(mu_a_fav - (-5.5)) < 1e-6
    assert abs(sig_h_fav - 13.8) < 1e-4
    assert abs(sig_a_fav - 13.8) < 1e-4


def test_zero_edge_and_sigma_inj_variance_invariant():
    """Zero residual + zero sigma_inj yields exact mkt_devig_p; positive sigma_inj lowers >50% model_p & EV."""
    c_zero = evaluate_symmetric_candidate(
        market_code="2way",
        side_tri="LAL",
        winner_is_home=True,
        spread_num=0.0,
        odds_num=1.55,
        mkt_devig_p=0.635,
        mu_anchored_home=4.8,
        mu_mkt_home=4.8,
        sigma_mkt=14.0,
        sigma_inj=0.0,
    )
    assert abs(c_zero["model_p"] - 0.635) < 1e-5
    assert c_zero["ev_pct"] < 0.0  # pure vig drag at zero edge

    # Positive model edge + no Q uncertainty
    c_clean = evaluate_symmetric_candidate(
        market_code="2way",
        side_tri="LAL",
        winner_is_home=True,
        spread_num=0.0,
        odds_num=1.55,
        mkt_devig_p=0.635,
        mu_anchored_home=6.8,
        mu_mkt_home=4.8,
        sigma_mkt=14.0,
        sigma_inj=0.0,
    )
    # Same edge WITH Q-star variance (sigma_inj = 3.0)
    c_q = evaluate_symmetric_candidate(
        market_code="2way",
        side_tri="LAL",
        winner_is_home=True,
        spread_num=0.0,
        odds_num=1.55,
        mkt_devig_p=0.635,
        mu_anchored_home=6.8,
        mu_mkt_home=4.8,
        sigma_mkt=14.0,
        sigma_inj=3.0,
    )
    assert c_clean["model_p"] > c_zero["model_p"]
    assert c_q["model_p"] < c_clean["model_p"]
    assert c_q["ev_pct"] < c_clean["ev_pct"]
    assert c_q["sigma_game"] > c_clean["sigma_game"]


def test_145_175_ml_or_spread_handoff_including_underdogs_and_pass():
    """Verify ML-in-window, short-ML minus spread, underdog long-ML plus spread, and all-negative-EV PASS."""
    # Case A: Winner ML = 1.60 (in [1.45, 1.75]) -> MUST pick ML directly
    fc_ml_ok = pd.DataFrame([
        {"market": "2way", "home_odds": 2.50, "away_odds": 1.60, "home_prob_devig": 0.386, "away_prob_devig": 0.614, "home_spread": 0.0, "away_spread": 0.0},
        {"market": "spread", "home_odds": 2.60, "away_odds": 1.50, "home_prob_devig": 0.360, "away_prob_devig": 0.640, "home_spread": -1.5, "away_spread": 1.5},
    ])
    p_a = select_match_pick(
        fc_ml_ok, winner_is_home=False, winner_tri="NYK",
        mu_anchored_home=-6.0, mu_mkt_home=-4.0, sigma_mkt=14.0, sigma_inj=0.0,
    )
    assert p_a["market_code"] == "2way"
    assert p_a["pick_label"] == "NYK ML"
    assert p_a["selection_rule"] == "ML_IN_WINDOW"
    assert p_a["ev_qualified"] is True

    # Case B: Short ML = 1.24 (< 1.45) -> steps into minus spread, picks HIGHEST P(Hit) clearing EV > 0%
    fc_short = pd.DataFrame([
        {"market": "2way", "home_odds": 1.24, "away_odds": 4.40, "home_prob_devig": 0.795, "away_prob_devig": 0.205, "home_spread": 0.0, "away_spread": 0.0},
        {"market": "spread", "home_odds": 1.49, "away_odds": 2.65, "home_prob_devig": 0.653, "away_prob_devig": 0.347, "home_spread": -5.5, "away_spread": 5.5},
        {"market": "spread", "home_odds": 1.57, "away_odds": 2.40, "home_prob_devig": 0.617, "away_prob_devig": 0.383, "home_spread": -6.5, "away_spread": 6.5},
        {"market": "spread", "home_odds": 1.67, "away_odds": 2.20, "home_prob_devig": 0.579, "away_prob_devig": 0.421, "home_spread": -7.5, "away_spread": 7.5},
    ])
    p_b = select_match_pick(
        fc_short, winner_is_home=True, winner_tri="SAS",
        mu_anchored_home=13.5, mu_mkt_home=11.0, sigma_mkt=14.0, sigma_inj=0.0,
    )
    assert p_b["market_code"] == "spread"
    assert p_b["pick_label"] == "SAS -5.5"  # highest P(Hit) among +EV spreads in [1.45, 1.75]
    assert p_b["selection_rule"] == "SPREAD_SHORT_ML"
    assert p_b["ev_qualified"] is True

    # Case C: Underdog flip! Away ML = 2.15 (> 1.75), model projects Away to win by +1.5 -> picks Away +spread!
    fc_dog = pd.DataFrame([
        {"market": "2way", "home_odds": 1.78, "away_odds": 2.15, "home_prob_devig": 0.549, "away_prob_devig": 0.451, "home_spread": 0.0, "away_spread": 0.0},
        {"market": "spread", "home_odds": 2.80, "away_odds": 1.45, "home_prob_devig": 0.327, "away_prob_devig": 0.673, "home_spread": -7.5, "away_spread": 7.5},
        {"market": "spread", "home_odds": 2.40, "away_odds": 1.60, "home_prob_devig": 0.394, "away_prob_devig": 0.606, "home_spread": -5.5, "away_spread": 5.5},
    ])
    p_c = select_match_pick(
        fc_dog, winner_is_home=False, winner_tri="POR",
        mu_anchored_home=-1.5, mu_mkt_home=+1.8, sigma_mkt=14.0, sigma_inj=0.0,
    )
    assert p_c["market_code"] == "spread"
    assert p_c["pick_label"] == "POR +7.5"
    assert p_c["selection_rule"] == "SPREAD_LONG_ML"
    assert p_c["ev_qualified"] is True
    assert p_c["model_p"] > 0.72

    # Case D: Zero edge -> all spreads are -EV -> marked ev_qualified=False (PASS)
    p_d = select_match_pick(
        fc_short, winner_is_home=True, winner_tri="SAS",
        mu_anchored_home=11.0, mu_mkt_home=11.0, sigma_mkt=14.0, sigma_inj=0.0,
    )
    assert p_d["has_pick"] is True
    assert p_d["ev_qualified"] is False
    assert p_d["ev_pct"] < 0.0


def test_wat_cutoff_and_already_started_filter():
    """Discard both already-started games (<= now_utc) and pre-20:30 WAT matinees; keep post-20:30 & post-midnight."""
    now_utc = pd.Timestamp("2026-11-23T19:45:00Z")  # 20:45 WAT
    ug = pd.DataFrame({
        "game_id": ["0022600001", "0022600002", "0022600003", "0022600004"],
        "timestamp_utc": pd.to_datetime([
            "2026-11-23T18:00:00Z",  # 19:00 WAT (already started AND pre-cutoff -> DISCARD)
            "2026-11-23T19:35:00Z",  # 20:35 WAT (already started at 20:45 WAT -> DISCARD)
            "2026-11-24T19:00:00Z",  # tomorrow 20:00 WAT (future, but pre-20:30 WAT matinee -> DISCARD)
            "2026-11-24T00:00:00Z",  # 01:00 WAT tonight (future & post-cutoff -> KEEP)
        ], utc=True),
    })
    elig, disc = filter_upcoming_after_wat_cutoff(ug, now_utc=now_utc, cutoff_wat_hour=20, cutoff_wat_minute=30)
    assert list(elig["game_id"]) == ["0022600004"]
    assert set(disc["game_id"]) == {"0022600001", "0022600002", "0022600003"}


def test_wat_8_5h_lookahead_boundary_and_validation():
    """Verify 8.5h inclusive upper bound at 20:30 WAT (<= 05:00 WAT) and 21:00 WAT (<= 05:30 WAT), plus <=0 guard."""
    import pytest

    now_2030_wat = pd.Timestamp("2026-11-23T19:30:00Z")  # 20:30:00 WAT
    ug = pd.DataFrame({
        "game_id": ["g_now", "g_early_night", "g_exact_5am", "g_501am", "g_530am", "g_next_day"],
        "timestamp_utc": pd.to_datetime([
            "2026-11-23T19:30:00Z",  # 20:30 WAT (exact now -> DISCARD <= now)
            "2026-11-24T00:00:00Z",  # 01:00 WAT (+4.5h -> KEEP)
            "2026-11-24T04:00:00Z",  # 05:00 WAT (exact +8.5h -> KEEP inclusive)
            "2026-11-24T04:01:00Z",  # 05:01 WAT (+8.52h -> DISCARD at 20:30 WAT)
            "2026-11-24T04:30:00Z",  # 05:30 WAT (+9.0h -> DISCARD at 20:30 WAT; KEEP at 21:00 WAT)
            "2026-11-25T00:00:00Z",  # tomorrow 01:00 WAT (+28.5h -> DISCARD)
        ], utc=True),
    })

    elig_2030, disc_2030 = filter_upcoming_after_wat_cutoff(
        ug, now_utc=now_2030_wat, cutoff_wat_hour=20, cutoff_wat_minute=30, hours_ahead=8.5
    )
    assert list(elig_2030["game_id"]) == ["g_early_night", "g_exact_5am"]
    assert set(disc_2030["game_id"]) == {"g_now", "g_501am", "g_530am", "g_next_day"}

    now_2100_wat = pd.Timestamp("2026-11-23T20:00:00Z")  # 21:00:00 WAT
    elig_2100, _ = filter_upcoming_after_wat_cutoff(
        ug, now_utc=now_2100_wat, cutoff_wat_hour=20, cutoff_wat_minute=30, hours_ahead=8.5
    )
    assert list(elig_2100["game_id"]) == ["g_early_night", "g_exact_5am", "g_501am", "g_530am"]

    with pytest.raises(ValueError, match="hours_ahead must be > 0"):
        filter_upcoming_after_wat_cutoff(ug, now_utc=now_2030_wat, hours_ahead=0.0)
    with pytest.raises(ValueError, match="hours_ahead must be > 0"):
        filter_upcoming_after_wat_cutoff(ug, now_utc=now_2030_wat, hours_ahead=-2.0)


def test_board_ranking_top5_sharp_fade_block_and_no_filler():
    """Underdog +6.5 outranks heavy fav -6.5 by Pick P(Hit); sharp fade hard-blocks BET; weak slate has no filler."""
    rows = [
        {
            "game_id": "g_dog", "matchup": "POR @ MIN", "has_pick": True, "ev_qualified": True,
            "pick_model_p": 0.74, "pick_ev_pct": 7.3, "flags": ["UNDERDOG"], "adverse_cdn_move_pts": -0.5,
        },
        {
            "game_id": "g_fav", "matchup": "DET @ SAS", "has_pick": True, "ev_qualified": True,
            "pick_model_p": 0.68, "pick_ev_pct": 1.3, "flags": [], "adverse_cdn_move_pts": 0.0,
        },
        {
            "game_id": "g_fade", "matchup": "CHA @ LAL", "has_pick": True, "ev_qualified": True,
            "pick_model_p": 0.76, "pick_ev_pct": 9.0, "flags": ["SHARP-FADE(+2.0p)"], "adverse_cdn_move_pts": 2.0,
        },
        {
            "game_id": "g_qstar", "matchup": "NYK @ TOR", "has_pick": True, "ev_qualified": True,
            "pick_model_p": 0.66, "pick_ev_pct": 1.1, "flags": ["Q-STAR"], "adverse_cdn_move_pts": 0.0,
        },
        {
            "game_id": "g_negev", "matchup": "UTA @ DEN", "has_pick": True, "ev_qualified": False,
            "pick_model_p": 0.70, "pick_ev_pct": -1.8, "flags": [], "adverse_cdn_move_pts": 0.0,
        },
    ]

    board, bets = rank_board_and_select_top5(rows, top_n=5, min_ev_pct=0.0, block_q_star=False, block_adverse_move=True)
    # Full board sorted strictly by Pick P(Hit): g_fade (0.76) -> g_dog (0.74) -> g_negev (0.70) -> g_fav (0.68) -> g_qstar (0.66)
    assert [r["game_id"] for r in board] == ["g_fade", "g_dog", "g_negev", "g_fav", "g_qstar"]
    # Bets: g_fade blocked by SHARP-FADE, g_negev blocked by -EV -> only 3 BETs (no filler!), underdog is BET #1!
    assert [b["game_id"] for b in bets] == ["g_dog", "g_fav", "g_qstar"]
    assert bets[0]["tier"] == "BET #1"
    # Verify detect_game_flags detects SHARP-FADE symmetrically for Home and Away winners
    fl_h, adv_h = detect_game_flags(True, 0.0, 0.0, False, False, -6.0, -4.0, False)
    fl_a, adv_a = detect_game_flags(False, 2.5, 0.0, False, False, +4.0, +2.0, True)
    assert adv_h == 2.0 and any("SHARP-FADE" in f for f in fl_h)
    assert adv_a == 2.0 and any("SHARP-FADE" in f for f in fl_a) and "Q-STAR" in fl_a and "UNDERDOG" in fl_a


def test_live_injury_matching_q_sigma_and_return_guardrail():
    """Verify ESPN OUT/Q matching via normalize_player_name and confirm unlisted inactive players get NO false credit."""
    # Build small synthetic 2-team history
    g_rows = []
    p_rows = []
    base = pd.Timestamp("2026-10-22")
    for day in range(12):
        dt = base + pd.Timedelta(days=day * 2)
        gid = f"0022600{day+1:03d}"
        h_tid, a_tid = (101, 102) if day % 2 == 0 else (102, 101)
        h_tri, a_tri = ("AAA", "BBB") if h_tid == 101 else ("BBB", "AAA")
        for is_h, tid, tri, opp, pts in [(True, h_tid, h_tri, a_tri, 114), (False, a_tid, a_tri, h_tri, 110)]:
            g_rows.append({
                "GAME_ID": gid, "GAME_DATE": dt.strftime("%Y-%m-%d"), "TEAM_ID": tid, "TEAM_ABBREVIATION": tri,
                "MATCHUP": f"{tri} vs. {opp}" if is_h else f"{tri} @ {opp}",
                "PTS": pts, "FGM": 42, "FGA": 88, "FG3M": 13, "FG3A": 35,
                "FTM": pts - 97, "FTA": pts - 92, "OREB": 10, "DREB": 33, "TOV": 13, "MIN": 240,
            })
        # Star 1 (played every game for 101), Ghost Star 2 (played only day 0 for 101 -> 22 days inactive, unlisted!),
        # Probable Returner 3 (played days 0-1 for 101 -> 20 days inactive, explicitly Probable!)
        p_rows.append({"GAME_ID": gid, "GAME_DATE": dt.strftime("%Y-%m-%d"), "TEAM_ID": 101, "PLAYER_ID": 1001, "PLAYER_NAME": "Nikola Jokic", "MIN": 35, "PTS": 28, "FGM": 11, "FGA": 19, "FTM": 5, "FTA": 6, "OREB": 3, "DREB": 9, "STL": 1, "AST": 9, "BLK": 1, "PF": 2, "TOV": 3, "PLUS_MINUS": 6})
        if day == 0:
            p_rows.append({"GAME_ID": gid, "GAME_DATE": dt.strftime("%Y-%m-%d"), "TEAM_ID": 101, "PLAYER_ID": 1002, "PLAYER_NAME": "Ghost Waived", "MIN": 34, "PTS": 24, "FGM": 9, "FGA": 17, "FTM": 5, "FTA": 6, "OREB": 2, "DREB": 6, "STL": 1, "AST": 5, "BLK": 1, "PF": 2, "TOV": 2, "PLUS_MINUS": 5})
        if day in (0, 1):
            p_rows.append({"GAME_ID": gid, "GAME_DATE": dt.strftime("%Y-%m-%d"), "TEAM_ID": 101, "PLAYER_ID": 1003, "PLAYER_NAME": "Probable Returner", "MIN": 34, "PTS": 25, "FGM": 10, "FGA": 18, "FTM": 4, "FTA": 5, "OREB": 2, "DREB": 7, "STL": 1, "AST": 6, "BLK": 1, "PF": 2, "TOV": 2, "PLUS_MINUS": 6})

    g_curr = build_canonical_games_df(pd.DataFrame(g_rows), "2026-27")
    as_of = base + pd.Timedelta(days=25)
    state = build_live_team_and_player_state(
        g_curr, pd.DataFrame(), pd.DataFrame(p_rows), pd.DataFrame(),
        "2026-27", "2025-26", as_of_date=as_of, params=WinnerModelParams(),
    )

    # Test Q status with diacritic-stripped name ("Nikola Jokić") + Probable Returner + unlisted Ghost Waived
    t_inj = pd.DataFrame([
        {"player": "Probable Returner", "status": "Day-To-Day", "comment": "Listed as probable for tonight."},
    ])
    prob_names = extract_probable_player_names(t_inj)
    assert "probable returner" in prob_names

    shock = compute_live_team_injury_shock(
        team_id=101,
        out_players=[],
        q_players=[{"name": "Nikola Jokić"}],
        probable_norm_names=prob_names,
        state=state,
    )
    # Jokic Q triggers both expected loss and positive q_var
    assert shock["mu_q_loss"] > 0.5
    assert shock["q_var"] > 0.5
    # Probable Returner gets credit; unlisted Ghost Waived is strictly excluded!
    ret_names = {d["name"] for d in shock["ret_details"]}
    assert "Probable Returner" in ret_names
    assert "Ghost Waived" not in ret_names


def test_shadow_ledger_roundtrip_clv_and_autograding(tmp_path):
    """Verify JSONL snapshot -> idempotent upsert -> CLV capture -> WIN/LOSS/PUSH grading -> Scorecard."""
    ledger_file = tmp_path / "winner_shadow_ledger.jsonl"
    tip_future = "2026-11-24T01:00:00+00:00"
    board = [
        {
            "game_id": "0022600501", "season": "2026-27", "slate_date_wat": "2026-11-23",
            "tip_utc": tip_future, "tip_wat": "Tue 02:00 AM", "matchup": "NYK @ TOR",
            "home_tid": 1610612761, "away_tid": 1610612752, "home_tri": "TOR", "away_tri": "NYK",
            "mu_mkt_home": -3.5, "mu_raw_standalone_home": -7.5, "mu_anchored_home": -4.5, "anchor_alpha": 0.25,
            "sigma_mkt": 14.0, "sigma_inj": 0.0, "sigma_game": 14.0,
            "proj_winner": "NYK", "winner_is_home": False, "proj_winner_margin": 4.5, "proj_winner_p_win": 0.626,
            "is_underdog_pick": False, "has_pick": True, "pick_market": "2way", "pick_label": "NYK ML",
            "pick_spread": 0.0, "pick_odds": 1.60, "pick_model_p": 0.655, "pick_mkt_devig_p": 0.614,
            "pick_ev_pct": 4.8, "selection_rule": "ML_IN_WINDOW", "board_rank": 1, "tier": "BET #1",
            "is_bet": True, "bet_rank": 1, "flags": [], "block_reasons": [],
            "fc_main_home_spread": 3.5, "cdn_curr_home_spread": 3.5, "adverse_cdn_move_pts": 0.0,
            "out_summary": "None", "q_summary": "None",
        },
        {
            "game_id": "0022600502", "season": "2026-27", "slate_date_wat": "2026-11-23",
            "tip_utc": tip_future, "tip_wat": "Tue 02:00 AM", "matchup": "CHA @ LAL",
            "home_tid": 1610612747, "away_tid": 1610612766, "home_tri": "LAL", "away_tri": "CHA",
            "mu_mkt_home": 8.0, "mu_raw_standalone_home": 10.0, "mu_anchored_home": 8.5, "anchor_alpha": 0.25,
            "sigma_mkt": 14.0, "sigma_inj": 0.0, "sigma_game": 14.0,
            "proj_winner": "LAL", "winner_is_home": True, "proj_winner_margin": 8.5, "proj_winner_p_win": 0.728,
            "is_underdog_pick": False, "has_pick": True, "pick_market": "spread", "pick_label": "LAL -4.5",
            "pick_spread": -4.5, "pick_odds": 1.55, "pick_model_p": 0.660, "pick_mkt_devig_p": 0.630,
            "pick_ev_pct": 2.3, "selection_rule": "SPREAD_SHORT_ML", "board_rank": 2, "tier": "BET #2",
            "is_bet": True, "bet_rank": 2, "flags": ["Q-STAR"], "block_reasons": [],
            "fc_main_home_spread": -8.0, "cdn_curr_home_spread": -8.0, "adverse_cdn_move_pts": 0.0,
            "out_summary": "None", "q_summary": "None",
        },
    ]

    st1 = record_slate_snapshot(board, ledger_path=ledger_file, run_utc=pd.Timestamp("2026-11-23T19:40:00Z"))
    assert st1["inserted"] == 2 and st1["total"] == 2

    # Pre-tip CLV capture: NYK steamed from +3.5 (TOR) to +5.0 (TOR), NYK ML shortened 1.60 -> 1.50 (p 0.614 -> 0.650)
    fc_close = pd.DataFrame([
        {"away_tri": "NYK", "home_tri": "TOR", "start_time_utc": pd.Timestamp(tip_future), "market": "spread", "is_main_line": True, "home_spread": 5.0, "away_spread": -5.0, "home_odds": 1.90, "away_odds": 1.90, "home_prob_devig": 0.50, "away_prob_devig": 0.50},
        {"away_tri": "NYK", "home_tri": "TOR", "start_time_utc": pd.Timestamp(tip_future), "market": "2way", "is_main_line": True, "home_spread": 0.0, "away_spread": 0.0, "home_odds": 2.75, "away_odds": 1.50, "home_prob_devig": 0.350, "away_prob_devig": 0.650},
    ])
    entries = load_ledger(ledger_file)
    entries_clv, n_clv = update_closing_lines_from_frames(
        entries, fc_close, pd.DataFrame(), now_utc=pd.Timestamp("2026-11-24T00:30:00Z")
    )
    assert n_clv == 1
    nyk_e = next(e for e in entries_clv if e["game_id"] == "0022600501")
    assert nyk_e["clv_spread_pts"] == 1.5  # TOR +3.5 -> +5.0 = +1.5p CLV for NYK!
    assert abs(nyk_e["clv_prob_pct"] - 3.6) < 1e-4

    # Post-game auto-grading: NYK wins by 8 (TOR margin = -8 -> WIN +0.60u); LAL wins by 2 (fails -4.5 -> LOSS -1.0u)
    canon_res = pd.DataFrame([
        {"game_id": "0022600501", "home_pts": 104.0, "away_pts": 112.0, "home_margin": -8.0},
        {"game_id": "0022600502", "home_pts": 110.0, "away_pts": 108.0, "home_margin": +2.0},
    ])
    graded, n_new = grade_entries_from_canonical_games(entries_clv, canon_res)
    assert n_new == 2
    sc = summarize_shadow_scorecard(graded)
    assert sc["n_graded"] == 2
    assert sc["top5_bets"]["record"] == "1-1-0"
    assert abs(sc["top5_bets"]["profit_units"] - (-0.40)) < 1e-3
    assert sc["top5_bets"]["avg_clv_spread_pts"] == 1.5
    assert sc["margin_accuracy"]["market_anchored"]["rmse"] < sc["margin_accuracy"]["market_only"]["rmse"]
