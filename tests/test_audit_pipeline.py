from datetime import date
import json
from scipy.stats import norm
import numpy as np
import pandas as pd
import pytest

from nba_toolkit.client import NBAClient
import run_audit_pipeline as stage1
import stage2_deepdive as stage2


# ── 1. Schedule Rest Calculation (Production Stage 1 Helper) ─────────────────

def test_schedule_rest_calculation():
    dates_det = [
        date(2026, 3, 18),
        date(2026, 3, 20),
        date(2026, 3, 21),  # Target game (B2B + 3-in-4)
    ]
    dates_was = [
        date(2026, 3, 19),
        date(2026, 3, 21),
    ]
    dates_bkn = [
        date(2026, 3, 17),
        date(2026, 3, 21),
    ]
    dates_bos = [
        date(2026, 3, 18),
        date(2026, 3, 19),
        date(2026, 3, 21),  # Mar 18, Mar 19, Mar 21 -> 3rd game in 4 nights, rest=1
    ]
    schedule_dates = {
        "DET": dates_det,
        "WAS": dates_was,
        "BKN": dates_bkn,
        "BOS": dates_bos,
    }

    det_rest, det_b2b, det_3in4 = stage1.compute_rest_from_dates(schedule_dates, "DET", date(2026, 3, 21))
    assert det_rest == 0
    assert det_b2b is True
    assert det_3in4 is True

    was_rest, was_b2b, was_3in4 = stage1.compute_rest_from_dates(schedule_dates, "WAS", date(2026, 3, 21))
    assert was_rest == 1
    assert was_b2b is False
    assert was_3in4 is False

    bkn_rest, bkn_b2b, bkn_3in4 = stage1.compute_rest_from_dates(schedule_dates, "BKN", date(2026, 3, 21))
    assert bkn_rest == 3
    assert bkn_b2b is False
    assert bkn_3in4 is False

    bos_rest, bos_b2b, bos_3in4 = stage1.compute_rest_from_dates(schedule_dates, "BOS", date(2026, 3, 21))
    assert bos_rest == 1
    assert bos_b2b is False
    assert bos_3in4 is True

    # Team with no prior schedule dates -> fallback default (rest=3, False, False)
    unk_rest, unk_b2b, unk_3in4 = stage1.compute_rest_from_dates(schedule_dates, "NYK", date(2026, 3, 21))
    assert unk_rest == 3
    assert unk_b2b is False
    assert unk_3in4 is False


# ── 2. Universal Stage 1 Sides Safety Gates (Production Function) ────────────

def test_universal_b2b_and_3in4_disqualification():
    # Road favorite on B2B -> universally disqualified
    reasons_road = stage1.evaluate_sides_safety_gates(
        fav_is_road=True, fav_b2b=True, fav_3in4=False, dog_rest=1, dog_tri="WAS"
    )
    assert any("Road B2B" in r for r in reasons_road)

    # Even when underdog is also B2B (rest=0), universal B2B gate still triggers
    reasons_both_b2b = stage1.evaluate_sides_safety_gates(
        fav_is_road=True, fav_b2b=True, fav_3in4=False, dog_rest=0, dog_tri="WAS"
    )
    assert any("Road B2B" in r for r in reasons_both_b2b)

    # Home favorite on B2B -> NOT hard-disqualified (Home B2B prices continuously via compute_sides_rest_adj)
    assert stage1.evaluate_sides_safety_gates(
        fav_is_road=False, fav_b2b=True, fav_3in4=False, dog_rest=1, dog_tri="BOS"
    ) == []

    # Rested favorite (not B2B, not 3-in-4, no adverse movement/injuries) -> clean
    assert stage1.evaluate_sides_safety_gates(
        fav_is_road=False, fav_b2b=False, fav_3in4=False, dog_rest=1, dog_tri="BOS"
    ) == []

    # Favorite in 3-in-4 against fresh opponent (rest >= 2) -> disqualified
    reasons_3in4 = stage1.evaluate_sides_safety_gates(
        fav_is_road=False, fav_b2b=False, fav_3in4=True, dog_rest=2, dog_tri="NYK"
    )
    assert any("3-in-4" in r for r in reasons_3in4)

    # Questionable top scorer or adverse line movement -> disqualified
    reasons_q = stage1.evaluate_sides_safety_gates(
        fav_is_road=False,
        fav_b2b=False,
        fav_3in4=False,
        dog_rest=1,
        fav_top_q=["Star Player"],
        fav_trend="up",
        fav_open=1.45,
        fav_cdn_curr=1.55,
    )
    assert len(reasons_q) == 2


# ── 3. Graduated Stage 2 Sides Rest Adjustment (Production Function) ─────────

def test_stage2_graduated_rest_adjustment():
    # Continuous scaling: clip((fav_rest - dog_rest) * 0.4, -1.6, 1.6), minus 0.8 if (fav_3in4 and dog_rest >= 2)
    assert stage2.compute_sides_rest_adj(0, 1, True) == pytest.approx(-0.4)
    assert stage2.compute_sides_rest_adj(0, 1, False) == pytest.approx(-0.4)
    assert stage2.compute_sides_rest_adj(0, 0, False) == pytest.approx(0.0)
    assert stage2.compute_sides_rest_adj(0, 2, False) == pytest.approx(-0.8)
    assert stage2.compute_sides_rest_adj(0, 2, True) == pytest.approx(-1.6)
    assert stage2.compute_sides_rest_adj(0, 5, True) == pytest.approx(-2.4)
    assert stage2.compute_sides_rest_adj(2, 0, False) == pytest.approx(0.8)
    assert stage2.compute_sides_rest_adj(1, 0, False) == pytest.approx(0.4)
    assert stage2.compute_sides_rest_adj(5, 0, False) == pytest.approx(1.6)
    assert stage2.compute_sides_rest_adj(1, 1, False) == pytest.approx(0.0)


# ── 4. Power Devigging vs Naive Multiplicative Normalization ─────────────────

def test_power_devig_vs_multiplicative():
    # Equal two-way odds -> exact 50/50 regardless of vig level
    p_a_eq, p_b_eq = NBAClient._power_devig(1.90, 1.90)
    assert p_a_eq == pytest.approx(0.5, abs=1e-6)
    assert p_b_eq == pytest.approx(0.5, abs=1e-6)

    # Skewed alternate line (e.g. 1.48 vs 2.65)
    odds_fav, odds_dog = 1.48, 2.65
    p_fav, p_dog = NBAClient._power_devig(odds_fav, odds_dog)
    assert p_fav + p_dog == pytest.approx(1.0, abs=1e-6)

    # Naive multiplicative normalization suffers favorite-longshot bias (underprices heavy favorite)
    r_fav = 1.0 / odds_fav
    r_dog = 1.0 / odds_dog
    mult_fav = r_fav / (r_fav + r_dog)
    assert p_fav > mult_fav
    assert p_fav == pytest.approx(0.6524, abs=1e-3)
    assert mult_fav == pytest.approx(0.6419, abs=1e-3)


def test_football_com_main_total_selection(tmp_path):
    """Ensure lowest-vig total line (not min-specifier) is selected as main total and power-devigged."""
    client = NBAClient(cache_dir=tmp_path)
    payload = {
        "bizCode": 10000,
        "data": {
            "tournaments": [
                {
                    "id": "sr:tournament:132",
                    "name": "NBA",
                    "events": [
                        {
                            "eventId": "sr:match:12345",
                            "homeTeamName": "Pistons",
                            "awayTeamName": "Wizards",
                            "estimateStartTime": 1774050000000,
                            "markets": [
                                {
                                    "id": "225",
                                    "specifier": "total=215.5",
                                    "status": 0,
                                    "outcomes": [
                                        {"id": "12", "desc": "Over 215.5", "odds": "1.28", "isActive": 1},
                                        {"id": "13", "desc": "Under 215.5", "odds": "3.40", "isActive": 1},
                                    ],
                                },
                                {
                                    "id": "225",
                                    "specifier": "total=228.5",
                                    "status": 0,
                                    "outcomes": [
                                        {"id": "12", "desc": "Over 228.5", "odds": "1.90", "isActive": 1},
                                        {"id": "13", "desc": "Under 228.5", "odds": "1.90", "isActive": 1},
                                    ],
                                },
                                {
                                    "id": "225",
                                    "specifier": "total=227.5",
                                    "status": 0,
                                    "outcomes": [
                                        {"id": "12", "desc": "Over 227.5", "odds": "1.82", "isActive": 1},
                                        {"id": "13", "desc": "Under 227.5", "odds": "1.98", "isActive": 1},
                                    ],
                                },
                            ],
                        }
                    ],
                }
            ]
        },
    }
    parsed = client._parse_football_com_payload(payload)
    assert len(parsed) == 3
    main_rows = parsed[parsed["is_main_line"]]
    assert len(main_rows) == 1
    main = main_rows.iloc[0]
    assert main["total_line"] == pytest.approx(228.5)
    assert main["over_odds"] == pytest.approx(1.90)
    assert main["under_odds"] == pytest.approx(1.90)
    assert main["over_prob_devig"] == pytest.approx(0.50, abs=1e-6)
    assert main["under_prob_devig"] == pytest.approx(0.50, abs=1e-6)


# ── 5. Bilateral Stage 1 Totals Safety Gates (Production Function) ───────────

def test_stage1_totals_bilateral_safety_gates():
    # Case A: Clean balanced game -> no gate triggers
    assert stage1.evaluate_totals_safety_gates(
        home_tri="DET",
        away_tri="WAS",
        h_top_out=[],
        h_top_q=[],
        a_top_out=[],
        a_top_q=[],
        h_b2b=False,
        a_b2b=False,
        h_3in4=False,
        a_3in4=False,
        main_h_spread=-6.5,
        total_trend="flat",
        has_over_in_window=True,
    ) == []

    # Case B: Top-2 Q / Top-2 OUT -> NOT hard-blocked in Totals (priced via compute_bilateral_injury_total_deduction)
    assert stage1.evaluate_totals_safety_gates(
        home_tri="DET",
        away_tri="WAS",
        h_top_out=["Star Out"],
        a_top_q=["Alex Sarr"],
        main_h_spread=-6.5,
    ) == []

    # Case C: Double B2B fatigue -> NOT hard-blocked in Totals (priced via compute_rest_total_adj)
    assert stage1.evaluate_totals_safety_gates(
        home_tri="DET",
        away_tri="WAS",
        h_b2b=True,
        a_b2b=True,
        main_h_spread=-6.5,
    ) == []

    # Case D: Blowout risk threshold aligned with Sides (|main_h_spread| > 11.5)
    assert stage1.evaluate_totals_safety_gates(
        home_tri="OKC",
        away_tri="WAS",
        main_h_spread=-11.5,
    ) == []
    assert stage1.evaluate_totals_safety_gates(
        home_tri="WAS",
        away_tri="DEN",
        main_h_spread=11.5,
    ) == []
    reasons_blowout_12 = stage1.evaluate_totals_safety_gates(
        home_tri="OKC",
        away_tri="WAS",
        main_h_spread=-12.0,
    )
    assert any("Blowout" in r for r in reasons_blowout_12)
    reasons_blowout = stage1.evaluate_totals_safety_gates(
        home_tri="OKC",
        away_tri="WAS",
        main_h_spread=-16.0,
    )
    assert any("Blowout" in r for r in reasons_blowout)

    # Case E: 3-in-4 vs rested opponent (>= 2d) -> blocked
    reasons_asym = stage1.evaluate_totals_safety_gates(
        home_tri="DET",
        away_tri="WAS",
        h_3in4=True,
        h_rest=1,
        a_rest=2,
        main_h_spread=-6.5,
    )
    assert any("3-in-4" in r for r in reasons_asym)

    # Case F: Downward market total movement -> blocked for Overs
    reasons_steam = stage1.evaluate_totals_safety_gates(
        home_tri="DET",
        away_tri="WAS",
        total_trend="down",
        open_total=225.5,
        open_over_odds=1.90,
        main_total=225.0,
        main_over_odds=1.95,
    )
    assert any("Adverse total movement" in r for r in reasons_steam)


# ── 6. One-Ticket-Per-Game Selection Constraint ──────────────────────────────

def test_stage2_totals_one_ticket_per_game_constraint():
    fake_tickets = [
        {"game_id": "g1", "matchup": "WAS @ DET", "label": "Alt Over (218.5)", "ticket_score": 8.5, "over_equity_pct": 4.2, "buffer_pts": 8.5, "ev_pct": 5.1, "model_p": 0.71},
        {"game_id": "g1", "matchup": "WAS @ DET", "label": "Alt Over (220.5)", "ticket_score": 7.9, "over_equity_pct": 3.5, "buffer_pts": 6.5, "ev_pct": 4.2, "model_p": 0.68},
        {"game_id": "g1", "matchup": "WAS @ DET", "label": "Main Over (225.5)", "ticket_score": 6.4, "over_equity_pct": 2.1, "buffer_pts": 1.5, "ev_pct": 2.3, "model_p": 0.56},
        {"game_id": "g2", "matchup": "ORL @ MIA", "label": "Alt Over (215.5)", "ticket_score": 7.2, "over_equity_pct": 3.0, "buffer_pts": 7.0, "ev_pct": 3.8, "model_p": 0.69},
        {"game_id": "g3", "matchup": "BOS @ NYK", "label": "Main Over (222.5)", "ticket_score": 6.0, "over_equity_pct": 2.0, "buffer_pts": 2.0, "ev_pct": 2.1, "model_p": 0.54},
    ]

    picked, runners_up = stage2.select_top_total_tickets_per_game(fake_tickets, max_games=2)
    assert len(picked) == 2
    assert len(runners_up) == 1
    assert picked[0]["game_id"] == "g1"
    assert picked[0]["label"] == "Alt Over (218.5)"
    assert picked[1]["game_id"] == "g2"
    assert runners_up[0]["game_id"] == "g3"
    assert len({p["game_id"] for p in picked}) == 2


# ── 7. Continuous Prior Weight & Smooth L10 Ramp ─────────────────────────────

def test_prior_weight_and_smooth_l10_ramp():
    assert stage2.PRIOR_DECAY_GAMES == 20.0
    assert stage2.compute_prior_weight(0) == pytest.approx(1.0)
    assert stage2.compute_prior_weight(10) == pytest.approx(0.5)
    assert stage2.compute_prior_weight(20) == pytest.approx(0.0)
    assert stage2.compute_prior_weight(82) == pytest.approx(0.0)

    # Recent L10 weight smoothly ramps from 0.0 (GP <= 10) to 0.25 (GP >= 30)
    assert stage2.compute_recent_weight(0) == pytest.approx(0.0)
    assert stage2.compute_recent_weight(10) == pytest.approx(0.0)
    assert stage2.compute_recent_weight(14) == pytest.approx(0.05)
    assert stage2.compute_recent_weight(15) == pytest.approx(0.0625)
    assert stage2.compute_recent_weight(20) == pytest.approx(0.125)
    assert stage2.compute_recent_weight(30) == pytest.approx(0.25)
    assert stage2.compute_recent_weight(50) == pytest.approx(0.25)

    # Total current-season weight (1 - w_prior) and L10 weight advance smoothly without cliffs across GP=0..40
    total_curr = [1.0 - stage2.compute_prior_weight(gp) for gp in range(0, 41)]
    recent_w = [stage2.compute_recent_weight(gp) for gp in range(0, 41)]
    for gp in range(1, 41):
        assert total_curr[gp] >= total_curr[gp - 1]
        assert recent_w[gp] >= recent_w[gp - 1]
        assert (total_curr[gp] - total_curr[gp - 1]) <= 0.05 + 1e-9
        assert (recent_w[gp] - recent_w[gp - 1]) <= 0.0125 + 1e-9


# ── 8. Total Trend Classification (Dead-Zone Removal) ────────────────────────

def test_classify_total_trend():
    # Half-point drop with flat or worsening Over juice -> "down" (no longer "flat")
    assert stage2.classify_total_trend(225.0, 225.5, 1.90, 1.90) == "down"
    assert stage2.classify_total_trend(225.0, 225.5, 1.95, 1.88) == "down"

    # Half-point drop offset by strong shortening of Over juice (>= 0.08 drop) -> "flat"
    assert stage2.classify_total_trend(225.0, 225.5, 1.80, 1.92) == "flat"

    # Same line but sharp Over odds lengthening (+0.07) -> "down"
    assert stage2.classify_total_trend(225.5, 225.5, 1.97, 1.90) == "down"

    # Half-point or larger rise -> "up"
    assert stage2.classify_total_trend(226.0, 225.5, 1.90, 1.90) == "up"
    assert stage2.classify_total_trend(227.0, 225.5, 1.90, 1.90) == "up"

    # Identical line and same juice -> "flat"
    assert stage2.classify_total_trend(225.5, 225.5, 1.90, 1.90) == "flat"

    # IEEE-754 float subtraction exact boundary tolerance (±0.02 and ±0.04)
    assert stage2.classify_total_trend(220.0, 220.5, 1.90, 1.92) == "down"
    assert stage2.classify_total_trend(220.5, 220.0, 1.92, 1.90) == "up"
    assert stage2.classify_total_trend(225.5, 225.5, 1.94, 1.90) == "flat"
    assert stage2.classify_total_trend(225.5, 225.5, 1.90, 1.94) == "flat"

    # NaN opening line -> "flat"
    assert stage2.classify_total_trend(225.5, np.nan, 1.90, np.nan) == "flat"


# ── 9. Unicode / Suffix / Alias Normalization & Trade-Safe Lookup ────────────

def test_player_name_normalization_and_lookup():
    assert stage1.normalize_player_name("Luka Dončić") == "luka doncic"
    assert stage1.normalize_player_name("Dennis Schröder") == "dennis schroder"
    assert stage1.normalize_player_name("Vít Krejčí") == "vit krejci"
    assert stage1.normalize_player_name("Gary Trent Jr.") == "gary trent"
    assert stage1.normalize_player_name("Jimmy Butler III") == "jimmy butler"
    assert stage1.normalize_player_name("Herbert Jones") == stage1.normalize_player_name("Herb Jones") == "herb jones"
    assert stage1.normalize_player_name("Cameron Thomas") == stage1.normalize_player_name("Cam Thomas") == "cam thomas"
    assert stage1.normalize_player_name("Moritz Wagner") == stage1.normalize_player_name("Moe Wagner") == "moe wagner"
    assert stage1.normalize_player_name("G. G. Jackson II") == stage1.normalize_player_name("GG Jackson") == "gg jackson"
    assert stage1.normalize_player_name("Jalen Williams") != stage1.normalize_player_name("Jaylin Williams")

    curr_df = pd.DataFrame([
        {"PLAYER_NAME": "Luka Dončić", "TEAM_ABBREVIATION": "LAL", "MIN": 36.0, "PTS": 31.0, "FGA": 21.0},
        {"PLAYER_NAME": "Luka Dončić", "TEAM_ABBREVIATION": "LAL", "MIN": 38.0, "PTS": 35.0, "FGA": 23.0},
        {"PLAYER_NAME": "Jalen Williams", "TEAM_ABBREVIATION": "OKC", "MIN": 33.0, "PTS": 22.0, "FGA": 16.0},
        {"PLAYER_NAME": "Jaylin Williams", "TEAM_ABBREVIATION": "OKC", "MIN": 16.0, "PTS": 5.0, "FGA": 4.0},
    ])
    prev_df = pd.DataFrame([
        {"PLAYER_NAME": "Jimmy Butler III", "TEAM_ABBREVIATION": "GSW", "MIN": 34.0, "PTS": 21.0, "FGA": 14.0},
        {"PLAYER_NAME": "Brandon Ingram", "TEAM_ABBREVIATION": "TOR", "MIN": 33.0, "PTS": 22.0, "FGA": 17.0},
    ])

    stats_curr = stage1.build_player_stats_lookup(curr_df)
    stats_prev = stage1.build_player_stats_lookup(prev_df)

    # ESPN unaccented lookup matches NBA stats Unicode name
    luka = stage1.lookup_player_stats("Luka Doncic", "LAL", stats_curr, stats_prev)
    assert luka["curr_gp"] == 2
    assert luka["ppg"] == pytest.approx(33.0)

    # Collision safety between Jalen Williams and Jaylin Williams
    jalen = stage1.lookup_player_stats("Jalen Williams", "OKC", stats_curr, stats_prev)
    jaylin = stage1.lookup_player_stats("Jaylin Williams", "OKC", stats_curr, stats_prev)
    assert jalen["ppg"] == pytest.approx(22.0)
    assert jaylin["ppg"] == pytest.approx(5.0)

    # Returning star on same team (curr_gp=0, prev_gp=1 on GSW -> same_prev_team=True)
    jimmy = stage1.lookup_player_stats("Jimmy Butler", "GSW", stats_curr, stats_prev)
    assert jimmy["curr_gp"] == 0
    assert jimmy["prev_gp"] == 1
    assert jimmy["same_prev_team"] is True
    assert jimmy["ppg"] == pytest.approx(21.0)
    assert jimmy["sample"] == "blended(0+1)"

    # Offseason traded star (curr_gp=0, prev team TOR != curr team LAC -> same_prev_team=False)
    ingram = stage1.lookup_player_stats("Brandon Ingram", "LAC", stats_curr, stats_prev)
    assert ingram["curr_gp"] == 0
    assert ingram["prev_gp"] == 1
    assert ingram["same_prev_team"] is False


# ── 10. Prior-Aware Injury Active-Share & Bilateral Totals Deduction ─────────

def test_prior_aware_injury_share():
    # Returning star on same team with curr_gp=0, prev_gp=70 at team GP=10:
    # w_prior = 1 - 10/20 = 0.5 -> active_share = 0.5 * 0.0 + 0.5 * min(1, 70/65) = 0.5
    # Sides PSV = (21 - 8) * 0.14 = 1.82 -> * 0.5 = 0.91
    # Totals ded = (21 - 11) * 0.10 = 1.00 -> * 0.5 = 0.50
    returning_star = [{
        "name": "Jimmy Butler",
        "gp": 70,
        "curr_gp": 0,
        "prev_gp": 70,
        "same_prev_team": True,
        "mpg": 34.0,
        "ppg": 21.0,
        "fga": 14.0,
    }]
    delta_ret = stage2.compute_active_share_injury_delta(returning_star, team_gp=10)
    tot_ded_ret = stage2.compute_bilateral_injury_total_deduction(returning_star, team_gp=10)
    assert delta_ret == pytest.approx(0.91)
    assert tot_ded_ret == pytest.approx(0.50)

    # Traded offseason star with curr_gp=0, prev_gp=70 on DIFFERENT team (same_prev_team=False):
    # Neither current nor prior team rating included this player -> active_share = 0.0 (no double subtraction)
    traded_star = [{
        "name": "Brandon Ingram",
        "gp": 70,
        "curr_gp": 0,
        "prev_gp": 70,
        "same_prev_team": False,
        "mpg": 33.0,
        "ppg": 22.0,
        "fga": 17.0,
    }]
    delta_traded = stage2.compute_active_share_injury_delta(traded_star, team_gp=10)
    tot_ded_traded = stage2.compute_bilateral_injury_total_deduction(traded_star, team_gp=10)
    assert delta_traded == pytest.approx(0.0)
    assert tot_ded_traded == pytest.approx(0.0)

    # Blended early-season absence at team_gp=15 (w_prior=0.25), curr_gp=5, prev_gp=65 on same team:
    # active_share = 0.75 * (5/15) + 0.25 * 1.0 = 0.25 + 0.25 = 0.50
    # Sides PSV = (26 - 8) * 0.14 = 2.52 -> * 0.50 = 1.26
    early_star = [{
        "name": "Star Guard",
        "gp": 5,
        "curr_gp": 5,
        "prev_gp": 65,
        "same_prev_team": True,
        "mpg": 35.0,
        "ppg": 26.0,
        "fga": 19.0,
    }]
    assert stage2.compute_active_share_injury_delta(early_star, team_gp=15) == pytest.approx(1.26)


# ── 11. Zero-Edge Equity Invariant via Residual-z Anchoring ──────────────────

def test_zero_edge_equity_invariant():
    # Sides 2-way and spread tickets:
    devig_2way_p = 0.65
    odds_2way = 1.48
    mu_mkt_margin = stage2.SIGMA_MARGIN * float(norm.ppf(devig_2way_p))

    res_2way = stage2.evaluate_ticket(
        ticket={
            "label": "2way",
            "market_code": "2way",
            "spread_num": 0.0,
            "mkt_devig_p": devig_2way_p,
            "odds_num": odds_2way,
            "sigma_mkt": stage2.SIGMA_MARGIN,
        },
        anchored_fair_margin=mu_mkt_margin,
        market_implied_margin=mu_mkt_margin,
        devig_2way_p=devig_2way_p,
    )
    assert res_2way["cover_equity_pct"] == pytest.approx(0.0, abs=1e-9)

    # Alternate spread (-9.5) whose own market prob reflects tail/skew relative to mu_mkt_margin:
    alt_mkt_p = 0.36
    res_alt_spread = stage2.evaluate_ticket(
        ticket={
            "label": "Alt (-9.5)",
            "market_code": "spread",
            "spread_num": -9.5,
            "mkt_devig_p": alt_mkt_p,
            "odds_num": 2.65,
            "sigma_mkt": stage2.SIGMA_MARGIN,
        },
        anchored_fair_margin=mu_mkt_margin,
        market_implied_margin=mu_mkt_margin,
        devig_2way_p=devig_2way_p,
    )
    assert res_alt_spread["cover_equity_pct"] == pytest.approx(0.0, abs=1e-9)

    # Positive model edge (+1.5 pts) produces positive equity above market
    res_edge = stage2.evaluate_ticket(
        ticket={
            "label": "Main (-5.5)",
            "market_code": "spread",
            "spread_num": -5.5,
            "mkt_devig_p": 0.50,
            "odds_num": 1.90,
            "sigma_mkt": stage2.SIGMA_MARGIN,
        },
        anchored_fair_margin=mu_mkt_margin + 1.5,
        market_implied_margin=mu_mkt_margin,
        devig_2way_p=devig_2way_p,
    )
    assert res_edge["cover_equity_pct"] > 0.0

    # Totals tickets: anchored_fair_total == mu_mkt_total -> exact 0.0% equity on Main AND Alt Overs
    mu_mkt_total = 226.4
    res_tot_main = stage2.evaluate_total_ticket(
        ticket={
            "label": "Main Over (225.5)",
            "total_line": 225.5,
            "mkt_devig_p": 0.52,
            "odds_num": 1.85,
            "mu_mkt_total": mu_mkt_total,
            "sigma_mkt": stage2.SIGMA_TOTAL,
        },
        anchored_fair_total=mu_mkt_total,
        market_implied_total=mu_mkt_total,
    )
    assert res_tot_main["over_equity_pct"] == pytest.approx(0.0, abs=1e-9)

    res_tot_alt = stage2.evaluate_total_ticket(
        ticket={
            "label": "Alt Over (218.5)",
            "total_line": 218.5,
            "mkt_devig_p": 0.67,
            "odds_num": 1.44,
            "mu_mkt_total": mu_mkt_total,
            "sigma_mkt": stage2.SIGMA_TOTAL,
        },
        anchored_fair_total=mu_mkt_total,
        market_implied_total=mu_mkt_total,
    )
    assert res_tot_alt["over_equity_pct"] == pytest.approx(0.0, abs=1e-9)


# ── 12. Missing Spread Ordering in load_candidate_games_totals ───────────────

def test_load_candidate_games_totals_missing_spread_sort(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    matchups = [
        {
            "game_id": "g_missing",
            "matchup": "AAA @ BBB",
            "avg_h_spread": None,
            "totals_stage1_buffer": 4.0,
            "totals_stage1_edge": 1.0,
            "is_disqualified_totals": False,
        },
        {
            "game_id": "g_tight",
            "matchup": "CCC @ DDD",
            "avg_h_spread": -2.5,
            "totals_stage1_buffer": 4.0,
            "totals_stage1_edge": 1.0,
            "is_disqualified_totals": False,
        },
    ]
    (tmp_path / "audit_intermediate.json").write_text(json.dumps(matchups), encoding="utf-8")

    gids, meta = stage2.load_candidate_games_totals(None)
    # Tightly contested game (-2.5 -> -2.5) must outrank missing spread (None -> -99.0)
    assert gids == ["g_tight", "g_missing"]
    assert set(meta.keys()) == {"g_missing", "g_tight"}


# ── 13. Reverse-Chronological Mid-Season Trade Team Resolution ───────────────

def test_reverse_chronological_trade_team_resolution():
    # nba.all_player_game_logs() is newest-first (iloc[0] == newest team).
    # Verify both reverse-chronological logs AND GAME_DATE-based ordering resolve end-of-season team (ATL).
    prev_logs_desc = pd.DataFrame([
        {"PLAYER_NAME": "Buddy Hield", "TEAM_ABBREVIATION": "ATL", "GAME_DATE": "2026-04-12T00:00:00", "MIN": 28.0, "PTS": 18.0, "FGA": 13.0},
        {"PLAYER_NAME": "Buddy Hield", "TEAM_ABBREVIATION": "GSW", "GAME_DATE": "2025-10-21T00:00:00", "MIN": 22.0, "PTS": 9.0, "FGA": 7.0},
    ])
    prev_logs_asc = prev_logs_desc.iloc[::-1].reset_index(drop=True)

    for df in (prev_logs_desc, prev_logs_asc):
        stats_prev = stage1.build_player_stats_lookup(df)
        atl_lookup = stage1.lookup_player_stats("Buddy Hield", "ATL", {}, stats_prev)
        gsw_lookup = stage1.lookup_player_stats("Buddy Hield", "GSW", {}, stats_prev)
        assert atl_lookup["same_prev_team"] is True
        assert gsw_lookup["same_prev_team"] is False
        assert stage2._compute_unbaked_active_share(atl_lookup, team_gp=10) > 0.0
        assert stage2._compute_unbaked_active_share(gsw_lookup, team_gp=10) == pytest.approx(0.0)

        top_map = stage1.build_team_top_players(pd.DataFrame(), p_logs_prev=df, team_gp_by_tri={"ATL": 5, "GSW": 5})
        assert "Buddy Hield" in top_map.get("ATL", [])
        assert "Buddy Hield" not in top_map.get("GSW", [])


# ── 14. Null Spread & Honest Synthetic Fallback Labeling in Stage 2 ──────────

def test_stage2_null_spread_and_synthetic_label():
    # Meta entry with explicit None values (from serialized null JSON fields) must not crash float(None)
    fc_only_2way = pd.DataFrame([
        {
            "market": "2way",
            "home_tri": "DET",
            "away_tri": "WAS",
            "home_tid": 1610612765,
            "away_tid": 1610612764,
            "home_odds": 1.50,
            "away_odds": 2.60,
            "home_prob_devig": 0.646,
            "away_prob_devig": 0.354,
            "is_main_line": True,
        }
    ])
    res_sp_fallback = stage2.audit_matchup_odds(
        fc_only_2way,
        pd.DataFrame(),
        "0022600999",
        meta_entry={"home_tri": "DET", "away_tri": "WAS", "avg_h_spread": None, "p_home_devig": None},
    )
    assert res_sp_fallback is not None
    assert res_sp_fallback["has_synthetic_fallback"] is True
    assert res_sp_fallback["sp_source"] == "Synthetic Fallback"
    assert "SYNTHETIC FALLBACK" in res_sp_fallback["sp_trend"]
    assert "FC Main:" not in res_sp_fallback["sp_trend"]

    # Partial CDN odds (when Football.com absent) resolves CDN odds honestly instead of synthetic 1.55 / FC label
    cdn_only = pd.DataFrame([
        {
            "gameId": "0022600998",
            "homeTeamId": 1610612765,
            "awayTeamId": 1610612764,
            "market": "2way",
            "book": "BookA",
            "type": "home",
            "odds": 1.48,
            "opening_odds": 1.50,
            "spread": np.nan,
            "opening_spread": np.nan,
        },
        {
            "gameId": "0022600998",
            "homeTeamId": 1610612765,
            "awayTeamId": 1610612764,
            "market": "2way",
            "book": "BookA",
            "type": "away",
            "odds": 2.65,
            "opening_odds": 2.60,
            "spread": np.nan,
            "opening_spread": np.nan,
        },
    ])
    res_cdn = stage2.audit_matchup_odds(
        pd.DataFrame(),
        cdn_only,
        "0022600998",
        meta_entry={"home_tri": "DET", "away_tri": "WAS", "avg_h_spread": None},
    )
    assert res_cdn is not None
    assert res_cdn["ml_source"] == "NBA CDN"
    assert res_cdn["avg_ml_odds"] == pytest.approx(1.48)
    assert res_cdn["sp_source"] == "Synthetic Fallback"
    assert "SYNTHETIC FALLBACK" in res_cdn["sp_trend"]


# ── 15. Full-Season Top-2 Identification & Stage 1/2 Consistency Fixes ────────

def _make_logs(player: str, tri: str, n: int, pts: float, fga: float, mins: float, start_date: str = "2026-10-20", step_days: int = 2) -> list[dict]:
    base = pd.Timestamp(start_date)
    return [
        {
            "PLAYER_NAME": player,
            "TEAM_ABBREVIATION": tri,
            "GAME_ID": f"{tri}_{i:03d}",
            "GAME_DATE": (base + pd.Timedelta(days=i * step_days)).strftime("%Y-%m-%dT00:00:00"),
            "MIN": mins,
            "PTS": pts,
            "FGA": fga,
        }
        for i in range(n)
    ]


def test_top_players_rookies_and_minutes_tiebreak():
    prev_df = pd.DataFrame(
        _make_logs("Vet Starter", "CHI", 60, pts=14.0, fga=11.0, mins=30.0)
        + _make_logs("Vet Role", "CHI", 60, pts=11.0, fga=8.0, mins=26.0)
    )
    curr_df = pd.DataFrame(
        _make_logs("Rookie Star", "CHI", 10, pts=19.5, fga=16.0, mins=31.0)
        + _make_logs("OneGame Fluke", "CHI", 1, pts=28.0, fga=19.0, mins=32.0)
        + _make_logs("Vet Starter", "CHI", 10, pts=14.0, fga=11.0, mins=34.0)
        + _make_logs("Vet Role", "CHI", 10, pts=14.0, fga=11.0, mins=18.0)
    )
    top_map = stage1.build_team_top_players(curr_df, prev_df, team_gp_by_tri={"CHI": 10}, top_n=3)
    assert top_map["CHI"][:2] == ["Rookie Star", "Vet Starter"]
    assert "OneGame Fluke" not in top_map["CHI"]


def test_top_players_offseason_switcher_and_ghost_removal():
    prev_df = pd.DataFrame(
        _make_logs("Giannis Antetokounmpo", "MIL", 60, pts=29.0, fga=18.0, mins=34.0)
        + _make_logs("MIL Starter", "MIL", 60, pts=18.0, fga=14.0, mins=32.0)
        + _make_logs("MIL Second", "MIL", 60, pts=16.0, fga=12.0, mins=30.0)
        + _make_logs("MIA Role", "MIA", 60, pts=14.0, fga=11.0, mins=29.0)
        + _make_logs("MIA Star", "MIA", 60, pts=22.0, fga=16.0, mins=34.0)
    )
    curr_df = pd.DataFrame(
        _make_logs("Giannis Antetokounmpo", "MIA", 2, pts=24.0, fga=16.0, mins=32.0)
        + _make_logs("MIA Star", "MIA", 3, pts=22.0, fga=16.0, mins=34.0)
        + _make_logs("MIA Role", "MIA", 3, pts=15.0, fga=11.0, mins=29.0)
        + _make_logs("MIL Starter", "MIL", 3, pts=18.0, fga=14.0, mins=32.0)
        + _make_logs("MIL Second", "MIL", 3, pts=16.0, fga=12.0, mins=30.0)
    )
    top_map = stage1.build_team_top_players(curr_df, prev_df, team_gp_by_tri={"MIL": 3, "MIA": 3}, top_n=2)
    assert "Giannis Antetokounmpo" not in top_map["MIL"]
    assert top_map["MIL"] == ["MIL Starter", "MIL Second"]
    assert top_map["MIA"][0] == "Giannis Antetokounmpo"

    # Keep lookup_player_stats same_prev_team == False intact for injury point deductions
    stats_curr = stage1.build_player_stats_lookup(curr_df)
    stats_prev = stage1.build_player_stats_lookup(prev_df)
    g_stat = stage1.lookup_player_stats("Giannis Antetokounmpo", "MIA", stats_curr, stats_prev)
    assert g_stat["same_prev_team"] is False
    assert g_stat["team_curr_gp"] == 2
    assert g_stat["curr_gp"] == 2


def test_top_players_mid_season_trade_at_60_gp_and_active_share():
    prev_df = pd.DataFrame(
        _make_logs("Traded Star", "SAC", 65, pts=25.0, fga=18.0, mins=35.0)
        + _make_logs("SAC Alpha", "SAC", 65, pts=22.0, fga=16.0, mins=34.0)
        + _make_logs("SAC Beta", "SAC", 65, pts=18.0, fga=14.0, mins=32.0)
        + _make_logs("OKC Alpha", "OKC", 65, pts=28.0, fga=19.0, mins=35.0)
        + _make_logs("OKC Beta", "OKC", 65, pts=17.0, fga=13.0, mins=31.0)
    )
    curr_df = pd.DataFrame(
        _make_logs("Traded Star", "SAC", 55, pts=25.0, fga=18.0, mins=35.0, start_date="2025-10-22", step_days=2)
        + _make_logs("Traded Star", "OKC", 5, pts=24.0, fga=17.0, mins=34.0, start_date="2026-02-15", step_days=2)
        + _make_logs("SAC Alpha", "SAC", 60, pts=23.0, fga=16.0, mins=34.0, start_date="2025-10-22", step_days=2)
        + _make_logs("SAC Beta", "SAC", 60, pts=19.0, fga=14.0, mins=32.0, start_date="2025-10-22", step_days=2)
        + _make_logs("OKC Alpha", "OKC", 60, pts=29.0, fga=19.0, mins=35.0, start_date="2025-10-22", step_days=2)
        + _make_logs("OKC Beta", "OKC", 60, pts=17.0, fga=13.0, mins=31.0, start_date="2025-10-22", step_days=2)
    )
    top_map = stage1.build_team_top_players(curr_df, prev_df, team_gp_by_tri={"SAC": 60, "OKC": 60}, top_n=2)
    assert "Traded Star" not in top_map["SAC"]
    assert set(top_map["OKC"]) == {"OKC Alpha", "Traded Star"}

    # Injury deduction must use team_curr_gp (5/60) instead of total curr_gp (60/60), while keeping 60-game ppg
    stats_curr = stage1.build_player_stats_lookup(curr_df)
    stats_prev = stage1.build_player_stats_lookup(prev_df)
    t_stat = stage1.lookup_player_stats("Traded Star", "OKC", stats_curr, stats_prev)
    assert t_stat["curr_gp"] == 60
    assert t_stat["team_curr_gp"] == 5
    assert t_stat["ppg"] == pytest.approx((55 * 25.0 + 5 * 24.0) / 60.0)
    assert stage2._compute_unbaked_active_share(t_stat, team_gp=60) == pytest.approx(5.0 / 60.0)


def test_top_players_zero_gp_and_long_absence_guards():
    prev_df = pd.DataFrame(
        _make_logs("ZeroGP Star", "ORL", 70, pts=28.0, fga=20.0, mins=35.0)
        + _make_logs("Hurt Star", "ORL", 70, pts=26.0, fga=19.0, mins=35.0)
        + _make_logs("Healthy One", "ORL", 70, pts=18.0, fga=14.0, mins=33.0)
        + _make_logs("Healthy Two", "ORL", 70, pts=15.0, fga=12.0, mins=31.0)
    )
    # ZeroGP Star has 0 current games; Hurt Star played Oct 20-26 then missed > 35 days by Dec 10;
    # Healthy Two had a brief 20-day gap (Nov 20 -> Dec 10 <= 35 days)
    curr_df = pd.DataFrame(
        _make_logs("Hurt Star", "ORL", 4, pts=27.0, fga=19.0, mins=35.0, start_date="2026-10-20", step_days=2)
        + _make_logs("Healthy One", "ORL", 25, pts=20.0, fga=15.0, mins=34.0, start_date="2026-10-20", step_days=2)
        + _make_logs("Healthy Two", "ORL", 15, pts=17.0, fga=13.0, mins=32.0, start_date="2026-10-20", step_days=2)
    )
    # Extend Healthy One to Dec 10 (51 days after Oct 20; Hurt Star last played Oct 26 -> 45 days inactive)
    curr_df = pd.concat([
        curr_df,
        pd.DataFrame(_make_logs("Healthy One", "ORL", 1, pts=20.0, fga=15.0, mins=34.0, start_date="2026-12-10", step_days=1)),
    ], ignore_index=True)

    # 1) 0-curr-GP prior star allowed at team_gp = 5 (< 15), excluded at team_gp = 15
    zero_gp_curr_5 = pd.DataFrame(
        _make_logs("Hurt Star", "ORL", 4, pts=26.0, fga=19.0, mins=35.0)
        + _make_logs("Healthy One", "ORL", 5, pts=18.0, fga=14.0, mins=33.0)
        + _make_logs("Healthy Two", "ORL", 5, pts=15.0, fga=12.0, mins=31.0)
    )
    top_gp5 = stage1.build_team_top_players(zero_gp_curr_5, prev_df, team_gp_by_tri={"ORL": 5}, top_n=2)
    assert "ZeroGP Star" in top_gp5["ORL"]

    zero_gp_curr_15 = pd.DataFrame(
        _make_logs("Hurt Star", "ORL", 4, pts=26.0, fga=19.0, mins=35.0)
        + _make_logs("Healthy One", "ORL", 15, pts=18.0, fga=14.0, mins=33.0)
        + _make_logs("Healthy Two", "ORL", 15, pts=15.0, fga=12.0, mins=31.0)
    )
    top_gp15 = stage1.build_team_top_players(zero_gp_curr_15, prev_df, team_gp_by_tri={"ORL": 15}, top_n=2)
    assert "ZeroGP Star" not in top_gp15["ORL"]

    # 2) At team_gp = 25, Hurt Star (45d inactive > 35d) is excluded; Healthy Two (23d inactive <= 35d) stays in Top-2
    top_gp25 = stage1.build_team_top_players(curr_df, prev_df, team_gp_by_tri={"ORL": 25}, top_n=2)
    assert top_gp25["ORL"] == ["Healthy One", "Healthy Two"]

    # 3) On comeback game (days_inactive = 0), Hurt Star immediately reclaims Top-2
    comeback_df = pd.concat([
        curr_df,
        pd.DataFrame(_make_logs("Hurt Star", "ORL", 1, pts=24.0, fga=17.0, mins=32.0, start_date="2026-12-10", step_days=1)),
    ], ignore_index=True)
    top_comeback = stage1.build_team_top_players(comeback_df, prev_df, team_gp_by_tri={"ORL": 26}, top_n=2)
    assert "Hurt Star" in top_comeback["ORL"]

    # 4) L10 double-counting guard in _compute_unbaked_active_share when days_inactive > 35
    share_long = stage2._compute_unbaked_active_share(
        {"curr_gp": 15, "team_curr_gp": 15, "prev_gp": 70, "same_prev_team": True, "days_inactive": 45},
        team_gp=35,
    )
    share_recent = stage2._compute_unbaked_active_share(
        {"curr_gp": 15, "team_curr_gp": 15, "prev_gp": 70, "same_prev_team": True, "days_inactive": 10},
        team_gp=35,
    )
    # At team_gp=35: w_prior=0.0, w_recent=0.25 -> long absence weights curr_share by 0.75 instead of 1.0
    assert share_long == pytest.approx(0.75 * (15.0 / 35.0))
    assert share_recent == pytest.approx(1.0 * (15.0 / 35.0))


def test_stage2_league_centered_unit_ortg_total_sd_and_lac_injuries():
    # 1) League-centered Starters/Bench OFF_RATING eliminates prior-vs-current league mean drift
    df_c = pd.DataFrame([{"TEAM_ID": 1, "GP": 5, "OFF_RATING": 58.0}]).set_index("TEAM_ID")
    df_p = pd.DataFrame([{"TEAM_ID": 1, "GP": 82, "OFF_RATING": 52.0}]).set_index("TEAM_ID")
    blended = stage2.blend_league_centered_unit_stat(df_c, df_p, 1, lg_c=58.0, lg_p=52.0, col="OFF_RATING")
    assert blended == pytest.approx(58.0)

    # 2) Early-season Game Total SD shrinkage toward SIGMA_TOTAL (18.20) via gp / (gp + 10)
    games_df = pd.DataFrame([
        {"TEAM_ID": 10, "PTS": 100, "PLUS_MINUS": 0},   # total = 200
        {"TEAM_ID": 10, "PTS": 130, "PLUS_MINUS": 0},   # total = 260
        {"TEAM_ID": 10, "PTS": 100, "PLUS_MINUS": 0},   # total = 200
        {"TEAM_ID": 10, "PTS": 130, "PLUS_MINUS": 0},   # total = 260
    ])
    raw_sd = float(pd.Series([200.0, 260.0, 200.0, 260.0]).std(ddof=1))
    sd, mean_tot, p20 = stage2.compute_game_total_stats(games_df, 10)
    expected_sd = (4.0 / 14.0) * raw_sd + (10.0 / 14.0) * stage2.SIGMA_TOTAL
    assert sd == pytest.approx(expected_sd)
    assert mean_tot == pytest.approx(230.0)
    assert p20 == pytest.approx(200.0)

    # 3) LAC injury filtering matches ESPN "LA Clippers" via team_abbreviation == "LAC"
    inj_df = pd.DataFrame([
        {"team": "LA Clippers", "team_abbreviation": "LAC", "player": "Kawhi Leonard", "status": "Out"},
        {"team": "Los Angeles Lakers", "team_abbreviation": "LAL", "player": "Austin Reaves", "status": "Out"},
    ])
    lac_rows = stage2._filter_team_injuries(inj_df, "LAC", "Los Angeles Clippers")
    assert list(lac_rows["player"]) == ["Kawhi Leonard"]


# ── 16. Stage 1/2 Alignment, Q-as-OUT Buffer & Sides Safety Gates ───────────

def test_parse_injuries_hardening_and_probable_exclusion():
    curr_df = pd.DataFrame(
        _make_logs("Susp Star", "BOS", 10, pts=22.0, fga=16.0, mins=33.0)
        + _make_logs("Doubt Guard", "BOS", 10, pts=18.0, fga=13.0, mins=30.0)
        + _make_logs("Out Comment Wing", "BOS", 10, pts=15.0, fga=11.0, mins=27.0)
        + _make_logs("Prob Forward", "BOS", 10, pts=24.0, fga=17.0, mins=35.0)
        + _make_logs("True Q Center", "BOS", 10, pts=19.0, fga=14.0, mins=31.0)
        + _make_logs("True GTD Guard", "BOS", 10, pts=14.0, fga=10.0, mins=25.0)
    )
    stats_curr = stage1.build_player_stats_lookup(curr_df)
    inj_df = pd.DataFrame([
        {"player": "Susp Star", "status": "Suspension", "comment": "League suspension", "detail": "", "injury_type": "Suspension"},
        {"player": "Doubt Guard", "status": "Doubtful", "comment": "Doubtful for Friday", "detail": "", "injury_type": "Ankle"},
        {"player": "Out Comment Wing", "status": "Day-To-Day", "comment": "Team announced he is out Friday", "detail": "", "injury_type": "Knee"},
        {"player": "Prob Forward", "status": "Day-To-Day", "comment": "Probable to play with soreness", "detail": "", "injury_type": "Back"},
        {"player": "Prob Status", "status": "Probable", "comment": "", "detail": "", "injury_type": "Hip"},
        {"player": "True Q Center", "status": "Questionable", "comment": "Right ankle sprain", "detail": "", "injury_type": "Ankle"},
        {"player": "True GTD Guard", "status": "GTD", "comment": "Warmup check", "detail": "", "injury_type": "Calf"},
    ])
    out_players, q_players = stage1.parse_injuries_for_team(inj_df, "BOS", stats_curr, {})
    out_names = {p["name"] for p in out_players}
    q_names = {p["name"] for p in q_players}
    assert out_names == {"Susp Star", "Doubt Guard", "Out Comment Wing"}
    assert q_names == {"True Q Center", "True GTD Guard"}
    assert "Prob Forward" not in out_names and "Prob Forward" not in q_names
    assert "Prob Status" not in out_names and "Prob Status" not in q_names


def test_q_as_out_injury_deductions_sides_and_totals():
    star_out = [{"name": "Fav Out", "curr_gp": 10, "team_curr_gp": 10, "prev_gp": 60, "same_prev_team": True, "mpg": 34.0, "ppg": 24.0, "fga": 17.0}]
    star_q = [{"name": "Fav Q", "curr_gp": 10, "team_curr_gp": 10, "prev_gp": 60, "same_prev_team": True, "mpg": 32.0, "ppg": 20.0, "fga": 15.0}]
    dog_q = [{"name": "Dog Q", "curr_gp": 10, "team_curr_gp": 10, "prev_gp": 60, "same_prev_team": True, "mpg": 33.0, "ppg": 22.0, "fga": 16.0}]

    # Sides: Favorite applies fav_out + fav_q, while Underdog applies confirmed dog_out only
    fav_out_only = stage2.compute_active_share_injury_delta(star_out, team_gp=10)
    fav_with_q = stage2.compute_active_share_injury_delta(star_out + star_q, team_gp=10)
    dog_confirmed_only = stage2.compute_active_share_injury_delta([], team_gp=10)
    assert fav_with_q > fav_out_only
    assert dog_confirmed_only == pytest.approx(0.0)
    assert (dog_confirmed_only - fav_with_q) < (dog_confirmed_only - fav_out_only)
    assert stage2.compute_active_share_injury_delta(dog_q, team_gp=10) > 0.0  # Helper itself prices Q when passed for fav

    # Totals: Both teams apply out + q bilaterally
    h_ded_out_only = stage2.compute_bilateral_injury_total_deduction(star_out, team_gp=10)
    h_ded_with_q = stage2.compute_bilateral_injury_total_deduction(star_out + star_q, team_gp=10)
    a_ded_with_q = stage2.compute_bilateral_injury_total_deduction(dog_q, team_gp=10)
    assert h_ded_with_q > h_ded_out_only
    assert a_ded_with_q > 0.0


def test_sides_safety_gates_spread_cap_window_and_spread_fade():
    # Clean favorite inside -11.5 spread cap, within [1.45, 1.61], and no spread fade
    assert stage1.evaluate_sides_safety_gates(
        fav_is_road=False,
        fav_b2b=False,
        fav_3in4=False,
        dog_rest=1,
        fav_spread=-11.5,
        fav_open_spread=-11.5,
        has_side_in_window=True,
    ) == []

    # Steeper than -11.5 spread -> disqualified
    r_blowout = stage1.evaluate_sides_safety_gates(
        fav_is_road=False,
        fav_b2b=False,
        fav_3in4=False,
        dog_rest=1,
        fav_spread=-12.0,
        fav_open_spread=-12.0,
        has_side_in_window=True,
    )
    assert any("-11.5" in r for r in r_blowout)

    # No Football.com line inside [1.45, 1.61] -> disqualified
    r_no_win = stage1.evaluate_sides_safety_gates(
        fav_is_road=False,
        fav_b2b=False,
        fav_3in4=False,
        dog_rest=1,
        fav_spread=-6.5,
        fav_open_spread=-6.5,
        has_side_in_window=False,
    )
    assert any("1.45" in r and "1.61" in r for r in r_no_win)

    # Same-book CDN spread fade >= +1.0 pt (CDN -7.5 -> -6.5) -> disqualified;
    # Different Football.com spread (-6.5) when CDN spread stayed -7.5 -> allowed (no cross-book false positive)
    r_fade = stage1.evaluate_sides_safety_gates(
        fav_is_road=True,
        fav_b2b=False,
        fav_3in4=False,
        dog_rest=1,
        fav_spread=-7.5,
        fav_open_spread=-7.5,
        has_side_in_window=True,
        fav_cdn_spread_curr=-6.5,
    )
    assert any("Adverse spread movement" in r and "CDN Open -7.5 -> -6.5" in r for r in r_fade)

    assert stage1.evaluate_sides_safety_gates(
        fav_is_road=True,
        fav_b2b=False,
        fav_3in4=False,
        dog_rest=1,
        fav_spread=-6.5,
        fav_open_spread=-7.5,
        has_side_in_window=True,
        fav_cdn_spread_curr=-7.5,
    ) == []

    assert stage1.evaluate_sides_safety_gates(
        fav_is_road=True,
        fav_b2b=False,
        fav_3in4=False,
        dog_rest=1,
        fav_spread=-7.0,
        fav_open_spread=-7.5,
        has_side_in_window=True,
        fav_cdn_spread_curr=-7.0,
    ) == []


def test_load_all_qualified_and_zero_qualified_no_fallthrough(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class _NoFallbackNBA:
        def live_odds(self):
            raise AssertionError("live_odds fallback must NOT be called when audit_intermediate.json has matchups")

    # 1) All 3 qualified sides and all 5 qualified totals returned without [:2] / [:4] truncation
    matchups = [
        {
            "game_id": "g1",
            "p_home_devig": 0.72,
            "p_away_devig": 0.28,
            "avg_h_spread": -6.5,
            "sides_stage1_buffer": 2.1,
            "sides_stage1_edge": 0.8,
            "is_disqualified": False,
            "totals_stage1_buffer": 3.0,
            "totals_stage1_edge": 0.5,
            "is_disqualified_totals": False,
        },
        {
            "game_id": "g2",
            "p_home_devig": 0.68,
            "p_away_devig": 0.32,
            "avg_h_spread": -5.5,
            "sides_stage1_buffer": 4.2,
            "sides_stage1_edge": 1.1,
            "is_disqualified": False,
            "totals_stage1_buffer": 5.0,
            "totals_stage1_edge": 1.0,
            "is_disqualified_totals": False,
        },
        {
            "game_id": "g3",
            "p_home_devig": 0.65,
            "p_away_devig": 0.35,
            "avg_h_spread": -4.5,
            "sides_stage1_buffer": 3.0,
            "sides_stage1_edge": 0.9,
            "is_disqualified": False,
            "totals_stage1_buffer": 4.0,
            "totals_stage1_edge": 0.7,
            "is_disqualified_totals": False,
        },
        {
            "game_id": "g4",
            "p_home_devig": 0.60,
            "p_away_devig": 0.40,
            "avg_h_spread": -3.5,
            "is_disqualified": True,
            "totals_stage1_buffer": 2.0,
            "totals_stage1_edge": 0.4,
            "is_disqualified_totals": False,
        },
        {
            "game_id": "g5",
            "p_home_devig": 0.60,
            "p_away_devig": 0.40,
            "avg_h_spread": -2.5,
            "is_disqualified": True,
            "totals_stage1_buffer": 1.0,
            "totals_stage1_edge": 0.2,
            "is_disqualified_totals": False,
        },
    ]
    (tmp_path / "audit_intermediate.json").write_text(json.dumps(matchups), encoding="utf-8")

    sides_gids, _ = stage2.load_candidate_games(_NoFallbackNBA())
    totals_gids, _ = stage2.load_candidate_games_totals(_NoFallbackNBA())
    assert sides_gids == ["g2", "g3", "g1"]
    assert totals_gids == ["g2", "g3", "g1", "g4", "g5"]

    # CLI args also must not be truncated
    assert stage2.load_candidate_games(_NoFallbackNBA(), ["a", "b", "c", "d"])[0] == ["a", "b", "c", "d"]
    assert stage2.load_candidate_games_totals(_NoFallbackNBA(), ["a", "b", "c", "d", "e"])[0] == ["a", "b", "c", "d", "e"]

    # 2) Zero qualified -> must return [] immediately without calling live_odds()
    all_dq = [
        {"game_id": "dq1", "is_disqualified": True, "is_disqualified_totals": True},
        {"game_id": "dq2", "is_disqualified": True, "is_disqualified_totals": True},
    ]
    (tmp_path / "audit_intermediate.json").write_text(json.dumps(all_dq), encoding="utf-8")
    assert stage2.load_candidate_games(_NoFallbackNBA())[0] == []
    assert stage2.load_candidate_games_totals(_NoFallbackNBA())[0] == []


def test_compute_game_margin_stats_shrinkage_and_opening_fallback(tmp_path, monkeypatch):
    # 1) Empirical-Bayes shrinkage of early-season margin SD toward SIGMA_MARGIN (14.11)
    games_df = pd.DataFrame([
        {"TEAM_ID": 7, "PLUS_MINUS": 20.0},
        {"TEAM_ID": 7, "PLUS_MINUS": -10.0},
        {"TEAM_ID": 7, "PLUS_MINUS": 20.0},
        {"TEAM_ID": 7, "PLUS_MINUS": -10.0},
    ])
    raw_sd = float(pd.Series([20.0, -10.0, 20.0, -10.0]).std(ddof=1))
    sd, med = stage2.compute_game_margin_stats(games_df, 7)
    expected_sd = (4.0 / 14.0) * raw_sd + (10.0 / 14.0) * stage2.SIGMA_MARGIN
    assert sd == pytest.approx(expected_sd)
    assert med == pytest.approx(5.0)
    assert stage2.compute_game_margin_stats(games_df.head(2), 7)[0] == pytest.approx(stage2.SIGMA_MARGIN)

    # 2) End-to-end Stage 1 cross-book opening-odds fallback + team_gp_by_tri + Q-as-OUT parity
    monkeypatch.chdir(tmp_path)
    ts_utc = pd.Timestamp("2026-11-16T00:00:00Z")

    class _FakeClient:
        def _power_devig(self, a, b):
            return NBAClient._power_devig(a, b)

        def upcoming_games(self, days=2, tz="WAT"):
            return pd.DataFrame([{
                "game_id": "0022600900",
                "matchup": "DAL @ BOS",
                "date_wat": "Mon, Nov 16, 2026",
                "time_wat": "01:00 AM WAT",
                "timestamp_utc": ts_utc,
            }])

        def football_com_odds(self):
            return pd.DataFrame([
                {
                    "market": "2way", "market_desc": "Winner", "is_main_line": True,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0,
                    "home_odds": 1.38, "away_odds": 3.10, "home_prob_devig": 0.692, "away_prob_devig": 0.308,
                },
                {
                    "market": "spread", "market_desc": "Handicap -4.5", "is_main_line": False,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": -4.5, "away_spread": 4.5,
                    "home_odds": 1.54, "away_odds": 2.48, "home_prob_devig": 0.617, "away_prob_devig": 0.383,
                },
                {
                    "market": "spread", "market_desc": "Handicap -7.5", "is_main_line": True,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": -7.5, "away_spread": 7.5,
                    "home_odds": 1.90, "away_odds": 1.90, "home_prob_devig": 0.50, "away_prob_devig": 0.50,
                },
                {
                    "market": "total", "market_desc": "O/U 225.5", "is_main_line": True,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0, "home_odds": 1.90, "away_odds": 1.90,
                    "home_prob_devig": 0.50, "away_prob_devig": 0.50,
                    "total_line": 225.5, "over_odds": 1.90, "under_odds": 1.90,
                    "over_prob_devig": 0.50, "under_prob_devig": 0.50,
                    "open_total_line": 225.5, "open_over_odds": 1.90, "open_under_odds": 1.90,
                },
                {
                    "market": "total", "market_desc": "O/U 218.5", "is_main_line": False,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0, "home_odds": 1.48, "away_odds": 2.65,
                    "home_prob_devig": 0.65, "away_prob_devig": 0.35,
                    "total_line": 218.5, "over_odds": 1.48, "under_odds": 2.65,
                    "over_prob_devig": 0.65, "under_prob_devig": 0.35,
                    "open_total_line": 225.5, "open_over_odds": 1.90, "open_under_odds": 1.90,
                },
            ])

        def live_odds(self):
            # CDN has current ML odds (1.44) above FC (1.38) with NaN opening_odds: must stay "flat", not "up"
            return pd.DataFrame([
                {"gameId": "0022600900", "homeTeamId": 1610612738, "awayTeamId": 1610612742, "market": "2way", "book": "BookA", "type": "home", "odds": 1.44, "opening_odds": np.nan, "spread": np.nan, "opening_spread": np.nan},
                {"gameId": "0022600900", "homeTeamId": 1610612738, "awayTeamId": 1610612742, "market": "2way", "book": "BookA", "type": "away", "odds": 2.80, "opening_odds": np.nan, "spread": np.nan, "opening_spread": np.nan},
            ])

        def league_team_stats(self, season, measure_type="Advanced", last_n_games=0):
            return pd.DataFrame([
                {"TEAM_ID": 1610612738, "TEAM_NAME": "Boston Celtics", "GP": 10, "NET_RATING": 8.0, "OFF_RATING": 118.0, "DEF_RATING": 110.0, "PACE": 100.0},
                {"TEAM_ID": 1610612742, "TEAM_NAME": "Dallas Mavericks", "GP": 10, "NET_RATING": 1.0, "OFF_RATING": 114.0, "DEF_RATING": 113.0, "PACE": 100.0},
            ])

        def schedule(self, raw=True):
            return pd.DataFrame([
                {"gameDateEst": "2026-11-12T00:00:00Z", "homeTeam_teamTricode": "BOS", "awayTeam_teamTricode": "DAL"}
            ])

        def injuries(self):
            return pd.DataFrame([
                {"team": "Boston Celtics", "team_abbreviation": "BOS", "player": "Bench Q", "status": "Questionable", "comment": "Ankle", "detail": "", "injury_type": "Ankle"}
            ])

        def lineups(self):
            return pd.DataFrame()

        def all_player_game_logs(self, season):
            return pd.DataFrame(
                _make_logs("Star One", "BOS", 10, pts=28.0, fga=20.0, mins=35.0)
                + _make_logs("Star Two", "BOS", 10, pts=24.0, fga=17.0, mins=34.0)
                + _make_logs("Bench Q", "BOS", 10, pts=16.0, fga=12.0, mins=28.0)
                + _make_logs("Dal One", "DAL", 10, pts=26.0, fga=19.0, mins=35.0)
                + _make_logs("Dal Two", "DAL", 10, pts=20.0, fga=15.0, mins=32.0)
            )

        def teams(self):
            return pd.DataFrame([
                {"id": 1610612738, "full_name": "Boston Celtics", "abbreviation": "BOS"},
                {"id": 1610612742, "full_name": "Dallas Mavericks", "abbreviation": "DAL"},
            ])

    monkeypatch.setattr(stage1, "NBAClient", _FakeClient)
    stage1.run_stage1(mode="sides")
    saved = json.loads((tmp_path / "audit_intermediate.json").read_text(encoding="utf-8"))
    assert len(saved) == 1
    m = saved[0]
    assert m["h_trend"] == "flat"
    assert m["is_disqualified"] is False
    assert m["has_side_in_window"] is True
    assert m["best_window_side_spread"] == pytest.approx(-4.5)
    # Q bench rotation player (16 ppg, 28 mpg) triggers conservative deduction in both Totals & Sides
    assert m["inj_total_ded"] > 0.0
    assert m["net_inj_sides_adj"] < 0.0


# ── 17. Streamlined Stage 1 Gates, Same-Book CDN Spread & Continuous B2B ────

def test_compute_rest_total_adj_continuous_b2b_and_3in4():
    assert stage2.compute_rest_total_adj(1, 1, False, False) == pytest.approx(0.0)
    assert stage2.compute_rest_total_adj(0, 1, False, False, h_b2b=True, a_b2b=False) == pytest.approx(-0.3)
    assert stage2.compute_rest_total_adj(1, 0, False, False, h_b2b=False, a_b2b=True) == pytest.approx(-0.6)
    assert stage2.compute_rest_total_adj(0, 0, False, False, h_b2b=True, a_b2b=True) == pytest.approx(-0.9)
    # Compound rested opponent vs road B2B, and bilateral 3-in-4 + bilateral B2B floor at -2.5
    assert stage2.compute_rest_total_adj(2, 0, False, True, h_b2b=False, a_b2b=True) == pytest.approx(-0.9)
    assert stage2.compute_rest_total_adj(0, 0, True, True, h_b2b=True, a_b2b=True) == pytest.approx(-2.5)
    assert stage2.compute_rest_total_adj(3, 3, False, False, h_b2b=False, a_b2b=False) == pytest.approx(1.0)


def test_stage1_same_book_cdn_spread_and_legacy_home_b2b_fallback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ts_utc = pd.Timestamp("2026-11-16T00:00:00Z")

    class _FakeClient:
        def _power_devig(self, a, b):
            return NBAClient._power_devig(a, b)

        def upcoming_games(self, days=2, tz="WAT"):
            return pd.DataFrame([{
                "game_id": "0022600901",
                "matchup": "DAL @ BOS",
                "date_wat": "Mon, Nov 16, 2026",
                "time_wat": "01:00 AM WAT",
                "timestamp_utc": ts_utc,
            }])

        def football_com_odds(self):
            # Football.com main spread is -6.5 even though NBA CDN open & current spread are both -7.5
            return pd.DataFrame([
                {
                    "market": "2way", "market_desc": "Winner", "is_main_line": True,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0,
                    "home_odds": 1.38, "away_odds": 3.10, "home_prob_devig": 0.692, "away_prob_devig": 0.308,
                },
                {
                    "market": "spread", "market_desc": "Handicap -4.5", "is_main_line": False,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": -4.5, "away_spread": 4.5,
                    "home_odds": 1.54, "away_odds": 2.48, "home_prob_devig": 0.617, "away_prob_devig": 0.383,
                },
                {
                    "market": "spread", "market_desc": "Handicap -6.5", "is_main_line": True,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": -6.5, "away_spread": 6.5,
                    "home_odds": 1.90, "away_odds": 1.90, "home_prob_devig": 0.50, "away_prob_devig": 0.50,
                },
                {
                    "market": "total", "market_desc": "O/U 225.5", "is_main_line": True,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0, "home_odds": 1.90, "away_odds": 1.90,
                    "home_prob_devig": 0.50, "away_prob_devig": 0.50,
                    "total_line": 225.5, "over_odds": 1.90, "under_odds": 1.90,
                    "over_prob_devig": 0.50, "under_prob_devig": 0.50,
                    "open_total_line": 225.5, "open_over_odds": 1.90, "open_under_odds": 1.90,
                },
                {
                    "market": "total", "market_desc": "O/U 218.5", "is_main_line": False,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0, "home_odds": 1.48, "away_odds": 2.65,
                    "home_prob_devig": 0.65, "away_prob_devig": 0.35,
                    "total_line": 218.5, "over_odds": 1.48, "under_odds": 2.65,
                    "over_prob_devig": 0.65, "under_prob_devig": 0.35,
                    "open_total_line": 225.5, "open_over_odds": 1.90, "open_under_odds": 1.90,
                },
            ])

        def live_odds(self):
            return pd.DataFrame([
                {"gameId": "0022600901", "homeTeamId": 1610612738, "awayTeamId": 1610612742, "market": "2way", "book": "BookA", "type": "home", "odds": 1.38, "opening_odds": 1.40, "spread": np.nan, "opening_spread": np.nan},
                {"gameId": "0022600901", "homeTeamId": 1610612738, "awayTeamId": 1610612742, "market": "2way", "book": "BookA", "type": "away", "odds": 3.10, "opening_odds": 3.00, "spread": np.nan, "opening_spread": np.nan},
                {"gameId": "0022600901", "homeTeamId": 1610612738, "awayTeamId": 1610612742, "market": "spread", "book": "BookA", "type": "home", "odds": 1.90, "opening_odds": 1.90, "spread": -7.5, "opening_spread": -7.5},
                {"gameId": "0022600901", "homeTeamId": 1610612738, "awayTeamId": 1610612742, "market": "spread", "book": "BookA", "type": "away", "odds": 1.90, "opening_odds": 1.90, "spread": 7.5, "opening_spread": 7.5},
            ])

        def league_team_stats(self, season, measure_type="Advanced", last_n_games=0):
            return pd.DataFrame([
                {"TEAM_ID": 1610612738, "TEAM_NAME": "Boston Celtics", "GP": 10, "NET_RATING": 8.0, "OFF_RATING": 118.0, "DEF_RATING": 110.0, "PACE": 100.0},
                {"TEAM_ID": 1610612742, "TEAM_NAME": "Dallas Mavericks", "GP": 10, "NET_RATING": 1.0, "OFF_RATING": 114.0, "DEF_RATING": 113.0, "PACE": 100.0},
            ])

        def schedule(self, raw=True):
            # BOS played on Nov 14 ET -> Nov 15 ET game is Home B2B for BOS; DAL played Nov 13 -> a_rest = 1
            return pd.DataFrame([
                {"gameDateEst": "2026-11-14T00:00:00Z", "homeTeam_teamTricode": "BOS", "awayTeam_teamTricode": "NYK"},
                {"gameDateEst": "2026-11-13T00:00:00Z", "homeTeam_teamTricode": "DAL", "awayTeam_teamTricode": "MEM"},
            ])

        def injuries(self):
            return pd.DataFrame()

        def lineups(self):
            return pd.DataFrame()

        def all_player_game_logs(self, season):
            return pd.DataFrame(
                _make_logs("Star One", "BOS", 10, pts=28.0, fga=20.0, mins=35.0)
                + _make_logs("Dal One", "DAL", 10, pts=26.0, fga=19.0, mins=35.0)
            )

        def teams(self):
            return pd.DataFrame([
                {"id": 1610612738, "full_name": "Boston Celtics", "abbreviation": "BOS"},
                {"id": 1610612742, "full_name": "Dallas Mavericks", "abbreviation": "DAL"},
            ])

    monkeypatch.setattr(stage1, "NBAClient", _FakeClient)
    stage1.run_stage1(mode="sides")
    saved = json.loads((tmp_path / "audit_intermediate.json").read_text(encoding="utf-8"))
    assert len(saved) == 1
    m = saved[0]
    assert m["h_b2b"] is True
    assert m["cdn_h_spread_curr"] == pytest.approx(-7.5)
    assert m["cdn_a_spread_curr"] == pytest.approx(7.5)
    assert m["is_disqualified"] is False
    assert m["is_disqualified_totals"] is False
    assert m["rest_total_adj"] == pytest.approx(-0.3)

    # Legacy fallback (when is_disqualified is omitted): Home B2B passes while Road B2B still blocks
    legacy_payload = [
        {"game_id": "g_home_b2b", "p_home_devig": 0.65, "h_b2b": True, "a_b2b": False, "h_trend": "flat", "eff_net_diff_h": 5.0},
        {"game_id": "g_road_b2b", "p_home_devig": 0.35, "h_b2b": False, "a_b2b": True, "a_trend": "flat", "eff_net_diff_h": -5.0},
    ]
    (tmp_path / "audit_intermediate.json").write_text(json.dumps(legacy_payload), encoding="utf-8")
    cand_ids, _ = stage2.load_candidate_games(_FakeClient())
    assert cand_ids == ["g_home_b2b"]


# ── 18. Comprehensive 23-Bug Audit & Design Alignment Regressions ──────────

def test_team_quality_centering_and_zero_gp_fallback():
    # League environment shifts: prev=110.0, curr=116.0, L10=121.0; plus Team 3 at GP=0 (prior only)
    stats_curr = pd.DataFrame([
        {"TEAM_ID": 1, "TEAM_NAME": "Alpha", "GP": 5, "OFF_RATING": 120.0, "DEF_RATING": 112.0, "NET_RATING": 8.0, "PACE": 100.0},
        {"TEAM_ID": 2, "TEAM_NAME": "Beta", "GP": 5, "OFF_RATING": 112.0, "DEF_RATING": 120.0, "NET_RATING": -8.0, "PACE": 98.0},
    ]).set_index("TEAM_ID")
    stats_prev = pd.DataFrame([
        {"TEAM_ID": 1, "TEAM_NAME": "Alpha", "GP": 82, "OFF_RATING": 114.0, "DEF_RATING": 106.0, "NET_RATING": 8.0, "PACE": 100.0},
        {"TEAM_ID": 2, "TEAM_NAME": "Beta", "GP": 82, "OFF_RATING": 106.0, "DEF_RATING": 114.0, "NET_RATING": -8.0, "PACE": 98.0},
        {"TEAM_ID": 3, "TEAM_NAME": "Gamma", "GP": 82, "OFF_RATING": 112.0, "DEF_RATING": 108.0, "NET_RATING": 4.0, "PACE": 101.0},
        {"TEAM_ID": 4, "TEAM_NAME": "Delta", "GP": 82, "OFF_RATING": 108.0, "DEF_RATING": 112.0, "NET_RATING": -4.0, "PACE": 99.0},
    ]).set_index("TEAM_ID")
    stats_l10 = pd.DataFrame([
        {"TEAM_ID": 1, "TEAM_NAME": "Alpha", "GP": 5, "OFF_RATING": 125.0, "DEF_RATING": 117.0, "NET_RATING": 8.0, "PACE": 100.0},
        {"TEAM_ID": 2, "TEAM_NAME": "Beta", "GP": 5, "OFF_RATING": 117.0, "DEF_RATING": 125.0, "NET_RATING": -8.0, "PACE": 98.0},
    ]).set_index("TEAM_ID")

    tq = stage2.compute_team_quality_map(stats_curr, stats_prev, stats_l10)
    assert tq[1]["eff_off"] == pytest.approx(120.0)
    assert tq[1]["eff_def"] == pytest.approx(112.0)
    assert tq[2]["eff_off"] == pytest.approx(112.0)
    assert tq[2]["eff_def"] == pytest.approx(120.0)
    # GP=0 team fallback uses centered prior stats
    assert 3 in tq
    assert tq[3]["gp"] == 0
    assert tq[3]["eff_off"] == pytest.approx(118.0)
    assert tq[3]["eff_def"] == pytest.approx(114.0)

    # L10 centering at GP=30 (w_recent = 0.25) eliminates league L10 pace/efficiency drift
    stats_curr_30 = stats_curr.assign(GP=30)
    tq30 = stage2.compute_team_quality_map(stats_curr_30, stats_prev, stats_l10)
    assert tq30[1]["eff_off"] == pytest.approx(120.0)
    assert tq30[1]["eff_def"] == pytest.approx(112.0)

    # Four Factors + unit stat GP=0 fallback (no empty dict / KeyError: 'gp')
    ff_curr = pd.DataFrame([
        {"TEAM_ID": 1, "TEAM_NAME": "Alpha", "GP": 5, "EFG_PCT": 0.56, "TM_TOV_PCT": 0.13, "OREB_PCT": 0.25, "FTA_RATE": 0.24,
         "OPP_EFG_PCT": 0.52, "OPP_TOV_PCT": 0.14, "OPP_OREB_PCT": 0.23, "OPP_FTA_RATE": 0.22},
    ]).set_index("TEAM_ID")
    ff_prev = pd.DataFrame([
        {"TEAM_ID": 1, "TEAM_NAME": "Alpha", "GP": 82, "EFG_PCT": 0.54, "TM_TOV_PCT": 0.14, "OREB_PCT": 0.24, "FTA_RATE": 0.23,
         "OPP_EFG_PCT": 0.53, "OPP_TOV_PCT": 0.14, "OPP_OREB_PCT": 0.24, "OPP_FTA_RATE": 0.23},
        {"TEAM_ID": 3, "TEAM_NAME": "Gamma", "GP": 82, "EFG_PCT": 0.57, "TM_TOV_PCT": 0.12, "OREB_PCT": 0.27, "FTA_RATE": 0.26,
         "OPP_EFG_PCT": 0.51, "OPP_TOV_PCT": 0.15, "OPP_OREB_PCT": 0.22, "OPP_FTA_RATE": 0.21},
    ]).set_index("TEAM_ID")
    sc_curr = pd.DataFrame([
        {"TEAM_ID": 1, "PCT_PTS_3PT": 0.38, "PCT_PTS_PAINT": 0.44, "PCT_PTS_FT": 0.16, "PCT_PTS_FB": 0.14},
    ]).set_index("TEAM_ID")
    sc_prev = pd.DataFrame([
        {"TEAM_ID": 1, "PCT_PTS_3PT": 0.36, "PCT_PTS_PAINT": 0.43, "PCT_PTS_FT": 0.17, "PCT_PTS_FB": 0.13},
        {"TEAM_ID": 3, "PCT_PTS_3PT": 0.33, "PCT_PTS_PAINT": 0.46, "PCT_PTS_FT": 0.18, "PCT_PTS_FB": 0.11},
    ]).set_index("TEAM_ID")

    ff3 = stage2.blend_four_factors(ff_curr, ff_prev, sc_curr, sc_prev, tid=3)
    assert ff3["gp"] == 0
    assert ff3["efg"] == pytest.approx(0.57)
    assert ff3["pct_pts_paint"] == pytest.approx(0.46)
    assert ff3["pct_pts_ft"] == pytest.approx(0.18)

    # Unit stat blender: GP=0 falls back to prior centered; missing from df_p does not subtract lg_p
    unit_c = pd.DataFrame([{"TEAM_ID": 99, "GP": 4, "NET_RATING": 6.0}]).set_index("TEAM_ID")
    unit_p = pd.DataFrame([{"TEAM_ID": 3, "GP": 82, "NET_RATING": 4.0}]).set_index("TEAM_ID")
    assert stage2.blend_league_centered_unit_stat(unit_c, unit_p, tid=3, lg_c=0.0, lg_p=1.5, col="NET_RATING") == pytest.approx(2.5)
    assert stage2.blend_league_centered_unit_stat(unit_c, unit_p, tid=99, lg_c=2.0, lg_p=1.5, col="NET_RATING") == pytest.approx(6.0)


def test_calibrate_margin_nan_and_high_floor_and_sides_score():
    # Signed (z0 - z1) > 0.12: positive gap calibrates, inverted gap falls back to SIGMA_MARGIN
    sig_ok, mu_ok = stage2.calibrate_margin_sigma_and_mu(-5.5, 0.70, 0.50)
    assert 11.5 <= sig_ok <= 16.5
    assert mu_ok > 0.0

    sig_inv, mu_inv = stage2.calibrate_margin_sigma_and_mu(-5.5, 0.55, 0.80)
    assert sig_inv == pytest.approx(stage2.SIGMA_MARGIN)
    assert np.isfinite(mu_inv)

    # evaluate_total_ticket must never propagate NaN when market_implied_total or devig probs are NaN
    out_nan = stage2.evaluate_total_ticket(
        {"total_line": 220.5, "odds_num": 1.50, "mkt_devig_p": np.nan, "under_odds": np.nan},
        anchored_fair_total=225.0,
        market_implied_total=np.nan,
    )
    assert out_nan["mkt_devig_p"] == pytest.approx(0.5)
    assert np.isfinite(out_nan["model_p"])
    assert np.isfinite(out_nan["ev_pct"])

    out_devig = stage2.evaluate_total_ticket(
        {"total_line": 220.5, "odds_num": 1.50, "mkt_devig_p": np.nan, "under_odds": 2.40},
        anchored_fair_total=228.5,
        market_implied_total=np.nan,
    )
    expected_mkt_p, _ = NBAClient._power_devig(1.50, 2.40)
    assert out_devig["mkt_devig_p"] == pytest.approx(expected_mkt_p)


def test_offseason_zero_gp_injury_migration_and_team_prev_gp():
    # Player X played 60 games for ATL last season, has 0 current games, and appears on MIL's live injury report
    curr_df = pd.DataFrame(
        _make_logs("Atl Role", "ATL", 3, pts=10.0, fga=8.0, mins=22.0)
        + _make_logs("Mil Guard", "MIL", 3, pts=14.0, fga=11.0, mins=26.0)
    )
    prev_df = pd.DataFrame(
        _make_logs("Offseason Star", "ATL", 60, pts=27.0, fga=20.0, mins=35.0)
        + _make_logs("Traded Vet", "TOR", 40, pts=18.0, fga=14.0, mins=30.0, start_date="2025-10-20")
        + _make_logs("Traded Vet", "OKC", 25, pts=20.0, fga=15.0, mins=31.0, start_date="2026-02-01")
    )
    inj_df = pd.DataFrame([
        {"team": "Milwaukee Bucks", "team_abbreviation": "MIL", "player": "Offseason Star", "status": "Out", "comment": "", "detail": "", "injury_type": ""},
    ])

    top_early = stage1.build_team_top_players(
        curr_df, prev_df, team_gp_by_tri={"ATL": 3, "MIL": 3}, injuries_df=inj_df, top_n=2
    )
    assert "Offseason Star" not in top_early.get("ATL", [])
    assert top_early["MIL"][0] == "Offseason Star"

    # At team_gp >= 15 (Decision #4), 0-GP prior players drop out
    top_late = stage1.build_team_top_players(
        curr_df, prev_df, team_gp_by_tri={"ATL": 15, "MIL": 15}, injuries_df=inj_df, top_n=2
    )
    assert "Offseason Star" not in top_late.get("MIL", [])

    # lookup_player_stats exposes team_prev_gp for prior-season mid-season acquisitions (25 OKC GP out of 65)
    stats_prev = stage1.build_player_stats_lookup(prev_df)
    vet = stage1.lookup_player_stats("Traded Vet", "OKC", {}, stats_prev)
    assert vet["prev_gp"] == 65
    assert vet["team_prev_gp"] == 25
    assert vet["same_prev_team"] is True
    # At team_gp=5: w_prior=0.75, prior_share=25/65 -> active share scaled by team_prev_gp, not full 65
    assert stage2._compute_unbaked_active_share(vet, team_gp=5) == pytest.approx(0.75 * (25.0 / 65.0))


def test_stage1_stage2_parity_gates_cdn_median_fc_open_and_json_sanitization(tmp_path, monkeypatch, capsys):
    # 1) RFC 8259 JSON sanitization
    import pipeline_common
    raw = {"nan_val": np.nan, "inf_val": float("inf"), "ts": pd.Timestamp("2026-11-16T00:00:00Z"), "flag": np.bool_(True)}
    sanitized = pipeline_common.sanitize_json_payload(raw)
    dumped = json.dumps(sanitized, allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped
    assert sanitized["flag"] is True

    # 2) Multi-region CDN dedup ("Novibet" twice) + np.median spreads + missing-2way favorite inference
    g_cdn = pd.DataFrame([
        {"market": "2way", "book": "Novibet", "type": "home", "odds": 1.30, "opening_odds": np.nan, "spread": np.nan, "opening_spread": np.nan},
        {"market": "2way", "book": "Novibet", "type": "away", "odds": 3.50, "opening_odds": np.nan, "spread": np.nan, "opening_spread": np.nan},
        {"market": "2way", "book": "Novibet", "type": "home", "odds": 1.30, "opening_odds": np.nan, "spread": np.nan, "opening_spread": np.nan},
        {"market": "2way", "book": "Novibet", "type": "away", "odds": 3.50, "opening_odds": np.nan, "spread": np.nan, "opening_spread": np.nan},
        {"market": "2way", "book": "BookB", "type": "home", "odds": 1.40, "opening_odds": np.nan, "spread": np.nan, "opening_spread": np.nan},
        {"market": "2way", "book": "BookB", "type": "away", "odds": 3.00, "opening_odds": np.nan, "spread": np.nan, "opening_spread": np.nan},
        {"market": "spread", "book": "Novibet", "type": "home", "odds": 1.90, "opening_odds": 1.90, "spread": -4.0, "opening_spread": -4.0},
        {"market": "spread", "book": "BookB", "type": "home", "odds": 1.90, "opening_odds": 1.90, "spread": -5.0, "opening_spread": -5.0},
        {"market": "spread", "book": "BookC", "type": "home", "odds": 1.90, "opening_odds": 1.90, "spread": -9.0, "opening_spread": -9.0},
    ])
    agg = pipeline_common.aggregate_cdn_odds_for_game(g_cdn, power_devig_fn=NBAClient._power_devig)
    assert len(agg["home_probs_cdn"]) == 2
    assert agg["cdn_ho_curr"] == pytest.approx(1.35)
    assert agg["cdn_h_spread_curr"] == pytest.approx(-5.0)  # median, not mean

    p_h_inf, p_a_inf = pipeline_common.infer_favorite_from_spread(7.5)
    assert p_h_inf < 0.5 < p_a_inf  # Home +7.5 means AWAY is favorite

    # 3) audit_matchup_odds: non-synthetic NBA CDN odds + fc_h_sp_devig meta fallback + timestamp_utc fallback
    fc_df_empty = pd.DataFrame()
    cdn_only = pd.DataFrame([
        {"gameId": "0022600955", "homeTeamId": 10, "awayTeamId": 20, "market": "2way", "book": "BookA", "type": "home", "odds": 1.52, "opening_odds": 1.55, "spread": np.nan, "opening_spread": np.nan},
        {"gameId": "0022600955", "homeTeamId": 10, "awayTeamId": 20, "market": "2way", "book": "BookA", "type": "away", "odds": 2.60, "opening_odds": 2.55, "spread": np.nan, "opening_spread": np.nan},
    ])
    res_cdn = stage2.audit_matchup_odds(
        fc_df_empty, cdn_only, "0022600955",
        meta_entry={"home_tid": 10, "away_tid": 20, "avg_h_spread": -4.5, "fc_h_sp_devig": 0.54, "timestamp_utc": "2026-11-16T00:00:00Z"},
        sched_row=None,
    )
    assert res_cdn["home_tid"] == 10
    assert res_cdn["devig_spread_p"] == pytest.approx(0.54)
    assert len(res_cdn["qual_tickets"]) >= 1
    assert res_cdn["qual_tickets"][0]["book"] == "NBA CDN"

    # 4) End-to-end Tomorrow's Slate FC opening fallback + Stage 2 fav_side lock & live drift gate + Totals high_floor_share & lg_avg_ortg
    monkeypatch.chdir(tmp_path)
    ts_utc = pd.Timestamp("2026-11-17T00:00:00Z")
    drift_flag = {"flipped": False}

    class _ParityClient:
        @staticmethod
        def _power_devig(a, b):
            return NBAClient._power_devig(a, b)

        def upcoming_games(self, days=2, tz="WAT"):
            return pd.DataFrame([{
                "game_id": "0022600960",
                "matchup": "DAL @ BOS",
                "date_wat": "Tue, Nov 17, 2026",
                "time_wat": "01:00 AM WAT",
                "timestamp_utc": ts_utc,
            }])

        def football_com_odds(self):
            # Missing open on CDN; FC snapshot has open_home_spread=-6.5 while curr is -5.0 (+1.5 fade -> blocks in Sides!)
            # Totals remained flat with valid [1.45, 1.55] Over
            ho, ao = (2.75, 1.48) if drift_flag["flipped"] else (1.48, 2.75)
            ph, pa = (0.35, 0.65) if drift_flag["flipped"] else (0.65, 0.35)
            return pd.DataFrame([
                {
                    "market": "2way", "market_desc": "Winner", "is_main_line": True,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0,
                    "home_odds": ho, "away_odds": ao, "home_prob_devig": ph, "away_prob_devig": pa,
                    "open_home_odds": 1.48, "open_away_odds": 2.75, "open_home_spread": np.nan, "open_away_spread": np.nan,
                },
                {
                    "market": "spread", "market_desc": "Handicap -5.0", "is_main_line": True,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": -5.0, "away_spread": 5.0,
                    "home_odds": 1.90, "away_odds": 1.90, "home_prob_devig": 0.50, "away_prob_devig": 0.50,
                    "open_home_odds": np.nan, "open_away_odds": np.nan, "open_home_spread": -6.5, "open_away_spread": 6.5,
                },
                {
                    "market": "total", "market_desc": "O/U 225.5", "is_main_line": True,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0, "home_odds": 1.90, "away_odds": 1.90,
                    "home_prob_devig": 0.50, "away_prob_devig": 0.50,
                    "total_line": 225.5, "over_odds": 1.90, "under_odds": 1.90,
                    "over_prob_devig": 0.50, "under_prob_devig": 0.50,
                    "open_total_line": 225.5, "open_over_odds": 1.90, "open_under_odds": 1.90,
                },
                {
                    "market": "total", "market_desc": "O/U 217.5", "is_main_line": False,
                    "home_tri": "BOS", "away_tri": "DAL", "home_tid": 1610612738, "away_tid": 1610612742,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0, "home_odds": 1.50, "away_odds": 2.60,
                    "home_prob_devig": 0.634, "away_prob_devig": 0.366,
                    "total_line": 217.5, "over_odds": 1.50, "under_odds": 2.60,
                    "over_prob_devig": 0.634, "under_prob_devig": 0.366,
                    "open_total_line": 225.5, "open_over_odds": 1.90, "open_under_odds": 1.90,
                },
            ])

        def live_odds(self):
            if drift_flag["flipped"]:
                return pd.DataFrame([
                    {"gameId": "0022600960", "homeTeamId": 1610612738, "awayTeamId": 1610612742, "market": "2way", "book": "BookA", "type": "home", "odds": 2.75, "opening_odds": 1.48, "spread": np.nan, "opening_spread": np.nan},
                    {"gameId": "0022600960", "homeTeamId": 1610612738, "awayTeamId": 1610612742, "market": "2way", "book": "BookA", "type": "away", "odds": 1.48, "opening_odds": 2.75, "spread": np.nan, "opening_spread": np.nan},
                ])
            return pd.DataFrame()  # No CDN odds yet (tomorrow's slate)

        def league_team_stats(self, season, measure_type="Advanced", last_n_games=0, **kwargs):
            if measure_type == "Four Factors":
                return pd.DataFrame([
                    {"TEAM_ID": 1610612738, "TEAM_NAME": "Boston Celtics", "GP": 25, "EFG_PCT": 0.56, "TM_TOV_PCT": 0.12, "OREB_PCT": 0.25, "FTA_RATE": 0.24, "OPP_EFG_PCT": 0.52, "OPP_TOV_PCT": 0.14, "OPP_OREB_PCT": 0.23, "OPP_FTA_RATE": 0.22},
                    {"TEAM_ID": 1610612742, "TEAM_NAME": "Dallas Mavericks", "GP": 25, "EFG_PCT": 0.54, "TM_TOV_PCT": 0.13, "OREB_PCT": 0.24, "FTA_RATE": 0.23, "OPP_EFG_PCT": 0.53, "OPP_TOV_PCT": 0.13, "OPP_OREB_PCT": 0.24, "OPP_FTA_RATE": 0.23},
                ])
            if measure_type == "Scoring":
                return pd.DataFrame([
                    {"TEAM_ID": 1610612738, "PCT_PTS_3PT": 0.38, "PCT_PTS_PAINT": 0.42, "PCT_PTS_FT": 0.16, "PCT_PTS_FB": 0.20},
                    {"TEAM_ID": 1610612742, "PCT_PTS_3PT": 0.35, "PCT_PTS_PAINT": 0.44, "PCT_PTS_FT": 0.17, "PCT_PTS_FB": 0.18},
                ])
            return pd.DataFrame([
                {"TEAM_ID": 1610612738, "TEAM_NAME": "Boston Celtics", "GP": 25, "NET_RATING": 8.0, "OFF_RATING": 122.0, "DEF_RATING": 114.0, "PACE": 100.0},
                {"TEAM_ID": 1610612742, "TEAM_NAME": "Dallas Mavericks", "GP": 25, "NET_RATING": 2.0, "OFF_RATING": 116.0, "DEF_RATING": 114.0, "PACE": 100.0},
            ])

        def team_lineups(self, **kwargs):
            return pd.DataFrame([
                {"TEAM_ID": 1610612738, "NET_RATING": 10.0, "MIN": 200.0},
                {"TEAM_ID": 1610612742, "NET_RATING": 1.0, "MIN": 200.0},
            ])

        def get(self, *args, **kwargs):
            class _R:
                def df(self):
                    return pd.DataFrame([
                        {"TEAM_ID": 1610612738, "NET_RATING": 7.0},
                        {"TEAM_ID": 1610612742, "NET_RATING": -1.0},
                    ])
            return _R()

        def games(self, season):
            return pd.DataFrame([
                {"TEAM_ID": 1610612738, "PLUS_MINUS": 10.0, "PTS": 118.0},
                {"TEAM_ID": 1610612738, "PLUS_MINUS": 4.0, "PTS": 114.0},
                {"TEAM_ID": 1610612742, "PLUS_MINUS": -6.0, "PTS": 110.0},
                {"TEAM_ID": 1610612742, "PLUS_MINUS": 2.0, "PTS": 112.0},
            ])

        def schedule(self, raw=True):
            return pd.DataFrame([
                {"gameId": "0022600010", "gameDateEst": "2026-11-12T00:00:00Z", "homeTeam_teamTricode": "BOS", "awayTeam_teamTricode": "DAL"}
            ])

        def injuries(self):
            return pd.DataFrame()

        def all_player_game_logs(self, season):
            return pd.DataFrame(_make_logs("Star One", "BOS", 25, pts=25.0, fga=18.0, mins=34.0))

        def teams(self):
            return pd.DataFrame([
                {"id": 1610612738, "full_name": "Boston Celtics", "abbreviation": "BOS"},
                {"id": 1610612742, "full_name": "Dallas Mavericks", "abbreviation": "DAL"},
            ])

    monkeypatch.setattr(stage1, "NBAClient", _ParityClient)
    monkeypatch.setattr(stage2, "NBAClient", _ParityClient)
    stage1.run_stage1(mode="totals")
    saved = json.loads((tmp_path / "audit_intermediate.json").read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert len(saved) == 1
    assert saved[0]["timestamp_utc"] is not None
    # FC opening spread fallback caught +1.5 spread fade (-6.5 -> -5.0)
    assert saved[0]["is_disqualified"] is True
    assert any("Adverse spread movement" in r for r in saved[0]["disqualification_reasons"])
    assert saved[0]["is_disqualified_totals"] is False

    # Run Stage 2 Totals and verify Paint+FT High-Floor label & values ((58.0%+61.0%)/2=59.5%, not inflated by +FB)
    capsys.readouterr()
    stage2.run_stage2_totals()
    tot_out = capsys.readouterr().out
    assert "High-Floor Share (Paint+FT) 59.5%" in tot_out

    # Test fav_side lock when Stage 1 qualified HOME, then live odds flip favorite to AWAY
    saved[0]["is_disqualified"] = False
    saved[0]["disqualification_reasons"] = []
    (tmp_path / "audit_intermediate.json").write_text(json.dumps(saved), encoding="utf-8")
    drift_flag["flipped"] = True
    stage2.run_stage2_sides()
    sides_out = capsys.readouterr().out
    assert "Live favorite flipped (HOME -> AWAY)" in sides_out


def test_empty_dataframes_injury_regex_weekday_schedule_filters(tmp_path, monkeypatch):
    # 1) safe_set_index + run_stage1 with empty upcoming_games must not raise KeyError
    import pipeline_common
    assert pipeline_common.safe_set_index(pd.DataFrame(), "TEAM_ID").empty
    monkeypatch.chdir(tmp_path)

    class _EmptyClient:
        def _power_devig(self, a, b):
            return NBAClient._power_devig(a, b)

        def upcoming_games(self, days=2, tz="WAT"):
            return pd.DataFrame()

        def football_com_odds(self):
            return pd.DataFrame()

        def live_odds(self):
            return pd.DataFrame()

        def league_team_stats(self, *a, **kw):
            return pd.DataFrame()

        def schedule(self, raw=True):
            return pd.DataFrame()

        def injuries(self):
            return pd.DataFrame()

        def all_player_game_logs(self, season):
            return pd.DataFrame()

        def teams(self):
            return pd.DataFrame()

    monkeypatch.setattr(stage1, "NBAClient", _EmptyClient)
    stage1.run_stage1(mode="sides")
    assert json.loads((tmp_path / "audit_intermediate.json").read_text(encoding="utf-8")) == []

    # 2) Injury regex word boundaries, Probable/Q precedence, stale weekday demotion, non-injury TX exclusion, and team fallback
    inj_df = pd.DataFrame([
        {"team": "Boston Celtics", "team_abbreviation": "BOS", "player": "Player Alpha", "status": "Day-To-Day", "comment": "Left his outing early with soreness", "detail": "Ankle", "injury_type": "Ankle"},
        {"team": "Boston Celtics", "team_abbreviation": "BOS", "player": "Player Beta", "status": "Questionable", "comment": "Could sit out", "detail": "Knee", "injury_type": "Knee"},
        {"team": "Boston Celtics", "team_abbreviation": "BOS", "player": "Player Gamma", "status": "Day-To-Day", "comment": "Ruled out for Wednesday's game", "detail": "Hip", "injury_type": "Hip"},
        {"team": "Boston Celtics", "team_abbreviation": "BOS", "player": "Player Delta", "status": "Day-To-Day", "comment": "Underwent procedure; ruled out for Wednesday", "detail": "Thumb", "injury_type": "Thumb"},
        {"team": "Boston Celtics", "team_abbreviation": "BOS", "player": "TwoWay Kid", "status": "Day-To-Day", "comment": "On a two-way contract, assigned to G League", "detail": "", "injury_type": "N/A"},
        {"team": "Utah Jazz", "team_abbreviation": "", "player": "Jazz Wing", "status": "Out", "comment": "", "detail": "Back", "injury_type": "Back"},
    ])
    bos_filtered = stage1._filter_team_injuries(inj_df, "BOS", "Boston Celtics")
    out_sun, q_sun = stage1.parse_injuries_for_team(bos_filtered, "BOS", {}, {}, game_date=date(2026, 11, 15))  # Sunday
    assert {p["name"] for p in out_sun} == {"Player Delta"}
    assert {p["name"] for p in q_sun} == {"Player Alpha", "Player Beta", "Player Gamma"}

    # On Wednesday (same weekday), Gamma stays OUT
    out_wed, q_wed = stage1.parse_injuries_for_team(bos_filtered, "BOS", {}, {}, game_date=date(2026, 11, 18))
    assert {p["name"] for p in out_wed} == {"Player Gamma", "Player Delta"}
    assert "TwoWay Kid" not in {p["name"] for p in out_wed + q_wed}

    # Blank team_abbreviation matched via team full name
    uta_filtered = stage1._filter_team_injuries(inj_df, "UTA", "Utah Jazz")
    out_uta, _ = stage1.parse_injuries_for_team(uta_filtered, "UTA", {}, {})
    assert [p["name"] for p in out_uta] == ["Jazz Wing"]

    # 3) build_team_schedule_dates excludes 001* preseason, 006* exhibition, postponedStatus=='Y', and 'PPD'
    sched = pd.DataFrame([
        {"gameId": "0012600001", "gameDateEst": "2026-10-10T00:00:00Z", "homeTeam_teamTricode": "BOS", "awayTeam_teamTricode": "NYK", "postponedStatus": "N", "gameStatusText": "Final"},
        {"gameId": "0062600001", "gameDateEst": "2026-12-15T00:00:00Z", "homeTeam_teamTricode": "BOS", "awayTeam_teamTricode": "NYK", "postponedStatus": "N", "gameStatusText": "Final"},
        {"gameId": "0022600100", "gameDateEst": "2026-11-10T00:00:00Z", "homeTeam_teamTricode": "BOS", "awayTeam_teamTricode": "NYK", "postponedStatus": "Y", "gameStatusText": ""},
        {"gameId": "0022600101", "gameDateEst": "2026-11-11T00:00:00Z", "homeTeam_teamTricode": "BOS", "awayTeam_teamTricode": "NYK", "postponedStatus": "N", "gameStatusText": "PPD"},
        {"gameId": "0022600102", "gameDateEst": "2026-11-14T00:00:00Z", "homeTeam_teamTricode": "BOS", "awayTeam_teamTricode": "NYK", "postponedStatus": "N", "gameStatusText": "Final"},
    ])
    sdates = stage1.build_team_schedule_dates(sched)
    assert sdates["BOS"] == [date(2026, 11, 14)]


# ── 21. Match Total Unders: Safety Gates, Calibration, Symmetry & Q Exclusion ─

def test_totals_under_safety_gates_and_asymmetry():
    # Downward line movement blocks Over but PASSES Under
    over_down = stage1.evaluate_totals_safety_gates(
        home_tri="BOS", away_tri="DAL", total_trend="down", has_over_in_window=True, side="over"
    )
    under_down = stage1.evaluate_totals_safety_gates(
        home_tri="BOS", away_tri="DAL", total_trend="down", has_under_in_window=True, side="under"
    )
    assert any("Adverse total movement" in r for r in over_down)
    assert under_down == []

    # Upward line movement blocks Under but PASSES Over
    over_up = stage1.evaluate_totals_safety_gates(
        home_tri="BOS", away_tri="DAL", total_trend="up", has_over_in_window=True, side="over"
    )
    under_up = stage1.evaluate_totals_safety_gates(
        home_tri="BOS", away_tri="DAL", total_trend="up", has_under_in_window=True, side="under"
    )
    assert over_up == []
    assert any("Adverse total movement for Under" in r for r in under_up)

    # Bilateral 3-in-4 blocks Over (tired legs hurt scoring) but PASSES Under
    assert any("Bilateral 3-in-4" in r for r in stage1.evaluate_totals_safety_gates(h_3in4=True, a_3in4=True, side="over"))
    assert stage1.evaluate_totals_safety_gates(h_3in4=True, a_3in4=True, side="under") == []

    # Unilateral 3-in-4 vs rested opponent (>= 2d) and Blowout (|spread| > 11.5) block BOTH sides
    for side in ("over", "under"):
        assert any("3-in-4" in r for r in stage1.evaluate_totals_safety_gates(h_3in4=True, a_rest=2, side=side))
        assert any("Blowout" in r for r in stage1.evaluate_totals_safety_gates(main_h_spread=-12.0, side=side))

    # Window availability is checked per side independently
    assert any(
        "Alternate Under" in r
        for r in stage1.evaluate_totals_safety_gates(has_over_in_window=True, has_under_in_window=False, side="under")
    )
    assert stage1.evaluate_totals_safety_gates(has_over_in_window=False, has_under_in_window=True, side="under") == []


def test_evaluate_total_ticket_under_zero_edge_and_sign_symmetry():
    mu_mkt_total = 220.5

    # 1) Exact zero-edge invariant on Under ticket
    under_zero = stage2.evaluate_total_ticket(
        ticket={
            "side": "under",
            "market": "Under 228.5",
            "total_line": 228.5,
            "mkt_devig_p": 0.6702,
            "odds_num": 1.45,
            "over_odds": 2.80,
            "mu_mkt_total": mu_mkt_total,
            "sigma_mkt": 18.2,
        },
        anchored_fair_total=mu_mkt_total,
        market_implied_total=mu_mkt_total,
    )
    assert under_zero["side"] == "under"
    assert under_zero["buffer_pts"] == pytest.approx(8.0)
    assert under_zero["equity_pct"] == pytest.approx(0.0, abs=1e-9)
    assert under_zero["over_equity_pct"] == pytest.approx(0.0, abs=1e-9)

    # 2) Exact complement & mirror symmetry on the same line (228.5) and mirror shifts (+/- 3.0 pts)
    under_pos = stage2.evaluate_total_ticket(
        ticket={
            "side": "under",
            "total_line": 228.5,
            "mkt_devig_p": 0.67,
            "odds_num": 1.45,
            "mu_mkt_total": mu_mkt_total,
            "sigma_mkt": 18.2,
        },
        anchored_fair_total=217.5,
        market_implied_total=mu_mkt_total,
    )
    over_same_line = stage2.evaluate_total_ticket(
        ticket={
            "side": "over",
            "total_line": 228.5,
            "mkt_devig_p": 0.33,
            "odds_num": 2.80,
            "mu_mkt_total": mu_mkt_total,
            "sigma_mkt": 18.2,
        },
        anchored_fair_total=217.5,
        market_implied_total=mu_mkt_total,
    )
    over_mirror_pos = stage2.evaluate_total_ticket(
        ticket={
            "side": "over",
            "total_line": 212.5,
            "mkt_devig_p": 0.67,
            "odds_num": 1.45,
            "mu_mkt_total": mu_mkt_total,
            "sigma_mkt": 18.2,
        },
        anchored_fair_total=223.5,
        market_implied_total=mu_mkt_total,
    )
    assert under_pos["equity_pct"] > 0.0
    assert under_pos["model_p"] > 0.67
    assert over_same_line["equity_pct"] < 0.0
    assert under_pos["model_p"] + over_same_line["model_p"] == pytest.approx(1.0, abs=1e-9)
    assert under_pos["equity_pct"] == pytest.approx(-over_same_line["equity_pct"], abs=1e-9)
    assert under_pos["equity_pct"] == pytest.approx(over_mirror_pos["equity_pct"], abs=1e-9)

    # 3) NaN fallback on Under uses NBAClient._power_devig(over_odds, under_odds)[1]
    under_fb = stage2.evaluate_total_ticket(
        {"side": "under", "total_line": 228.5, "odds_num": 1.50, "over_odds": 2.60, "mkt_devig_p": np.nan},
        anchored_fair_total=219.0,
        market_implied_total=np.nan,
    )
    _, exp_un_p = NBAClient._power_devig(2.60, 1.50)
    assert under_fb["mkt_devig_p"] == pytest.approx(exp_un_p)
    assert np.isfinite(under_fb["model_p"]) and np.isfinite(under_fb["ev_pct"])

    # 4) Upper-tail OT skew calibration: +8.0p Under @ 67% vs -7.0p Over @ 67% -> sigma_under > sigma_over
    fc_skew = pd.DataFrame([
        {"total_line": 213.5, "over_odds": 1.45, "under_odds": 2.80, "over_prob_devig": 0.6702, "under_prob_devig": 0.3298},
        {"total_line": 220.5, "over_odds": 1.90, "under_odds": 1.90, "over_prob_devig": 0.5000, "under_prob_devig": 0.5000},
        {"total_line": 228.5, "over_odds": 2.80, "under_odds": 1.45, "over_prob_devig": 0.3298, "under_prob_devig": 0.6702},
    ])
    sig_ov, mu_tot = stage2.calibrate_total_sigma_and_mu(fc_skew, 220.5, 0.50)
    sig_un = stage2.calibrate_under_sigma(fc_skew, 220.5, 0.50)
    assert mu_tot == pytest.approx(220.5)
    assert sig_un > sig_ov
    assert sig_ov == pytest.approx(15.89, abs=0.2)
    assert sig_un == pytest.approx(18.16, abs=0.2)

    # 5) compute_game_total_ceiling computes 80th percentile without changing compute_game_total_stats 3-tuple
    games_df = pd.DataFrame([
        {"TEAM_ID": 10, "PTS": 100, "PLUS_MINUS": 0},   # 200
        {"TEAM_ID": 10, "PTS": 110, "PLUS_MINUS": 0},   # 220
        {"TEAM_ID": 10, "PTS": 120, "PLUS_MINUS": 0},   # 240
        {"TEAM_ID": 10, "PTS": 130, "PLUS_MINUS": 0},   # 260
    ])
    assert stage2.compute_game_total_ceiling(games_df, 10) == pytest.approx(np.percentile([200, 220, 240, 260], 80))


def test_totals_under_q_as_out_exclusion_and_one_per_game_dedup(tmp_path, monkeypatch, capsys):
    # 1) One-ticket-per-game deduplication never selects both Over and Under for the same game_id
    mixed_tickets = [
        {"game_id": "g1", "matchup": "DAL @ BOS", "side": "under", "market": "Under 228.5", "ticket_score": 9.2, "equity_pct": 3.8, "over_equity_pct": 3.8, "buffer_pts": 9.5, "ev_pct": 4.0, "model_p": 0.70},
        {"game_id": "g1", "matchup": "DAL @ BOS", "side": "over", "market": "Over 213.5", "ticket_score": 8.0, "equity_pct": 2.5, "over_equity_pct": 2.5, "buffer_pts": 7.0, "ev_pct": 2.2, "model_p": 0.68},
        {"game_id": "g2", "matchup": "NYK @ ORL", "side": "over", "market": "Over 208.5", "ticket_score": 7.5, "equity_pct": 2.0, "over_equity_pct": 2.0, "buffer_pts": 6.5, "ev_pct": 1.8, "model_p": 0.67},
    ]
    picked, runners = stage2.select_top_total_tickets_per_game(mixed_tickets, max_games=2)
    assert len(picked) == 2
    assert len(runners) == 0
    assert [p["game_id"] for p in picked] == ["g1", "g2"]
    assert picked[0]["side"] == "under"
    assert picked[1]["side"] == "over"

    # 2) End-to-end Stage 1 + Stage 2: Questionable 25 PPG star + downward total steam
    #    - Over is disqualified by total_trend=='down', Under qualifies
    #    - Q star is deducted for Over projection but EXCLUDED from Under projection (anchored_total_under > anchored_total)
    #    - Stage 2 evaluates and crowns the Under play
    monkeypatch.chdir(tmp_path)
    ts_utc = pd.Timestamp("2026-11-22T01:00:00Z")

    class _UnderParityClient:
        @staticmethod
        def _power_devig(a, b):
            return NBAClient._power_devig(a, b)

        def upcoming_games(self, days=2, tz="WAT"):
            return pd.DataFrame([{
                "game_id": "0022600990",
                "matchup": "ORL @ NYK",
                "date_wat": "Sun, Nov 22, 2026",
                "time_wat": "02:00 AM WAT",
                "timestamp_utc": ts_utc,
            }])

        def football_com_odds(self):
            return pd.DataFrame([
                {
                    "market": "2way", "market_desc": "Winner", "is_main_line": True,
                    "home_tri": "NYK", "away_tri": "ORL", "home_tid": 1610612752, "away_tid": 1610612753,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0,
                    "home_odds": 1.48, "away_odds": 2.75, "home_prob_devig": 0.65, "away_prob_devig": 0.35,
                    "open_home_odds": 1.48, "open_away_odds": 2.75, "open_home_spread": np.nan, "open_away_spread": np.nan,
                },
                {
                    "market": "spread", "market_desc": "Handicap -6.5", "is_main_line": True,
                    "home_tri": "NYK", "away_tri": "ORL", "home_tid": 1610612752, "away_tid": 1610612753,
                    "start_time_utc": ts_utc,
                    "home_spread": -6.5, "away_spread": 6.5,
                    "home_odds": 1.90, "away_odds": 1.90, "home_prob_devig": 0.50, "away_prob_devig": 0.50,
                    "open_home_odds": np.nan, "open_away_odds": np.nan, "open_home_spread": -6.5, "open_away_spread": 6.5,
                },
                {
                    "market": "total", "market_desc": "O/U 215.5", "is_main_line": False,
                    "home_tri": "NYK", "away_tri": "ORL", "home_tid": 1610612752, "away_tid": 1610612753,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0, "home_odds": 1.48, "away_odds": 2.70,
                    "home_prob_devig": 0.656, "away_prob_devig": 0.344,
                    "total_line": 215.5, "over_odds": 1.48, "under_odds": 2.70,
                    "over_prob_devig": 0.656, "under_prob_devig": 0.344,
                    "open_total_line": 224.5, "open_over_odds": 1.90, "open_under_odds": 1.90,
                },
                {
                    "market": "total", "market_desc": "O/U 222.5", "is_main_line": True,
                    "home_tri": "NYK", "away_tri": "ORL", "home_tid": 1610612752, "away_tid": 1610612753,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0, "home_odds": 1.90, "away_odds": 1.90,
                    "home_prob_devig": 0.50, "away_prob_devig": 0.50,
                    "total_line": 222.5, "over_odds": 1.90, "under_odds": 1.90,
                    "over_prob_devig": 0.50, "under_prob_devig": 0.50,
                    "open_total_line": 224.5, "open_over_odds": 1.90, "open_under_odds": 1.90,
                },
                {
                    "market": "total", "market_desc": "O/U 230.5", "is_main_line": False,
                    "home_tri": "NYK", "away_tri": "ORL", "home_tid": 1610612752, "away_tid": 1610612753,
                    "start_time_utc": ts_utc,
                    "home_spread": 0.0, "away_spread": 0.0, "home_odds": 2.75, "away_odds": 1.48,
                    "home_prob_devig": 0.344, "away_prob_devig": 0.656,
                    "total_line": 230.5, "over_odds": 2.75, "under_odds": 1.48,
                    "over_prob_devig": 0.344, "under_prob_devig": 0.656,
                    "open_total_line": 224.5, "open_over_odds": 1.90, "open_under_odds": 1.90,
                },
            ])

        def live_odds(self):
            return pd.DataFrame()

        def league_team_stats(self, season, measure_type="Advanced", last_n_games=0, **kwargs):
            if measure_type == "Four Factors":
                return pd.DataFrame([
                    {"TEAM_ID": 1610612752, "TEAM_NAME": "New York Knicks", "GP": 25, "EFG_PCT": 0.52, "TM_TOV_PCT": 0.14, "OREB_PCT": 0.24, "FTA_RATE": 0.22, "OPP_EFG_PCT": 0.50, "OPP_TOV_PCT": 0.14, "OPP_OREB_PCT": 0.22, "OPP_FTA_RATE": 0.21},
                    {"TEAM_ID": 1610612753, "TEAM_NAME": "Orlando Magic", "GP": 25, "EFG_PCT": 0.51, "TM_TOV_PCT": 0.15, "OREB_PCT": 0.24, "FTA_RATE": 0.23, "OPP_EFG_PCT": 0.49, "OPP_TOV_PCT": 0.15, "OPP_OREB_PCT": 0.21, "OPP_FTA_RATE": 0.22},
                ])
            if measure_type == "Scoring":
                return pd.DataFrame([
                    {"TEAM_ID": 1610612752, "PCT_PTS_3PT": 0.33, "PCT_PTS_PAINT": 0.44, "PCT_PTS_FT": 0.15, "PCT_PTS_FB": 0.10},
                    {"TEAM_ID": 1610612753, "PCT_PTS_3PT": 0.31, "PCT_PTS_PAINT": 0.46, "PCT_PTS_FT": 0.16, "PCT_PTS_FB": 0.11},
                ])
            # Slow-paced, defense-heavy ratings (raw total ~215 vs main 222.5 -> inside ±12p clip so Q diff is preserved)
            return pd.DataFrame([
                {"TEAM_ID": 1610612752, "TEAM_NAME": "New York Knicks", "GP": 25, "NET_RATING": 3.0, "OFF_RATING": 113.0, "DEF_RATING": 110.0, "PACE": 98.0},
                {"TEAM_ID": 1610612753, "TEAM_NAME": "Orlando Magic", "GP": 25, "NET_RATING": 1.0, "OFF_RATING": 111.0, "DEF_RATING": 110.0, "PACE": 98.0},
            ])

        def games(self, season):
            return pd.DataFrame([
                {"TEAM_ID": 1610612752, "PLUS_MINUS": 6.0, "PTS": 108.0},
                {"TEAM_ID": 1610612752, "PLUS_MINUS": 4.0, "PTS": 106.0},
                {"TEAM_ID": 1610612752, "PLUS_MINUS": -2.0, "PTS": 104.0},
                {"TEAM_ID": 1610612753, "PLUS_MINUS": 2.0, "PTS": 105.0},
                {"TEAM_ID": 1610612753, "PLUS_MINUS": -4.0, "PTS": 102.0},
                {"TEAM_ID": 1610612753, "PLUS_MINUS": 0.0, "PTS": 106.0},
            ])

        def schedule(self, raw=True):
            return pd.DataFrame([
                {"gameId": "0022600100", "gameDateEst": "2026-11-18T00:00:00Z", "homeTeam_teamTricode": "NYK", "awayTeam_teamTricode": "ORL"}
            ])

        def injuries(self):
            return pd.DataFrame([{
                "team": "New York Knicks",
                "team_abbreviation": "NYK",
                "player": "Knicks Star",
                "status": "Questionable",
                "comment": "Ankle soreness",
                "detail": "Ankle",
                "injury_type": "Ankle",
            }])

        def all_player_game_logs(self, season):
            return pd.DataFrame(_make_logs("Knicks Star", "NYK", 25, pts=26.0, fga=19.0, mins=35.0))

        def teams(self):
            return pd.DataFrame([
                {"id": 1610612752, "full_name": "New York Knicks", "abbreviation": "NYK"},
                {"id": 1610612753, "full_name": "Orlando Magic", "abbreviation": "ORL"},
            ])

    monkeypatch.setattr(stage1, "NBAClient", _UnderParityClient)
    monkeypatch.setattr(stage2, "NBAClient", _UnderParityClient)

    stage1.run_stage1(mode="totals", totals_side="both")
    saved = json.loads((tmp_path / "audit_intermediate.json").read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert len(saved) == 1
    row = saved[0]
    assert row["total_trend"] == "down"
    assert row["is_disqualified_totals_over"] is True
    assert row["is_disqualified_totals_under"] is False
    assert row["is_disqualified_totals"] is False
    # Q star deducted for Over (>0) and excluded for Under (==0)
    assert row["inj_total_ded"] > 0.0
    assert row["inj_total_ded_under"] == pytest.approx(0.0)
    assert row["raw_model_total_under"] > row["raw_model_total"]
    assert row["anchored_total_under"] > row["anchored_total"]
    assert row["best_window_under_line"] == pytest.approx(230.5)

    # load_candidate_games_totals respects --totals-side filtering
    assert stage2.load_candidate_games_totals(None, totals_side="both")[0] == ["0022600990"]
    assert stage2.load_candidate_games_totals(None, totals_side="under")[0] == ["0022600990"]
    assert stage2.load_candidate_games_totals(None, totals_side="over")[0] == []

    # Stage 2 crowns Under 230.5 (incl. OT)
    capsys.readouterr()
    stage2.run_stage2_totals(totals_side="both")
    out = capsys.readouterr().out
    assert "CROWNED #1" in out and "MATCH TOTAL UNDER" in out
    assert "Under 230.5 (incl. OT)" in out


def test_fmt_inj_sorts_by_ppg_desc_and_handles_extra_and_empty():
    # Alphabetical ESPN list with >3 entries: Paolo Banchero (24.5p) must appear first with (+1 more)
    out_raw = [
        {"name": "Izaiyah Nelson", "ppg": 0.0, "mpg": 4.0},
        {"name": "Jonathan Isaac", "ppg": 2.6, "mpg": 14.0},
        {"name": "Noah Penda", "ppg": 3.8, "mpg": 12.0},
        {"name": "Paolo Banchero", "ppg": 24.5, "mpg": 35.0},
    ]
    q_raw = [
        {"name": "Bench Wing", "ppg": 8.0, "mpg": 16.0},
        {"name": "Starter Guard", "ppg": 8.0, "mpg": 28.0},
    ]
    out_snapshot = list(out_raw)
    q_snapshot = list(q_raw)

    formatted = stage1.fmt_inj(out_raw, q_raw)
    assert formatted == (
        "OUT: Paolo Banchero (24.5p), Noah Penda (3.8p), Jonathan Isaac (2.6p) (+1 more) | "
        "Q: Starter Guard (8.0p), Bench Wing (8.0p)"
    )
    # Input lists must not be mutated in place
    assert out_raw == out_snapshot
    assert q_raw == q_snapshot

    # Empty / None lists and malformed/NaN numeric values never raise
    assert stage1.fmt_inj([], []) == "OUT: None | Q: None"
    assert stage1.fmt_inj(None, None) == "OUT: None | Q: None"
    malformed = [
        {"name": "Bad NaN", "ppg": np.nan, "mpg": None},
        {"name": "Bad Str", "ppg": "N/A", "mpg": "x"},
        {"name": "Valid Scorer", "ppg": 15.2, "mpg": 29.0},
    ]
    res_mal = stage1.fmt_inj(malformed, [])
    assert res_mal.startswith("OUT: Valid Scorer (15.2p), ")
    assert res_mal.endswith(" | Q: None")

