"""Stage 2 Deep-Dive Audit Engine.

Dual-Mode Quantitative Verification:
- Default (`--mode totals`): Evaluates all Stage 1 qualified Totals matchups to
  crown the TOP 2 lowest-variance Match Total Overs/Unders (incl. OT) priced strictly in [1.45, 1.55],
  enforcing at most 1 ticket per game (optional `--totals-side both|over|under`).
- Legacy (`--mode sides`): Evaluates all qualified Favorite matchups from Stage 1
  to select the SINGLE best 2-Way Winner or Point Spread play priced in [1.45, 1.61].
"""

import sys
import json
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm
from nba_toolkit import NBAClient, current_season, previous_season
from pipeline_common import (  # noqa: F401
    ODDS_MAX,
    ODDS_MAX_TOTALS,
    ODDS_MIN,
    ODDS_MIN_TOTALS,
    PRIOR_DECAY_GAMES,
    SIGMA_MARGIN,
    SIGMA_TOTAL,
    _compute_unbaked_active_share,
    _filter_team_injuries,
    _meta_float,
    _meta_int,
    aggregate_cdn_odds_for_game,
    build_player_stats_lookup,
    build_team_last_game_dates,
    build_team_schedule_dates,
    build_team_top_players,
    calibrate_margin_sigma_and_mu,
    calibrate_total_sigma_and_mu,
    calibrate_under_sigma,
    classify_total_trend,
    compute_active_share_injury_delta,
    compute_bilateral_injury_total_deduction,
    compute_prior_weight,
    compute_recent_weight,
    compute_rest_from_dates,
    compute_rest_total_adj,
    compute_sides_rest_adj,
    compute_team_quality_map,
    evaluate_sides_safety_gates,
    evaluate_totals_safety_gates,
    infer_favorite_from_spread,
    normalize_player_name,
    parse_injuries_for_team,
    resolve_fc_side_opening_fallback,
    safe_set_index,
    select_fc_main_spread_row,
    select_fc_main_total_row,
)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def load_candidate_games(nba, cli_game_ids=None):
    """Load all Stage 1 qualified sides candidates from audit_intermediate.json (or CLI args)."""
    meta_map = {}
    try:
        with open("audit_intermediate.json", "r", encoding="utf-8") as f:
            matchups = json.load(f)
        for m in matchups:
            meta_map[m["game_id"]] = m
    except Exception:
        matchups = []

    if cli_game_ids and len(cli_game_ids) >= 1:
        return list(cli_game_ids), meta_map

    if matchups:
        qualified = []
        for m in matchups:
            # Single source of truth from Stage 1 if present
            if "is_disqualified" in m:
                if m.get("is_disqualified", False):
                    continue
                p_home_d = _meta_float(m, "p_home_devig", 0.5)
            else:
                p_home_d = _meta_float(m, "p_home_devig", 0.5)
                fav_is_home = p_home_d >= 0.5
                fav_q = m.get("h_top_q") if fav_is_home else m.get("a_top_q")
                fav_out = m.get("h_top_out") if fav_is_home else m.get("a_top_out")
                fav_trend = m.get("h_trend", "flat") if fav_is_home else m.get("a_trend", "flat")
                fav_b2b = bool(m.get("h_b2b", False) if fav_is_home else m.get("a_b2b", False))
                fav_3in4 = bool(m.get("h_3in4", False) if fav_is_home else m.get("a_3in4", False))
                dog_rest = _meta_int(m, "a_rest" if fav_is_home else "h_rest", 1)
                dog_tri = m.get("away_tri" if fav_is_home else "home_tri", "OPP")
                fav_open = _meta_float(m, "avg_ho_open" if fav_is_home else "avg_ao_open", np.nan)
                fav_cdn_curr = _meta_float(m, "cdn_ho_curr" if fav_is_home else "cdn_ao_curr", np.nan)
                fav_spread = _meta_float(m, "avg_h_spread" if fav_is_home else "avg_a_spread", np.nan)
                fav_open_spread = _meta_float(m, "avg_h_open_spread" if fav_is_home else "avg_a_open_spread", np.nan)
                fav_cdn_spread_curr = _meta_float(m, "cdn_h_spread_curr" if fav_is_home else "cdn_a_spread_curr", fav_spread)
                has_side_in_window = bool(m.get("has_side_in_window", True))

                if evaluate_sides_safety_gates(
                    fav_is_road=not fav_is_home,
                    fav_b2b=fav_b2b,
                    fav_3in4=fav_3in4,
                    dog_rest=dog_rest,
                    dog_tri=dog_tri,
                    fav_top_q=fav_q,
                    fav_top_out=fav_out,
                    fav_trend=fav_trend,
                    fav_open=fav_open,
                    fav_cdn_curr=fav_cdn_curr,
                    fav_spread=fav_spread,
                    fav_open_spread=fav_open_spread,
                    has_side_in_window=has_side_in_window,
                    fav_cdn_spread_curr=fav_cdn_spread_curr,
                ):
                    continue

            p_away_d = _meta_float(m, "p_away_devig", 1.0 - p_home_d)
            eff_h = _meta_float(m, "eff_net_diff_h", 0.0)
            fav_devig = p_home_d if p_home_d >= 0.5 else p_away_d
            eff_net_adv = eff_h if p_home_d >= 0.5 else -eff_h
            buf = _meta_float(m, "sides_stage1_buffer", eff_net_adv)
            edge = _meta_float(m, "sides_stage1_edge", 0.0)
            qualified.append(((buf, edge, fav_devig), m["game_id"]))

        qualified.sort(key=lambda x: x[0], reverse=True)
        return [x[1] for x in qualified], meta_map

    # Fallback only when audit_intermediate.json is missing or empty
    odds_df = nba.live_odds()
    gids = list(odds_df["gameId"].unique()) if not odds_df.empty else []
    return gids, meta_map


def audit_matchup_odds(fc_df, cdn_odds_df, game_id, meta_entry=None, sched_row=None):
    """Audit exact Football.com 2-Way Winner, Main Handicap, and ALL Favorite Alternate Handicaps in [1.45, 1.61].

    Uses Football.com primarily for displayed odds, spreads, devigged win/cover %, and EV.
    Uses cdn.nba.com (via identical per-book dedup and median spreads) as opening movement anchor.
    """
    meta_entry = meta_entry or {}
    g_cdn = cdn_odds_df[cdn_odds_df["gameId"] == game_id].copy() if (cdn_odds_df is not None and not cdn_odds_df.empty) else pd.DataFrame()

    # Resolve away_tri, home_tri, and timestamp_utc from schedule or meta_entry
    away_tri = meta_entry.get("away_tri", "")
    home_tri = meta_entry.get("home_tri", "")
    game_ts_utc = None
    if sched_row is not None:
        m_str = sched_row["matchup"] if not isinstance(sched_row, pd.DataFrame) else sched_row["matchup"].iloc[0]
        if " @ " in str(m_str):
            away_tri, home_tri = str(m_str).split(" @ ")
        ts_val = sched_row["timestamp_utc"] if not isinstance(sched_row, pd.DataFrame) else sched_row["timestamp_utc"].iloc[0]
        if pd.notna(ts_val):
            game_ts_utc = pd.to_datetime(ts_val, utc=True)
    if game_ts_utc is None and meta_entry.get("timestamp_utc"):
        parsed_ts = pd.to_datetime(meta_entry.get("timestamp_utc"), errors="coerce", utc=True)
        if pd.notna(parsed_ts):
            game_ts_utc = parsed_ts

    # 1. Prioritize live Football.com lines (fc_df) first, fallback to cached meta_entry['fc_lines']
    g_fc = pd.DataFrame()
    if fc_df is not None and not fc_df.empty and home_tri and away_tri:
        sub_fc = fc_df[(fc_df["home_tri"] == home_tri) & (fc_df["away_tri"] == away_tri)].copy()
        if not sub_fc.empty and game_ts_utc is not None and "start_time_utc" in sub_fc.columns:
            dt_diff = (pd.to_datetime(sub_fc["start_time_utc"], utc=True) - game_ts_utc).abs().dt.total_seconds()
            g_fc = sub_fc[dt_diff < 43200].copy()
        else:
            g_fc = sub_fc
    if g_fc.empty and meta_entry.get("fc_lines"):
        g_fc = pd.DataFrame(meta_entry["fc_lines"])

    if g_fc.empty and g_cdn.empty:
        return None

    # Shared CDN aggregation (Novibet/multi-feed deduplicated once per book; median for spreads)
    cdn_agg = aggregate_cdn_odds_for_game(g_cdn, power_devig_fn=NBAClient._power_devig)
    fc_open_fb = resolve_fc_side_opening_fallback(g_fc)

    if not g_cdn.empty:
        home_tid = int(g_cdn["homeTeamId"].iloc[0])
        away_tid = int(g_cdn["awayTeamId"].iloc[0])
    else:
        fc_home_tid = int(g_fc["home_tid"].iloc[0]) if not g_fc.empty and "home_tid" in g_fc.columns and pd.notna(g_fc["home_tid"].iloc[0]) else 0
        fc_away_tid = int(g_fc["away_tid"].iloc[0]) if not g_fc.empty and "away_tid" in g_fc.columns and pd.notna(g_fc["away_tid"].iloc[0]) else 0
        home_tid = _meta_int(meta_entry, "home_tid", _meta_int(meta_entry, "home_id", fc_home_tid))
        away_tid = _meta_int(meta_entry, "away_tid", _meta_int(meta_entry, "away_id", fc_away_tid))

    def _resolve_meta_or_cdn_2way(fc_sp_df: pd.DataFrame | None = None):
        raw_p_home = meta_entry.get("p_home_devig")
        if raw_p_home is not None and pd.notna(raw_p_home):
            p_h = _meta_float(meta_entry, "p_home_devig", 0.5)
            side = "home" if p_h >= 0.5 else "away"
            od_k = "avg_ho" if side == "home" else "avg_ao"
            pr_k = "p_home_devig" if side == "home" else "p_away_devig"
            if meta_entry.get(od_k) is not None and pd.notna(meta_entry.get(od_k)):
                return side, _meta_float(meta_entry, od_k, 1.55), _meta_float(meta_entry, pr_k, 0.60), "Stage 1 Meta", False
        if cdn_agg["home_probs_cdn"]:
            p_h_d = float(np.mean(cdn_agg["home_probs_cdn"]))
            p_a_d = float(np.mean(cdn_agg["away_probs_cdn"]))
            ho_v = float(cdn_agg["cdn_ho_curr"])
            ao_v = float(cdn_agg["cdn_ao_curr"])
            side = "home" if ho_v <= ao_v else "away"
            return side, (ho_v if side == "home" else ao_v), (p_h_d if side == "home" else p_a_d), "NBA CDN", False
        # Missing-2way fallback: infer favorite sign from main Handicap spread before defaulting to HOME
        if fc_sp_df is not None and not fc_sp_df.empty:
            main_row_df = select_fc_main_spread_row(fc_sp_df)
            if not main_row_df.empty and pd.notna(main_row_df.iloc[0].get("home_spread")):
                h_sp = float(main_row_df.iloc[0]["home_spread"])
                if h_sp != 0.0:
                    p_h_inf, p_a_inf = infer_favorite_from_spread(h_sp)
                    side = "home" if p_h_inf >= 0.5 else "away"
                    return side, 1.55, (p_h_inf if side == "home" else p_a_inf), "Synthetic Fallback", True
        return "home", 1.55, 0.60, "Synthetic Fallback", True

    def _resolve_meta_or_cdn_spread(fav_side_val: str):
        sp_key = "avg_h_spread" if fav_side_val == "home" else "avg_a_spread"
        sp_devig_key = "fc_h_sp_devig" if fav_side_val == "home" else "fc_a_sp_devig"
        raw_sp = meta_entry.get(sp_key)
        if raw_sp is not None and pd.notna(raw_sp):
            return float(raw_sp), _meta_float(meta_entry, sp_devig_key, 0.50), "Stage 1 Meta", False
        cdn_sp_val = cdn_agg["cdn_h_spread_curr"] if fav_side_val == "home" else cdn_agg["cdn_a_spread_curr"]
        if pd.notna(cdn_sp_val):
            return float(cdn_sp_val), 0.50, "NBA CDN", False
        return -4.5, 0.50, "Synthetic Fallback", True

    # Determine favorite side and exact Football.com 2-Way & Main Spread lines
    if not g_fc.empty and "market" in g_fc.columns:
        fc_tw = g_fc[g_fc["market"] == "2way"].copy()
        fc_sp = g_fc[g_fc["market"] == "spread"].copy()

        if not fc_tw.empty:
            ho = float(fc_tw.iloc[0]["home_odds"])
            ao = float(fc_tw.iloc[0]["away_odds"])
            fav_side = "home" if ho <= ao else "away"
            avg_ml_odds = ho if fav_side == "home" else ao
            devig_2way_p = float(fc_tw.iloc[0]["home_prob_devig" if fav_side == "home" else "away_prob_devig"])
            ml_source, used_synthetic_ml = "Football.com", False
        else:
            fav_side, avg_ml_odds, devig_2way_p, ml_source, used_synthetic_ml = _resolve_meta_or_cdn_2way(fc_sp)

        fav_sp_col = "home_spread" if fav_side == "home" else "away_spread"
        fav_od_col = "home_odds" if fav_side == "home" else "away_odds"
        fav_pr_col = "home_prob_devig" if fav_side == "home" else "away_prob_devig"

        fav_sp_main = select_fc_main_spread_row(fc_sp)
        if not fav_sp_main.empty and pd.notna(fav_sp_main.iloc[0].get(fav_sp_col)):
            fav_avg_spread = float(fav_sp_main.iloc[0][fav_sp_col])
            raw_sp_p = fav_sp_main.iloc[0].get(fav_pr_col)
            devig_spread_p = float(raw_sp_p) if pd.notna(raw_sp_p) else 0.50
            sp_source, used_synthetic_sp = "Football.com", False
        else:
            fav_avg_spread, devig_spread_p, sp_source, used_synthetic_sp = _resolve_meta_or_cdn_spread(fav_side)
    else:
        fav_side, avg_ml_odds, devig_2way_p, ml_source, used_synthetic_ml = _resolve_meta_or_cdn_2way()
        fav_avg_spread, devig_spread_p, sp_source, used_synthetic_sp = _resolve_meta_or_cdn_spread(fav_side)

    # Same-book Opening vs Current line movement tracking (CDN first; FC meta snapshot only when CDN lacks odds)
    cdn_ml_curr_val = cdn_agg["cdn_ho_curr"] if fav_side == "home" else cdn_agg["cdn_ao_curr"]
    cdn_ml_open_val = cdn_agg["avg_ho_open"] if fav_side == "home" else cdn_agg["avg_ao_open"]
    fc_ml_open_val = fc_open_fb["fc_open_ho"] if fav_side == "home" else fc_open_fb["fc_open_ao"]
    if pd.notna(cdn_ml_curr_val):
        cdn_ml_curr = float(cdn_ml_curr_val)
        avg_ml_open = float(cdn_ml_open_val) if pd.notna(cdn_ml_open_val) else cdn_ml_curr
        ml_move_curr, ml_move_open = cdn_ml_curr, avg_ml_open
    else:
        cdn_ml_curr = _meta_float(meta_entry, "cdn_ho_curr" if fav_side == "home" else "cdn_ao_curr", avg_ml_odds)
        meta_ml_open = _meta_float(meta_entry, "avg_ho_open" if fav_side == "home" else "avg_ao_open", np.nan)
        avg_ml_open = float(meta_ml_open) if pd.notna(meta_ml_open) else (float(fc_ml_open_val) if pd.notna(fc_ml_open_val) else avg_ml_odds)
        ml_move_curr, ml_move_open = avg_ml_odds, avg_ml_open

    cdn_sp_curr_val = cdn_agg["cdn_h_spread_curr"] if fav_side == "home" else cdn_agg["cdn_a_spread_curr"]
    cdn_sp_open_val = cdn_agg["avg_h_open_spread"] if fav_side == "home" else cdn_agg["avg_a_open_spread"]
    fc_sp_open_val = fc_open_fb["fc_open_h_spread"] if fav_side == "home" else fc_open_fb["fc_open_a_spread"]
    if pd.notna(cdn_sp_curr_val):
        cdn_sp_curr = float(cdn_sp_curr_val)
        fav_open_spread = float(cdn_sp_open_val) if pd.notna(cdn_sp_open_val) else cdn_sp_curr
        sp_move_curr, sp_move_open = cdn_sp_curr, fav_open_spread
    else:
        cdn_sp_curr = _meta_float(meta_entry, "cdn_h_spread_curr" if fav_side == "home" else "cdn_a_spread_curr", fav_avg_spread)
        meta_sp_open = _meta_float(meta_entry, "avg_h_open_spread" if fav_side == "home" else "avg_a_open_spread", np.nan)
        fav_open_spread = float(meta_sp_open) if pd.notna(meta_sp_open) else (float(fc_sp_open_val) if pd.notna(fc_sp_open_val) else fav_avg_spread)
        sp_move_curr, sp_move_open = fav_avg_spread, fav_open_spread

    ml_trend_dir = "down" if ml_move_curr < ml_move_open - 0.02 else ("up" if ml_move_curr > ml_move_open + 0.02 else "flat")
    sp_trend_dir = "down" if sp_move_curr < sp_move_open - 0.25 else ("up" if sp_move_curr > sp_move_open + 0.25 else "flat")

    # Calibrate the game's market margin distribution (mu_mkt, sigma_mkt)
    sigma_mkt, mu_mkt = calibrate_margin_sigma_and_mu(fav_avg_spread, devig_2way_p, devig_spread_p)

    qual_tickets = []
    all_fav_2way = []
    all_fav_spread = []
    alt_spreads_in_window = []

    if not g_fc.empty and "market" in g_fc.columns:
        fav_sp_col = "home_spread" if fav_side == "home" else "away_spread"
        fav_od_col = "home_odds" if fav_side == "home" else "away_odds"
        fav_pr_col = "home_prob_devig" if fav_side == "home" else "away_prob_devig"

        # 1. Exact Football.com 2-Way Winner (incl. OT) for Favorite
        fav_tw_rows = g_fc[g_fc["market"] == "2way"]
        for _, r in fav_tw_rows.iterrows():
            od = float(r[fav_od_col])
            bk_devig = float(r[fav_pr_col]) if pd.notna(r[fav_pr_col]) else devig_2way_p
            entry = {
                "market": "Winner (incl. OT)",
                "market_code": "2way",
                "book": "Football.com",
                "spread_num": 0.0,
                "open_spread_num": 0.0,
                "odds_num": od,
                "open_odds_num": avg_ml_open,
                "odds_trend": ml_trend_dir,
                "mkt_devig_p": bk_devig,
                "sigma_mkt": sigma_mkt,
            }
            all_fav_2way.append(entry)
            if ODDS_MIN <= od <= ODDS_MAX:
                qual_tickets.append(entry)

        # 2. Exact Football.com Handicap (incl. OT) — All Favorite Spreads (Main + Alternate)
        fav_sp_rows = g_fc[g_fc["market"] == "spread"].copy()
        if not fav_sp_rows.empty:
            fav_sp_rows[fav_sp_col] = pd.to_numeric(fav_sp_rows[fav_sp_col], errors="coerce")
            fav_sp_rows[fav_od_col] = pd.to_numeric(fav_sp_rows[fav_od_col], errors="coerce")
            fav_sp_rows = fav_sp_rows.dropna(subset=[fav_sp_col, fav_od_col]).sort_values(fav_od_col, ascending=True)
        for _, r in fav_sp_rows.iterrows():
            od = float(r[fav_od_col])
            sp_val = float(r[fav_sp_col])
            is_main = abs(sp_val - fav_avg_spread) < 0.05 if not used_synthetic_sp else bool(r.get("is_main_line", False))
            bk_devig = float(r[fav_pr_col]) if pd.notna(r[fav_pr_col]) else float(norm.cdf((mu_mkt + sp_val) / sigma_mkt))
            mkt_label = f"Handicap {sp_val:+.1f} (Main)" if is_main else f"Handicap {sp_val:+.1f}"
            entry = {
                "market": mkt_label,
                "market_code": "spread" if is_main else "alt_spread",
                "book": "Football.com",
                "spread_num": sp_val,
                "open_spread_num": fav_open_spread if is_main else sp_val,
                "odds_num": od,
                "open_odds_num": od,
                "odds_trend": sp_trend_dir,
                "mkt_devig_p": bk_devig,
                "sigma_mkt": sigma_mkt,
                "is_main": is_main,
            }
            if is_main or (1.38 <= od <= 1.68):
                all_fav_spread.append(entry)
            if ODDS_MIN <= od <= ODDS_MAX:
                qual_tickets.append(entry)
                if not is_main:
                    alt_spreads_in_window.append(entry)

    # Non-synthetic fallback ticket creation when g_fc is absent but real CDN/Meta lines are in [1.45, 1.61]
    if not all_fav_2way and not used_synthetic_ml and pd.notna(avg_ml_odds) and float(avg_ml_odds) > 1.0:
        fb_entry = {
            "market": "Winner (incl. OT)",
            "market_code": "2way",
            "book": ml_source,
            "spread_num": 0.0,
            "open_spread_num": 0.0,
            "odds_num": float(avg_ml_odds),
            "open_odds_num": avg_ml_open,
            "odds_trend": ml_trend_dir,
            "mkt_devig_p": devig_2way_p,
            "sigma_mkt": sigma_mkt,
        }
        all_fav_2way.append(fb_entry)
        if ODDS_MIN <= float(avg_ml_odds) <= ODDS_MAX:
            qual_tickets.append(fb_entry)

    # Line movement descriptions
    ml_tag = "SYNTHETIC FALLBACK | Est" if used_synthetic_ml else ("FC" if ml_source == "Football.com" else ml_source)
    if ml_trend_dir == "down":
        ml_trend = f"STEAM (CDN Open {ml_move_open:.3f} -> {ml_move_curr:.3f} | {ml_tag}: {avg_ml_odds:.2f})"
    elif ml_trend_dir == "up":
        ml_trend = f"FADE (CDN Open {ml_move_open:.3f} -> {ml_move_curr:.3f} | {ml_tag}: {avg_ml_odds:.2f})"
    else:
        ml_trend = f"STABLE (CDN Open {ml_move_open:.3f} | {ml_tag}: {avg_ml_odds:.2f})"

    sp_tag = "SYNTHETIC FALLBACK | Est" if used_synthetic_sp else ("FC Main" if sp_source == "Football.com" else sp_source)
    if sp_trend_dir == "down":
        sp_trend = f"STEAM (CDN Open {sp_move_open:+.1f} -> {sp_move_curr:+.1f} | {sp_tag}: {fav_avg_spread:+.1f})"
    elif sp_trend_dir == "up":
        sp_trend = f"FADE (CDN Open {sp_move_open:+.1f} -> {sp_move_curr:+.1f} | {sp_tag}: {fav_avg_spread:+.1f})"
    else:
        sp_trend = f"STABLE (CDN Open {sp_move_open:+.1f} | {sp_tag}: {fav_avg_spread:+.1f})"

    return {
        "fav_side": fav_side,
        "home_tid": home_tid,
        "away_tid": away_tid,
        "ml_source": ml_source,
        "sp_source": sp_source,
        "has_synthetic_fallback": bool(used_synthetic_ml or used_synthetic_sp),
        "avg_ml_odds": avg_ml_odds,
        "avg_ml_open": avg_ml_open,
        "cdn_ml_curr": cdn_ml_curr,
        "ml_trend_dir": ml_trend_dir,
        "ml_trend": ml_trend,
        "devig_2way_p": devig_2way_p,
        "fav_avg_spread": fav_avg_spread,
        "fav_open_spread": fav_open_spread,
        "cdn_sp_curr": cdn_sp_curr,
        "sp_trend_dir": sp_trend_dir,
        "sp_trend": sp_trend,
        "devig_spread_p": devig_spread_p,
        "sigma_mkt": sigma_mkt,
        "mu_mkt_margin": mu_mkt,
        "all_fav_2way": all_fav_2way,
        "all_fav_spread": all_fav_spread,
        "alt_spreads_in_window": alt_spreads_in_window,
        "qual_tickets": qual_tickets,
    }


def blend_four_factors(ff_curr, ff_prev, sc_curr, sc_prev, tid):
    """Compute sample-size blended Four Factors and 3PT/Paint scoring profile with GP=0 prior fallback."""
    has_ff_c = ff_curr is not None and not ff_curr.empty and tid in ff_curr.index
    has_ff_p = ff_prev is not None and not ff_prev.empty and tid in ff_prev.index
    if not has_ff_c and not has_ff_p:
        return {}
    c = ff_curr.loc[tid] if has_ff_c else ff_prev.loc[tid]
    p = ff_prev.loc[tid] if has_ff_p else c
    gp = int(c["GP"]) if has_ff_c else 0
    w_prior = compute_prior_weight(gp)
    w_curr = 1.0 - w_prior

    def b(col, df_c, df_p):
        return float(w_curr * float(df_c[col]) + w_prior * float(df_p[col]))

    has_sc_c = sc_curr is not None and not sc_curr.empty and tid in sc_curr.index
    has_sc_p = sc_prev is not None and not sc_prev.empty and tid in sc_prev.index
    sc_c = sc_curr.loc[tid] if has_sc_c else (sc_prev.loc[tid] if has_sc_p else None)
    sc_p = sc_prev.loc[tid] if has_sc_p else sc_c
    pct_pts_3pt = b("PCT_PTS_3PT", sc_c, sc_p) if sc_c is not None else 0.35
    pct_pts_paint = b("PCT_PTS_PAINT", sc_c, sc_p) if sc_c is not None else 0.42
    pct_pts_ft = b("PCT_PTS_FT", sc_c, sc_p) if sc_c is not None else 0.16
    pct_pts_fb = b("PCT_PTS_FB", sc_c, sc_p) if sc_c is not None else 0.12

    efg = b("EFG_PCT", c, p)
    tov = b("TM_TOV_PCT", c, p)
    oreb = b("OREB_PCT", c, p)
    fta = b("FTA_RATE", c, p)
    opp_efg = b("OPP_EFG_PCT", c, p)
    opp_tov = b("OPP_TOV_PCT", c, p)
    opp_oreb = b("OPP_OREB_PCT", c, p)
    opp_fta = b("OPP_FTA_RATE", c, p)

    # Dean Oliver Four Factors composite possession advantage (Offense vs Defense)
    possession_margin = (
        0.40 * (efg - opp_efg)
        + 0.25 * (opp_tov - tov)
        + 0.20 * (oreb - opp_oreb)
        + 0.15 * (fta - opp_fta)
    )

    return {
        "gp": gp,
        "team_name": c["TEAM_NAME"],
        "efg": efg,
        "tov": tov,
        "oreb": oreb,
        "fta": fta,
        "opp_efg": opp_efg,
        "opp_tov": opp_tov,
        "opp_oreb": opp_oreb,
        "opp_fta": opp_fta,
        "pct_pts_3pt": pct_pts_3pt,
        "pct_pts_paint": pct_pts_paint,
        "pct_pts_ft": pct_pts_ft,
        "pct_pts_fb": pct_pts_fb,
        "possession_margin": possession_margin,
    }


def evaluate_ticket(ticket, anchored_fair_margin, market_implied_margin, devig_2way_p):
    """Compute grounded win/cover probability, cover equity vs market, buffer, and EV for a 2way or spread ticket."""
    odds_val = ticket["odds_num"]
    be_prob = 1.0 / odds_val
    mkt_p = float(ticket["mkt_devig_p"])
    sigma_use = float(ticket.get("sigma_mkt", SIGMA_MARGIN))

    if ticket["market_code"] == "2way":
        buffer_pts = anchored_fair_margin
        base_p = devig_2way_p
    else:
        spread_line = ticket["spread_num"]
        buffer_pts = anchored_fair_margin + spread_line
        base_p = mkt_p

    base_z = float(norm.ppf(np.clip(base_p, 0.01, 0.99)))
    residual_z = (anchored_fair_margin - market_implied_margin) / sigma_use
    model_p = float(norm.cdf(base_z + residual_z))

    cover_equity_pct = (model_p - mkt_p) * 100.0
    ev_pct = (model_p * odds_val - 1.0) * 100.0
    return {
        **ticket,
        "buffer_pts": buffer_pts,
        "be_prob": be_prob,
        "model_p": model_p,
        "cover_equity_pct": cover_equity_pct,
        "ev_pct": ev_pct,
    }


def load_candidate_games_totals(nba, cli_game_ids=None, totals_side="both"):
    """Load all Stage 1 qualified Totals candidates (Overs and/or Unders) from audit_intermediate.json (or CLI args)."""
    side_mode = str(totals_side or "both").strip().lower()
    meta_map = {}
    try:
        with open("audit_intermediate.json", "r", encoding="utf-8") as f:
            matchups = json.load(f)
        for m in matchups:
            meta_map[m["game_id"]] = m
    except Exception:
        matchups = []

    if cli_game_ids and len(cli_game_ids) >= 1:
        return list(cli_game_ids), meta_map

    if matchups:
        qualified = []
        for m in matchups:
            if "is_disqualified_totals_over" in m or "is_disqualified_totals_under" in m:
                dq_over = bool(m.get("is_disqualified_totals_over", m.get("is_disqualified_totals", False)))
                dq_under = bool(m.get("is_disqualified_totals_under", True))
            elif "is_disqualified_totals" in m:
                # Backward-compatible legacy snapshot without side-specific flags
                dq_over = bool(m.get("is_disqualified_totals", False))
                dq_under = True
            else:
                common_kwargs = dict(
                    home_tri=m.get("home_tri", "HOME"),
                    away_tri=m.get("away_tri", "AWAY"),
                    h_3in4=bool(m.get("h_3in4", False)),
                    a_3in4=bool(m.get("a_3in4", False)),
                    h_rest=_meta_int(m, "h_rest", 1),
                    a_rest=_meta_int(m, "a_rest", 1),
                    main_h_spread=_meta_float(m, "avg_h_spread", 0.0),
                    total_trend=m.get("total_trend", "flat"),
                    open_total=_meta_float(m, "open_total", np.nan),
                    open_over_odds=_meta_float(m, "open_over_odds", np.nan),
                    main_total=_meta_float(m, "main_total", np.nan),
                    main_over_odds=_meta_float(m, "main_over_odds", np.nan),
                    open_under_odds=_meta_float(m, "open_under_odds", np.nan),
                    main_under_odds=_meta_float(m, "main_under_odds", np.nan),
                )
                dq_over = bool(
                    evaluate_totals_safety_gates(
                        **common_kwargs,
                        has_over_in_window=bool(m.get("has_over_in_window", True)),
                        side="over",
                    )
                )
                dq_under = bool(
                    evaluate_totals_safety_gates(
                        **common_kwargs,
                        has_under_in_window=bool(m.get("has_under_in_window", False)),
                        side="under",
                    )
                )

            allow_over = side_mode in ("both", "over") and not dq_over
            allow_under = side_mode in ("both", "under") and not dq_under
            if not (allow_over or allow_under):
                continue

            side_cands = []
            if allow_over:
                side_cands.append((_meta_float(m, "totals_stage1_buffer", 0.0), _meta_float(m, "totals_stage1_edge", 0.0)))
            if allow_under:
                side_cands.append((
                    _meta_float(m, "totals_under_stage1_buffer", 0.0),
                    _meta_float(m, "totals_under_stage1_edge", 0.0),
                ))
            buf, edge = max(side_cands)
            raw_sp = m.get("avg_h_spread")
            abs_sp = abs(float(raw_sp)) if raw_sp is not None and pd.notna(raw_sp) else 99.0
            qualified.append(((buf, edge, -abs_sp), m["game_id"]))

        qualified.sort(key=lambda x: x[0], reverse=True)
        return [x[1] for x in qualified], meta_map

    odds_df = nba.live_odds()
    gids = list(odds_df["gameId"].unique()) if not odds_df.empty else []
    return gids, meta_map


def audit_matchup_totals_odds(fc_df, game_id, meta_entry=None, sched_row=None):
    """Audit Football.com Main Total & Alternate Over/Under (incl. OT) lines in [1.45, 1.55] and calibrate side sigmas."""
    meta_entry = meta_entry or {}
    away_tri = meta_entry.get("away_tri", "")
    home_tri = meta_entry.get("home_tri", "")
    game_ts_utc = None
    if sched_row is not None:
        m_str = sched_row["matchup"] if not isinstance(sched_row, pd.DataFrame) else sched_row["matchup"].iloc[0]
        if " @ " in str(m_str):
            away_tri, home_tri = str(m_str).split(" @ ")
        ts_val = sched_row["timestamp_utc"] if not isinstance(sched_row, pd.DataFrame) else sched_row["timestamp_utc"].iloc[0]
        if pd.notna(ts_val):
            game_ts_utc = pd.to_datetime(ts_val, utc=True)
    if game_ts_utc is None and meta_entry.get("timestamp_utc"):
        parsed_ts = pd.to_datetime(meta_entry.get("timestamp_utc"), errors="coerce", utc=True)
        if pd.notna(parsed_ts):
            game_ts_utc = parsed_ts

    g_fc = pd.DataFrame()
    if fc_df is not None and not fc_df.empty and home_tri and away_tri:
        sub_fc = fc_df[(fc_df["home_tri"] == home_tri) & (fc_df["away_tri"] == away_tri)].copy()
        if not sub_fc.empty and game_ts_utc is not None and "start_time_utc" in sub_fc.columns:
            dt_diff = (pd.to_datetime(sub_fc["start_time_utc"], utc=True) - game_ts_utc).abs().dt.total_seconds()
            g_fc = sub_fc[dt_diff < 43200].copy()
        else:
            g_fc = sub_fc
    if g_fc.empty and meta_entry.get("fc_lines"):
        g_fc = pd.DataFrame(meta_entry["fc_lines"])

    if g_fc.empty or "market" not in g_fc.columns:
        return None

    fc_tot = g_fc[g_fc["market"] == "total"].copy()
    if fc_tot.empty:
        return None

    fc_tot["total_line"] = pd.to_numeric(fc_tot["total_line"], errors="coerce")
    fc_tot["over_odds"] = pd.to_numeric(fc_tot["over_odds"], errors="coerce")
    fc_tot["under_odds"] = pd.to_numeric(fc_tot["under_odds"], errors="coerce")
    if "over_prob_devig" in fc_tot.columns:
        fc_tot["over_prob_devig"] = pd.to_numeric(fc_tot["over_prob_devig"], errors="coerce")
    else:
        fc_tot["over_prob_devig"] = np.nan
    missing_p = fc_tot["over_prob_devig"].isna() & (fc_tot["over_odds"] > 1.0) & (fc_tot["under_odds"] > 1.0)
    if missing_p.any():
        fc_tot.loc[missing_p, "over_prob_devig"] = [
            NBAClient._power_devig(float(oo), float(uo))[0]
            for oo, uo in zip(fc_tot.loc[missing_p, "over_odds"], fc_tot.loc[missing_p, "under_odds"])
        ]
    if "under_prob_devig" in fc_tot.columns:
        fc_tot["under_prob_devig"] = pd.to_numeric(fc_tot["under_prob_devig"], errors="coerce")
    else:
        fc_tot["under_prob_devig"] = np.nan
    missing_un_p = fc_tot["under_prob_devig"].isna() & fc_tot["over_prob_devig"].notna()
    if missing_un_p.any():
        fc_tot.loc[missing_un_p, "under_prob_devig"] = 1.0 - fc_tot.loc[missing_un_p, "over_prob_devig"]
    fc_tot = fc_tot.dropna(subset=["total_line", "over_odds", "under_odds"]).sort_values("total_line", ascending=True)
    if fc_tot.empty:
        return None

    home_tid = _meta_int(meta_entry, "home_tid", int(fc_tot.iloc[0].get("home_tid", 0)) if "home_tid" in fc_tot.columns and pd.notna(fc_tot.iloc[0].get("home_tid")) else 0)
    away_tid = _meta_int(meta_entry, "away_tid", int(fc_tot.iloc[0].get("away_tid", 0)) if "away_tid" in fc_tot.columns and pd.notna(fc_tot.iloc[0].get("away_tid")) else 0)

    # Main Spread via unified selector
    fc_sp = g_fc[g_fc["market"] == "spread"]
    fc_sp_main = select_fc_main_spread_row(fc_sp)
    if not fc_sp_main.empty and pd.notna(fc_sp_main.iloc[0].get("home_spread")):
        main_home_spread = float(fc_sp_main.iloc[0]["home_spread"])
    else:
        main_home_spread = _meta_float(meta_entry, "avg_h_spread", 0.0)

    # Identify true 50/50 Main Total line via unified selector
    fc_tot_main = select_fc_main_total_row(fc_tot)
    main_row = fc_tot_main.iloc[0]
    main_total = float(main_row["total_line"])
    open_tot_val = main_row.get("open_total_line", main_total)
    open_total = float(open_tot_val) if pd.notna(open_tot_val) and float(open_tot_val) > 0 else _meta_float(meta_entry, "open_total", main_total)
    main_over_odds = float(main_row["over_odds"])
    main_under_odds = float(main_row["under_odds"])
    open_ov_val = main_row.get("open_over_odds", main_over_odds)
    open_over_odds = float(open_ov_val) if pd.notna(open_ov_val) and float(open_ov_val) > 0 else _meta_float(meta_entry, "open_over_odds", main_over_odds)
    open_un_val = main_row.get("open_under_odds", main_under_odds)
    open_under_odds = float(open_un_val) if pd.notna(open_un_val) and float(open_un_val) > 0 else _meta_float(meta_entry, "open_under_odds", main_under_odds)
    raw_main_ov_p = main_row.get("over_prob_devig")
    if pd.notna(raw_main_ov_p):
        main_over_devig = float(raw_main_ov_p)
    else:
        main_over_devig = NBAClient._power_devig(main_over_odds, main_under_odds)[0]
    raw_main_un_p = main_row.get("under_prob_devig")
    if pd.notna(raw_main_un_p):
        main_under_devig = float(raw_main_un_p)
    else:
        main_under_devig = 1.0 - main_over_devig

    # Calibrate side-specific implied market total SD (sigma_over vs sigma_under) and juice-adjusted mu_mkt_total
    sigma_mkt, mu_mkt_total = calibrate_total_sigma_and_mu(fc_tot, main_total, main_over_devig)
    sigma_mkt_under = calibrate_under_sigma(fc_tot, main_total, main_under_devig)

    trend_dir = classify_total_trend(main_total, open_total, main_over_odds, open_over_odds)
    if trend_dir == "up":
        trend_label = f"MOVE UP (Over Steam / Under Fade: Open {open_total:.1f} @ O:{open_over_odds:.2f}/U:{open_under_odds:.2f} -> {main_total:.1f} @ O:{main_over_odds:.2f}/U:{main_under_odds:.2f})"
    elif trend_dir == "down":
        trend_label = f"MOVE DOWN (Under Steam / Over Fade: Open {open_total:.1f} @ O:{open_over_odds:.2f}/U:{open_under_odds:.2f} -> {main_total:.1f} @ O:{main_over_odds:.2f}/U:{main_under_odds:.2f})"
    else:
        trend_label = f"STABLE (Open {open_total:.1f} @ O:{open_over_odds:.2f}/U:{open_under_odds:.2f} | Live {main_total:.1f} @ O:{main_over_odds:.2f}/U:{main_under_odds:.2f})"

    qual_over_tickets = []
    ladder_over_lines = []
    qual_under_tickets = []
    ladder_under_lines = []
    for _, r in fc_tot.iterrows():
        tl = float(r["total_line"])
        od = float(r["over_odds"])
        un_od = float(r["under_odds"])
        is_main = abs(tl - main_total) < 0.05
        p_ov = float(r["over_prob_devig"]) if pd.notna(r["over_prob_devig"]) else NBAClient._power_devig(od, un_od)[0]
        p_un = float(r["under_prob_devig"]) if pd.notna(r["under_prob_devig"]) else (1.0 - p_ov)

        over_entry = {
            "side": "over",
            "market": f"Over {tl:.1f} (Main)" if is_main else f"Over {tl:.1f}",
            "market_code": "total_main" if is_main else "alt_over",
            "book": "Football.com",
            "total_line": tl,
            "odds_num": od,
            "over_odds": od,
            "under_odds": un_od,
            "mkt_devig_p": p_ov,
            "sigma_mkt": sigma_mkt,
            "mu_mkt_total": mu_mkt_total,
            "is_main": is_main,
        }
        if is_main or (1.38 <= od <= 1.62):
            ladder_over_lines.append(over_entry)
        if ODDS_MIN_TOTALS <= od <= ODDS_MAX_TOTALS:
            qual_over_tickets.append(over_entry)

        under_entry = {
            "side": "under",
            "market": f"Under {tl:.1f} (Main)" if is_main else f"Under {tl:.1f}",
            "market_code": "total_main_under" if is_main else "alt_under",
            "book": "Football.com",
            "total_line": tl,
            "odds_num": un_od,
            "over_odds": od,
            "under_odds": un_od,
            "mkt_devig_p": p_un,
            "sigma_mkt": sigma_mkt_under,
            "mu_mkt_total": mu_mkt_total,
            "is_main": is_main,
        }
        if is_main or (1.38 <= un_od <= 1.62):
            ladder_under_lines.append(under_entry)
        if ODDS_MIN_TOTALS <= un_od <= ODDS_MAX_TOTALS:
            qual_under_tickets.append(under_entry)

    # Order Under ladders descending by total_line (highest / safest Under buffer first, mirroring Over ascending)
    ladder_under_lines.sort(key=lambda x: x["total_line"], reverse=True)
    qual_under_tickets.sort(key=lambda x: x["total_line"], reverse=True)

    return {
        "home_tid": home_tid,
        "away_tid": away_tid,
        "main_home_spread": main_home_spread,
        "main_total": main_total,
        "open_total": open_total,
        "main_over_odds": main_over_odds,
        "open_over_odds": open_over_odds,
        "main_over_devig": main_over_devig,
        "main_under_odds": main_under_odds,
        "open_under_odds": open_under_odds,
        "main_under_devig": main_under_devig,
        "sigma_mkt": sigma_mkt,
        "sigma_mkt_under": sigma_mkt_under,
        "mu_mkt_total": mu_mkt_total,
        "trend_dir": trend_dir,
        "total_trend": trend_label,
        "ladder_over_lines": ladder_over_lines,
        "qual_over_tickets": qual_over_tickets,
        "ladder_under_lines": ladder_under_lines,
        "qual_under_tickets": qual_under_tickets,
    }


def evaluate_total_ticket(ticket, anchored_fair_total, market_implied_total=None):
    """Compute grounded Over or Under probability, equity vs Football.com power-devigged market, point buffer, and EV."""
    side = str(ticket.get("side", "over")).strip().lower()
    line_val = float(ticket["total_line"])
    odds_val = float(ticket["odds_num"])
    be_prob = 1.0 / odds_val
    raw_sigma = ticket.get("sigma_mkt", SIGMA_TOTAL)
    sigma_use = float(raw_sigma) if raw_sigma is not None and pd.notna(raw_sigma) else SIGMA_TOTAL

    if market_implied_total is None or pd.isna(market_implied_total):
        market_implied_total = ticket.get("mu_mkt_total")

    raw_mkt_p = ticket.get("mkt_devig_p")
    if raw_mkt_p is not None and pd.notna(raw_mkt_p):
        mkt_p = float(raw_mkt_p)
    elif side == "under":
        ov_od = ticket.get("over_odds")
        if ov_od is not None and pd.notna(ov_od) and float(ov_od) > 1.0 and odds_val > 1.0:
            mkt_p = NBAClient._power_devig(float(ov_od), odds_val)[1]
        elif market_implied_total is not None and pd.notna(market_implied_total):
            mkt_p = float(norm.cdf((line_val - float(market_implied_total)) / sigma_use))
        else:
            mkt_p = 0.5
    else:
        un_od = ticket.get("under_odds")
        if un_od is not None and pd.notna(un_od) and float(un_od) > 1.0 and odds_val > 1.0:
            mkt_p = NBAClient._power_devig(odds_val, float(un_od))[0]
        elif market_implied_total is not None and pd.notna(market_implied_total):
            mkt_p = float(norm.cdf((float(market_implied_total) - line_val) / sigma_use))
        else:
            mkt_p = 0.5

    if side == "under":
        buffer_pts = line_val - anchored_fair_total
        if market_implied_total is not None and pd.notna(market_implied_total):
            base_z = float(norm.ppf(np.clip(mkt_p, 0.01, 0.99)))
            residual_z = (float(market_implied_total) - anchored_fair_total) / sigma_use
            model_p = float(norm.cdf(base_z + residual_z))
        else:
            model_p = float(norm.cdf(buffer_pts / sigma_use))
    else:
        buffer_pts = anchored_fair_total - line_val
        if market_implied_total is not None and pd.notna(market_implied_total):
            base_z = float(norm.ppf(np.clip(mkt_p, 0.01, 0.99)))
            residual_z = (anchored_fair_total - float(market_implied_total)) / sigma_use
            model_p = float(norm.cdf(base_z + residual_z))
        else:
            model_p = float(norm.cdf(buffer_pts / sigma_use))

    equity_pct = (model_p - mkt_p) * 100.0
    ev_pct = (model_p * odds_val - 1.0) * 100.0
    return {
        **ticket,
        "side": side,
        "mkt_devig_p": mkt_p,
        "buffer_pts": buffer_pts,
        "buffer_z": buffer_pts / sigma_use,
        "be_prob": be_prob,
        "model_p": model_p,
        "equity_pct": equity_pct,
        "over_equity_pct": equity_pct,
        "ev_pct": ev_pct,
    }


def select_top_total_tickets_per_game(all_tickets, max_games=2):
    """Enforce strictly at most 1 Total ticket (Over or Under) per game_id and return ranked best-per-game tickets."""
    def _sort_key(x):
        eq = x.get("equity_pct", x.get("over_equity_pct", 0.0))
        return (1 if eq > 0 else 0, x["ticket_score"], x["buffer_pts"], x["ev_pct"], x["model_p"])

    best_by_game = {}
    for tk in all_tickets:
        gid = tk["game_id"]
        if gid not in best_by_game or _sort_key(tk) > _sort_key(best_by_game[gid]):
            best_by_game[gid] = tk
    ranked = sorted(best_by_game.values(), key=_sort_key, reverse=True)
    return ranked[:max_games], ranked[max_games:]


def _ensure_standalone_meta(nba, curr_s, prev_s, target_games, meta_map, sched_df, adv_curr=None):
    """Lazily populate rest, 3-in-4, Top-2 players, matchup/team codes, and prior-aware OUT/Q injuries."""
    missing_gids = [
        gid for gid in target_games
        if gid not in meta_map
        or "h_rest" not in meta_map[gid]
        or "h_out" not in meta_map[gid]
        or "h_q" not in meta_map[gid]
        or "h_top_out" not in meta_map[gid]
        or "h_top_q" not in meta_map[gid]
    ]
    if not missing_gids:
        return meta_map

    from zoneinfo import ZoneInfo

    sched_raw = nba.schedule(raw=True)
    team_schedule_dates = build_team_schedule_dates(sched_raw)
    sched_raw_by_gid = {}
    if sched_raw is not None and not sched_raw.empty and "gameId" in sched_raw.columns:
        for _, r in sched_raw.iterrows():
            sched_raw_by_gid[str(r["gameId"])] = r

    injuries_df = nba.injuries()
    p_logs_curr = nba.all_player_game_logs(season=curr_s)
    p_logs_prev = nba.all_player_game_logs(season=prev_s)
    stats_curr = build_player_stats_lookup(p_logs_curr)
    stats_prev = build_player_stats_lookup(p_logs_prev)
    team_last_dates = build_team_last_game_dates(p_logs_curr)
    teams_static = nba.teams()
    tri_to_name = {t["abbreviation"]: t["full_name"] for _, t in teams_static.iterrows()} if teams_static is not None and not teams_static.empty else {}
    tri_to_tid = {t["abbreviation"]: int(t["id"]) for _, t in teams_static.iterrows()} if teams_static is not None and not teams_static.empty else {}
    tid_to_tri = {int(v): str(k) for k, v in tri_to_tid.items()}

    team_gp_by_tri = {}
    if adv_curr is not None and not adv_curr.empty and "GP" in adv_curr.columns:
        for tid_val, s_row in adv_curr.iterrows():
            tri_val = tid_to_tri.get(int(tid_val))
            if tri_val and pd.notna(s_row["GP"]):
                team_gp_by_tri[tri_val] = int(s_row["GP"])
    team_top_players = build_team_top_players(
        p_logs_curr, p_logs_prev, team_gp_by_tri=team_gp_by_tri, injuries_df=injuries_df, top_n=3
    )

    for gid in missing_gids:
        meta = meta_map.setdefault(gid, {})
        meta["standalone_fallback"] = True
        s_row = sched_df.loc[gid] if sched_df is not None and gid in sched_df.index else None
        raw_row = sched_raw_by_gid.get(str(gid))

        home_tri = meta.get("home_tri")
        away_tri = meta.get("away_tri")
        game_dt_et = None

        if s_row is not None:
            m_str = s_row["matchup"] if not isinstance(s_row, pd.DataFrame) else s_row["matchup"].iloc[0]
            if " @ " in str(m_str) and (not away_tri or not home_tri):
                away_tri, home_tri = str(m_str).split(" @ ")
            ts_val = s_row["timestamp_utc"] if not isinstance(s_row, pd.DataFrame) else s_row["timestamp_utc"].iloc[0]
            if pd.notna(ts_val):
                ts_parsed = pd.to_datetime(ts_val, utc=True)
                meta.setdefault("timestamp_utc", ts_parsed.isoformat())
                game_dt_et = ts_parsed.tz_convert(ZoneInfo("America/New_York")).date()
            meta.setdefault("matchup", str(m_str))

        if raw_row is not None:
            if not home_tri and pd.notna(raw_row.get("homeTeam_teamTricode")):
                home_tri = str(raw_row["homeTeam_teamTricode"])
            if not away_tri and pd.notna(raw_row.get("awayTeam_teamTricode")):
                away_tri = str(raw_row["awayTeam_teamTricode"])
            if "home_tid" not in meta and pd.notna(raw_row.get("homeTeam_teamId")):
                meta["home_tid"] = int(raw_row["homeTeam_teamId"])
            if "away_tid" not in meta and pd.notna(raw_row.get("awayTeam_teamId")):
                meta["away_tid"] = int(raw_row["awayTeam_teamId"])
            if game_dt_et is None and pd.notna(raw_row.get("gameDateEst")):
                game_dt_et = pd.to_datetime(raw_row["gameDateEst"]).date()

        if home_tri:
            meta.setdefault("home_tri", home_tri)
            if "home_tid" not in meta and home_tri in tri_to_tid:
                meta["home_tid"] = tri_to_tid[home_tri]
        if away_tri:
            meta.setdefault("away_tri", away_tri)
            if "away_tid" not in meta and away_tri in tri_to_tid:
                meta["away_tid"] = tri_to_tid[away_tri]
        if home_tri and away_tri:
            meta.setdefault("matchup", f"{away_tri} @ {home_tri}")

        if game_dt_et is not None and home_tri and away_tri:
            h_rest, h_b2b, h_3in4 = compute_rest_from_dates(team_schedule_dates, home_tri, game_dt_et)
            a_rest, a_b2b, a_3in4 = compute_rest_from_dates(team_schedule_dates, away_tri, game_dt_et)
            meta.setdefault("h_rest", h_rest)
            meta.setdefault("a_rest", a_rest)
            meta.setdefault("h_b2b", h_b2b)
            meta.setdefault("a_b2b", a_b2b)
            meta.setdefault("h_3in4", h_3in4)
            meta.setdefault("a_3in4", a_3in4)

        if home_tri and away_tri:
            if injuries_df is not None and not injuries_df.empty and ("h_out" not in meta or "h_q" not in meta):
                h_name = tri_to_name.get(home_tri, home_tri)
                a_name = tri_to_name.get(away_tri, away_tri)
                h_inj = _filter_team_injuries(injuries_df, home_tri, h_name)
                a_inj = _filter_team_injuries(injuries_df, away_tri, a_name)
                h_out, h_q = parse_injuries_for_team(
                    h_inj, home_tri, stats_curr, stats_prev, ref_date=team_last_dates.get(home_tri), game_date=game_dt_et
                )
                a_out, a_q = parse_injuries_for_team(
                    a_inj, away_tri, stats_curr, stats_prev, ref_date=team_last_dates.get(away_tri), game_date=game_dt_et
                )
                meta.setdefault("h_out", h_out)
                meta.setdefault("h_q", h_q)
                meta.setdefault("a_out", a_out)
                meta.setdefault("a_q", a_q)
            else:
                meta.setdefault("h_out", [])
                meta.setdefault("h_q", [])
                meta.setdefault("a_out", [])
                meta.setdefault("a_q", [])

            h_top = team_top_players.get(home_tri, [])[:2]
            a_top = team_top_players.get(away_tri, [])[:2]
            meta.setdefault("h_top", h_top)
            meta.setdefault("a_top", a_top)
            h_top_norm = {normalize_player_name(tp) for tp in h_top}
            a_top_norm = {normalize_player_name(tp) for tp in a_top}
            meta.setdefault("h_top_out", [p["name"] for p in meta.get("h_out", []) if normalize_player_name(p["name"]) in h_top_norm])
            meta.setdefault("a_top_out", [p["name"] for p in meta.get("a_out", []) if normalize_player_name(p["name"]) in a_top_norm])
            meta.setdefault("h_top_q", [p["name"] for p in meta.get("h_q", []) if normalize_player_name(p["name"]) in h_top_norm])
            meta.setdefault("a_top_q", [p["name"] for p in meta.get("a_q", []) if normalize_player_name(p["name"]) in a_top_norm])

    return meta_map


def blend_league_centered_unit_stat(
    df_c: pd.DataFrame,
    df_p: pd.DataFrame | None,
    tid: int,
    lg_c: float,
    lg_p: float,
    col: str = "OFF_RATING",
    default_val: float | None = None,
) -> float:
    """Center current and prior unit ratings against their respective season league means (with GP=0 prior fallback)."""
    if default_val is None:
        default_val = lg_c
    has_curr = df_c is not None and not df_c.empty and tid in df_c.index
    has_prev = df_p is not None and not df_p.empty and tid in df_p.index
    if not has_curr and not has_prev:
        return float(default_val)
    if not has_curr and has_prev:
        p_centered = float(df_p.loc[tid, col]) - float(lg_p)
        return float(lg_c + p_centered)
    rc = df_c.loc[tid]
    rp = df_p.loc[tid] if has_prev else rc
    gp = int(rc["GP"])
    wp = compute_prior_weight(gp)
    c_centered = float(rc[col]) - float(lg_c)
    p_centered = float(rp[col]) - (float(lg_p) if has_prev else float(lg_c))
    return float(lg_c + (1.0 - wp) * c_centered + wp * p_centered)


def compute_game_total_stats(games_curr: pd.DataFrame, tid: int) -> tuple[float, float, float]:
    """Compute empirical-Bayes shrunk game total SD, mean total, and 20th-percentile floor for a team."""
    if games_curr is None or games_curr.empty:
        return SIGMA_TOTAL, 224.0, 208.0
    tg = games_curr[games_curr["TEAM_ID"] == tid]
    if tg.empty or "PTS" not in tg.columns or "PLUS_MINUS" not in tg.columns:
        return SIGMA_TOTAL, 224.0, 208.0
    pts = pd.to_numeric(tg["PTS"], errors="coerce")
    pm = pd.to_numeric(tg["PLUS_MINUS"], errors="coerce")
    # Team margin = PTS - OPP_PTS => OPP_PTS = PTS - PM => Game Total = 2*PTS - PM
    totals = (2.0 * pts - pm).dropna()
    gp = int(len(totals))
    if gp < 3:
        return SIGMA_TOTAL, float(totals.mean()) if gp > 0 else 224.0, 208.0
    sample_sd = float(totals.std(ddof=1))
    alpha = gp / (gp + 10.0)
    shrunk_sd = alpha * sample_sd + (1.0 - alpha) * SIGMA_TOTAL
    return float(shrunk_sd), float(totals.mean()), float(np.percentile(totals, 20))


def compute_game_total_ceiling(games_curr: pd.DataFrame, tid: int) -> float:
    """Compute empirical 80th-percentile historical game total ceiling for Under evaluation."""
    if games_curr is None or games_curr.empty:
        return 240.0
    tg = games_curr[games_curr["TEAM_ID"] == tid]
    if tg.empty or "PTS" not in tg.columns or "PLUS_MINUS" not in tg.columns:
        return 240.0
    pts = pd.to_numeric(tg["PTS"], errors="coerce")
    pm = pd.to_numeric(tg["PLUS_MINUS"], errors="coerce")
    totals = (2.0 * pts - pm).dropna()
    if len(totals) < 3:
        return 240.0
    return float(np.percentile(totals, 80))


def compute_game_margin_stats(games_curr: pd.DataFrame, tid: int) -> tuple[float, float]:
    """Compute empirical-Bayes shrunk game margin SD and median margin for a team."""
    if games_curr is None or games_curr.empty:
        return SIGMA_MARGIN, 0.0
    tg = games_curr[games_curr["TEAM_ID"] == tid]
    if tg.empty or "PLUS_MINUS" not in tg.columns:
        return SIGMA_MARGIN, 0.0
    pm = pd.to_numeric(tg["PLUS_MINUS"], errors="coerce").dropna()
    gp = int(len(pm))
    if gp < 3:
        return SIGMA_MARGIN, float(pm.median()) if gp > 0 else 0.0
    sample_sd = float(pm.std(ddof=1))
    alpha = gp / (gp + 10.0)
    shrunk_sd = alpha * sample_sd + (1.0 - alpha) * SIGMA_MARGIN
    return float(shrunk_sd), float(pm.median())


def run_stage2_totals(cli_games=None, totals_side="both"):
    side_mode = str(totals_side or "both").strip().lower()
    side_hdr = {"both": "OVERS & UNDERS", "over": "OVERS ONLY", "under": "UNDERS ONLY"}.get(side_mode, "OVERS & UNDERS")
    print("=" * 98)
    print(f"🏀 STAGE 2 DEEP-DIVE TOTALS AUDIT: MATCH TOTAL {side_hdr} ({ODDS_MIN_TOTALS:.2f} - {ODDS_MAX_TOTALS:.2f} ODDS | TOP 2, MAX 1/GAME)")
    print("=" * 98)

    nba = NBAClient()
    curr_s = current_season()
    prev_s = previous_season()

    target_games, meta_map = load_candidate_games_totals(nba, cli_games, totals_side=side_mode)
    if not target_games:
        print("❌ No qualified Totals candidates found. Run `python run_audit_pipeline.py` first.")
        return

    print(f"Season: Current={curr_s} | Prior={prev_s} | Side={side_mode.upper()} | Auditing All {len(target_games)} Qualified Totals Candidates: {target_games}\n")

    fc_df = nba.football_com_odds()
    sched_df = safe_set_index(nba.upcoming_games(days=2, tz="WAT"), "game_id")

    print("[1/3] Fetching Four Factors & Scoring Floor/Ceiling profiles...")
    ff_curr = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Four Factors"), "TEAM_ID")
    ff_prev = safe_set_index(nba.league_team_stats(season=prev_s, measure_type="Four Factors"), "TEAM_ID")
    sc_curr = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Scoring"), "TEAM_ID")
    sc_prev = safe_set_index(nba.league_team_stats(season=prev_s, measure_type="Scoring"), "TEAM_ID")
    adv_curr = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Advanced"), "TEAM_ID")
    lg_avg_ortg = float(adv_curr["OFF_RATING"].mean()) if not adv_curr.empty else 114.5
    meta_map = _ensure_standalone_meta(nba, curr_s, prev_s, target_games, meta_map, sched_df, adv_curr=adv_curr)

    print("[2/3] Fetching Starting 5 vs. Bench Offensive Rating splits...")
    st_curr = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Advanced", starter_bench_nullable="Starters"), "TEAM_ID")
    st_prev = safe_set_index(nba.league_team_stats(season=prev_s, measure_type="Advanced", starter_bench_nullable="Starters"), "TEAM_ID")
    bn_curr = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Advanced", starter_bench_nullable="Bench"), "TEAM_ID")
    bn_prev = safe_set_index(nba.league_team_stats(season=prev_s, measure_type="Advanced", starter_bench_nullable="Bench"), "TEAM_ID")
    lg_avg_bench_ortg = float(bn_curr["OFF_RATING"].mean()) if not bn_curr.empty else 56.3
    lg_avg_bench_ortg_prev = float(bn_prev["OFF_RATING"].mean()) if not bn_prev.empty else lg_avg_bench_ortg
    lg_avg_starter_ortg = float(st_curr["OFF_RATING"].mean()) if not st_curr.empty else 73.7
    lg_avg_starter_ortg_prev = float(st_prev["OFF_RATING"].mean()) if not st_prev.empty else lg_avg_starter_ortg

    print("[3/3] Fetching Current-Season Game Logs for Historical Total SD, 20th% Floor & 80th% Ceiling...")
    games_curr = nba.games(season=curr_s)

    def blend_unit_col(df_c, df_p, tid, lg_c, lg_p, col="OFF_RATING", default_val=56.3):
        return blend_league_centered_unit_stat(df_c, df_p, tid, lg_c, lg_p, col=col, default_val=default_val)

    def get_game_total_stats(tid):
        return compute_game_total_stats(games_curr, tid)

    game_best_tickets = []
    tq_fallback = None

    for rank_idx, gid in enumerate(target_games, start=1):
        m_meta = meta_map.get(gid, {})
        s_row = sched_df.loc[gid] if not sched_df.empty and gid in sched_df.index else None
        tot_res = audit_matchup_totals_odds(fc_df, gid, m_meta, s_row)
        if not tot_res:
            continue

        if s_row is not None:
            matchup_str = s_row["matchup"] if not isinstance(s_row, pd.DataFrame) else s_row["matchup"].iloc[0]
            date_wat = s_row["date_wat"] if not isinstance(s_row, pd.DataFrame) else s_row["date_wat"].iloc[0]
            time_wat = s_row["time_wat"] if not isinstance(s_row, pd.DataFrame) else s_row["time_wat"].iloc[0]
        else:
            matchup_str = m_meta.get("matchup", f"Game {gid}")
            date_wat = m_meta.get("date_wat", "Upcoming")
            time_wat = m_meta.get("time_wat", "")

        home_tid = tot_res["home_tid"]
        away_tid = tot_res["away_tid"]
        if " @ " in str(matchup_str):
            def_a, def_h = str(matchup_str).split(" @ ")
        else:
            def_a, def_h = "AWAY", "HOME"
        home_tri = m_meta.get("home_tri", def_h)
        away_tri = m_meta.get("away_tri", def_a)

        h_rest = _meta_int(m_meta, "h_rest", 1)
        a_rest = _meta_int(m_meta, "a_rest", 1)
        h_3in4 = bool(m_meta.get("h_3in4", False))
        a_3in4 = bool(m_meta.get("a_3in4", False))
        h_b2b = bool(m_meta.get("h_b2b", False))
        a_b2b = bool(m_meta.get("a_b2b", False))
        main_total = tot_res["main_total"]
        main_spread = tot_res["main_home_spread"]

        # Re-enforce side-specific Stage 1 bilateral Totals gates against refreshed live odds
        gate_common = dict(
            home_tri=home_tri,
            away_tri=away_tri,
            h_3in4=h_3in4,
            a_3in4=a_3in4,
            h_rest=h_rest,
            a_rest=a_rest,
            main_h_spread=main_spread,
            total_trend=tot_res["trend_dir"],
            open_total=tot_res["open_total"],
            open_over_odds=tot_res["open_over_odds"],
            main_total=main_total,
            main_over_odds=tot_res["main_over_odds"],
            open_under_odds=tot_res["open_under_odds"],
            main_under_odds=tot_res["main_under_odds"],
        )
        live_over_reasons = evaluate_totals_safety_gates(
            **gate_common,
            has_over_in_window=bool(tot_res["qual_over_tickets"]),
            side="over",
        )
        live_under_reasons = evaluate_totals_safety_gates(
            **gate_common,
            has_under_in_window=bool(tot_res["qual_under_tickets"]),
            side="under",
        )
        allow_over = (side_mode in ("both", "over")) and not live_over_reasons
        allow_under = (side_mode in ("both", "under")) and not live_under_reasons
        if not (allow_over or allow_under):
            rej_parts = []
            if side_mode in ("both", "over") and live_over_reasons:
                rej_parts.append(f"Over: {'; '.join(live_over_reasons)}")
            if side_mode in ("both", "under") and live_under_reasons:
                rej_parts.append(f"Under: {'; '.join(live_under_reasons)}")
            print(f"⚠️ REJECTED BY TOTALS SAFETY GATES {matchup_str} [ID: {gid}]: {' | '.join(rej_parts)}")
            continue

        ff_h = blend_four_factors(ff_curr, ff_prev, sc_curr, sc_prev, home_tid)
        ff_a = blend_four_factors(ff_curr, ff_prev, sc_curr, sc_prev, away_tid)

        # Check 2: Adaptive Pace Harmony & Matchup Efficiency (match lg_avg_ortg to tq snapshot source)
        has_cached_tq = bool(m_meta.get("tq_h") and m_meta.get("tq_a"))
        tq_h = m_meta.get("tq_h", {})
        tq_a = m_meta.get("tq_a", {})
        if not has_cached_tq:
            if tq_fallback is None:
                adv_prev = safe_set_index(nba.league_team_stats(season=prev_s, measure_type="Advanced"), "TEAM_ID")
                adv_l10 = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Advanced", last_n_games=10), "TEAM_ID")
                tq_fallback = compute_team_quality_map(adv_curr, adv_prev, adv_l10)
            tq_h = tq_h or tq_fallback.get(home_tid, {})
            tq_a = tq_a or tq_fallback.get(away_tid, {})
        lg_avg_ortg_game = _meta_float(m_meta, "lg_avg_ortg", lg_avg_ortg) if has_cached_tq else lg_avg_ortg

        h_off = float(tq_h.get("eff_off", 114.5))
        h_def = float(tq_h.get("eff_def", 114.5))
        h_pace = float(tq_h.get("eff_pace", 99.5))
        a_off = float(tq_a.get("eff_off", 114.5))
        a_def = float(tq_a.get("eff_def", 114.5))
        a_pace = float(tq_a.get("eff_pace", 99.5))
        pace_game = (h_pace + a_pace) / 2.0
        exp_h_ortg = h_off + (a_def - lg_avg_ortg_game)
        exp_a_ortg = a_off + (h_def - lg_avg_ortg_game)
        base_matchup_total = (exp_h_ortg + exp_a_ortg) * (pace_game / 100.0)

        # Check 3: Bilateral Scoring Floor & Anti-Brick / Ceiling Risk Profile
        comb_efg = (ff_h["efg"] + ff_a["efg"]) / 2.0 if ff_h and ff_a else 0.54
        comb_fta = (ff_h["fta"] + ff_a["fta"]) / 2.0 if ff_h and ff_a else 0.25
        comb_oreb = (ff_h["oreb"] + ff_a["oreb"]) / 2.0 if ff_h and ff_a else 0.25
        comb_tov = (ff_h["tov"] + ff_a["tov"]) / 2.0 if ff_h and ff_a else 0.14
        comb_3pt = (ff_h["pct_pts_3pt"] + ff_a["pct_pts_3pt"]) / 2.0 if ff_h and ff_a else 0.35
        comb_fb = (ff_h["pct_pts_fb"] + ff_a["pct_pts_fb"]) / 2.0 if ff_h and ff_a else 0.12
        h_floor_share = ff_h["pct_pts_paint"] + ff_h["pct_pts_ft"] if ff_h else 0.58
        a_floor_share = ff_a["pct_pts_paint"] + ff_a["pct_pts_ft"] if ff_a else 0.58
        high_floor_share = (h_floor_share + a_floor_share) / 2.0

        # Check 4: Bench Scoring Continuity, Game-Total SD & Spread Competitiveness
        h_st_ortg = blend_unit_col(
            st_curr, st_prev, home_tid, lg_avg_starter_ortg, lg_avg_starter_ortg_prev, "OFF_RATING", default_val=lg_avg_starter_ortg
        )
        a_st_ortg = blend_unit_col(
            st_curr, st_prev, away_tid, lg_avg_starter_ortg, lg_avg_starter_ortg_prev, "OFF_RATING", default_val=lg_avg_starter_ortg
        )
        h_bn_ortg = blend_unit_col(
            bn_curr, bn_prev, home_tid, lg_avg_bench_ortg, lg_avg_bench_ortg_prev, "OFF_RATING", default_val=lg_avg_bench_ortg
        )
        a_bn_ortg = blend_unit_col(
            bn_curr, bn_prev, away_tid, lg_avg_bench_ortg, lg_avg_bench_ortg_prev, "OFF_RATING", default_val=lg_avg_bench_ortg
        )
        combined_bench_ortg = (h_bn_ortg + a_bn_ortg) / 2.0

        h_tot_sd, h_tot_avg, h_tot_p20 = get_game_total_stats(home_tid)
        a_tot_sd, a_tot_avg, a_tot_p20 = get_game_total_stats(away_tid)
        h_tot_p80 = compute_game_total_ceiling(games_curr, home_tid)
        a_tot_p80 = compute_game_total_ceiling(games_curr, away_tid)
        combined_total_sd = (h_tot_sd + a_tot_sd) / 2.0
        combined_p20_floor = (h_tot_p20 + a_tot_p20) / 2.0
        combined_p80_ceiling = (h_tot_p80 + a_tot_p80) / 2.0

        # Check 5: Conservative Direction-Specific Rest, Injury Deduction & Market-Anchored Fair Totals
        # Overs deduct OUT + Q (downside cushion); Unders deduct confirmed OUT only (never assume Q stars sit).
        rest_total_adj = compute_rest_total_adj(h_rest, a_rest, h_3in4, a_3in4, h_b2b=h_b2b, a_b2b=a_b2b)

        h_out = m_meta.get("h_out", []) or []
        h_q = m_meta.get("h_q", []) or []
        a_out = m_meta.get("a_out", []) or []
        a_q = m_meta.get("a_q", []) or []
        gp_h = _meta_int(tq_h, "gp", 10)
        gp_a = _meta_int(tq_a, "gp", 10)
        inj_total_ded_over = (
            compute_bilateral_injury_total_deduction(h_out + h_q, gp_h)
            + compute_bilateral_injury_total_deduction(a_out + a_q, gp_a)
        )
        inj_total_ded_under = (
            compute_bilateral_injury_total_deduction(h_out, gp_h)
            + compute_bilateral_injury_total_deduction(a_out, gp_a)
        )

        raw_model_total_over = base_matchup_total + rest_total_adj - inj_total_ded_over
        raw_model_total_under = base_matchup_total + rest_total_adj - inj_total_ded_under
        raw_mu_mkt = tot_res.get("mu_mkt_total")
        mu_mkt_total = float(raw_mu_mkt) if raw_mu_mkt is not None and pd.notna(raw_mu_mkt) else main_total
        if pd.notna(mu_mkt_total):
            anchored_fair_total_over = mu_mkt_total + 0.25 * float(np.clip(raw_model_total_over - mu_mkt_total, -12.0, 12.0))
            anchored_fair_total_under = mu_mkt_total + 0.25 * float(np.clip(raw_model_total_under - mu_mkt_total, -12.0, 12.0))
        else:
            anchored_fair_total_over = raw_model_total_over
            anchored_fair_total_under = raw_model_total_under

        scored_tickets = []
        if allow_over:
            for t in tot_res["qual_over_tickets"]:
                st = evaluate_total_ticket(t, anchored_fair_total_over, market_implied_total=mu_mkt_total)
                norm_buffer_pts = st["buffer_z"] * SIGMA_TOTAL
                t_score = (
                    st["equity_pct"] * 2.5
                    + st["ev_pct"] * 1.5
                    + (norm_buffer_pts - 6.5) * 1.2
                    + (high_floor_share - 0.58) * 15.0
                    + ((combined_bench_ortg - lg_avg_bench_ortg) * 0.15)
                    - (max(0.0, abs(main_spread) - 6.0) * 0.35)
                    - (max(0.0, combined_total_sd - 18.5) * 0.25)
                )
                st["ticket_score"] = t_score
                st["game_id"] = gid
                st["matchup"] = matchup_str
                st["date_wat"] = date_wat
                st["time_wat"] = time_wat
                st["main_total"] = main_total
                st["main_spread"] = main_spread
                st["total_trend"] = tot_res["total_trend"]
                st["anchored_fair_total"] = anchored_fair_total_over
                st["raw_model_total"] = raw_model_total_over
                st["pace_game"] = pace_game
                st["high_floor_share"] = high_floor_share
                st["comb_3pt"] = comb_3pt
                st["comb_fta"] = comb_fta
                st["combined_bench_ortg"] = combined_bench_ortg
                st["combined_total_sd"] = combined_total_sd
                st["combined_p20_floor"] = combined_p20_floor
                st["combined_p80_ceiling"] = combined_p80_ceiling
                scored_tickets.append(st)

        if allow_under:
            for t in tot_res["qual_under_tickets"]:
                st = evaluate_total_ticket(t, anchored_fair_total_under, market_implied_total=mu_mkt_total)
                norm_buffer_pts = st["buffer_z"] * SIGMA_TOTAL
                t_score = (
                    st["equity_pct"] * 2.5
                    + st["ev_pct"] * 1.5
                    + (norm_buffer_pts - 6.5) * 1.2
                    - (max(0.0, comb_3pt - 0.36) * 12.0)
                    - (max(0.0, comb_fta - 0.25) * 10.0)
                    - ((combined_bench_ortg - lg_avg_bench_ortg) * 0.15)
                    - (max(0.0, 5.0 - abs(main_spread)) * 0.40)
                    - (max(0.0, combined_total_sd - 18.5) * 0.25)
                )
                st["ticket_score"] = t_score
                st["game_id"] = gid
                st["matchup"] = matchup_str
                st["date_wat"] = date_wat
                st["time_wat"] = time_wat
                st["main_total"] = main_total
                st["main_spread"] = main_spread
                st["total_trend"] = tot_res["total_trend"]
                st["anchored_fair_total"] = anchored_fair_total_under
                st["raw_model_total"] = raw_model_total_under
                st["pace_game"] = pace_game
                st["high_floor_share"] = high_floor_share
                st["comb_3pt"] = comb_3pt
                st["comb_fta"] = comb_fta
                st["combined_bench_ortg"] = combined_bench_ortg
                st["combined_total_sd"] = combined_total_sd
                st["combined_p20_floor"] = combined_p20_floor
                st["combined_p80_ceiling"] = combined_p80_ceiling
                scored_tickets.append(st)

        scored_tickets.sort(
            key=lambda x: (1 if x["equity_pct"] > 0 else 0, x["ticket_score"], x["buffer_pts"], x["ev_pct"], x["model_p"]),
            reverse=True,
        )
        if scored_tickets:
            game_best_tickets.append(scored_tickets[0])

        qual_dirs = []
        if allow_over:
            qual_dirs.append("OVER")
        if allow_under:
            qual_dirs.append("UNDER")
        qual_dir_tag = " + ".join(qual_dirs)

        print("-" * 98)
        print(f"🔍 TOTALS CANDIDATE #{rank_idx}: {matchup_str} ({date_wat} {time_wat}) [ID: {gid}] [{qual_dir_tag}]")
        print("-" * 98)
        print(f"1. FOOTBALL.COM TOTAL LADDER & VOLATILITY AUDIT (Target Window: {ODDS_MIN_TOTALS:.2f} - {ODDS_MAX_TOTALS:.2f}):")
        print(
            f"   Main Total: {main_total:.1f} (Devig O/U: {tot_res['main_over_devig']*100:.1f}% / {tot_res['main_under_devig']*100:.1f}%) | "
            f"{tot_res['total_trend']} | Main Spread: {main_spread:+.1f} | "
            f"Calibrated σ_over: {tot_res['sigma_mkt']:.2f}p / σ_under: {tot_res['sigma_mkt_under']:.2f}p"
        )
        if side_mode == "both":
            if not allow_over and live_over_reasons:
                print(f"   ⚠️ Over Side Gated Out: {'; '.join(live_over_reasons)}")
            if not allow_under and live_under_reasons:
                print(f"   ⚠️ Under Side Gated Out: {'; '.join(live_under_reasons)}")

        if allow_over and tot_res["ladder_over_lines"]:
            print(f"   [Football.com Alternate Over Ladder Around {ODDS_MIN_TOTALS:.2f}-{ODDS_MAX_TOTALS:.2f} + Main Line]:")
            for b in tot_res["ladder_over_lines"]:
                in_w = f"✅ [IN {ODDS_MIN_TOTALS:.2f}-{ODDS_MAX_TOTALS:.2f}]" if ODDS_MIN_TOTALS <= b["odds_num"] <= ODDS_MAX_TOTALS else "  [OUTSIDE]"
                print(f"     - {b['book']:<14} | {b['market']:<20} | Over @ {b['odds_num']:.3f} / Under @ {b['under_odds']:.2f} (Devig Over%: {b['mkt_devig_p']*100:.1f}%) {in_w}")

        if allow_under and tot_res["ladder_under_lines"]:
            print(f"   [Football.com Alternate Under Ladder Around {ODDS_MIN_TOTALS:.2f}-{ODDS_MAX_TOTALS:.2f} + Main Line]:")
            for b in tot_res["ladder_under_lines"]:
                in_w = f"✅ [IN {ODDS_MIN_TOTALS:.2f}-{ODDS_MAX_TOTALS:.2f}]" if ODDS_MIN_TOTALS <= b["odds_num"] <= ODDS_MAX_TOTALS else "  [OUTSIDE]"
                print(f"     - {b['book']:<14} | {b['market']:<20} | Under @ {b['odds_num']:.3f} / Over @ {b['over_odds']:.2f} (Devig Under%: {b['mkt_devig_p']*100:.1f}%) {in_w}")

        if scored_tickets:
            print(f"\n   [ALL {len(scored_tickets)} QUALIFYING FOOTBALL.COM ALTERNATE TOTALS IN {ODDS_MIN_TOTALS:.2f} - {ODDS_MAX_TOTALS:.2f}]:")
            for idx_t, st in enumerate(scored_tickets, start=1):
                tag_best = " ⭐ [BEST FOR GAME]" if idx_t == 1 else ""
                side_lbl = "Over%" if st["side"] == "over" else "Under%"
                print(
                    f"     #{idx_t} {st['market']:<14} @ {st['odds_num']:.3f} (BE: {st['be_prob']*100:.1f}%) | "
                    f"Buffer: {st['buffer_pts']:+.2f}p | Mkt {side_lbl}: {st['mkt_devig_p']*100:.1f}% -> Model: {st['model_p']*100:.1f}% | "
                    f"Equity: {st['equity_pct']:+.1f}% | EV: {st['ev_pct']:+.2f}% | Score: {st['ticket_score']:+.2f}{tag_best}"
                )

        print("\n2. PACE HARMONY & MATCHUP EFFICIENCY:")
        print(f"   {away_tri}: Off {a_off:.1f} / Def {a_def:.1f} / Pace {a_pace:.1f}  |  {home_tri}: Off {h_off:.1f} / Def {h_def:.1f} / Pace {h_pace:.1f}")
        print(f"   Expected Possessions: {pace_game:.1f} | Matchup Adjusted ORTG: {away_tri} {exp_a_ortg:.1f} + {home_tri} {exp_h_ortg:.1f} (Lg Avg {lg_avg_ortg_game:.1f})")

        print("\n3. BILATERAL SCORING FLOOR & CEILING VARIANCE PROFILE:")
        print(f"   Combined EFG%: {comb_efg*100:.1f}% | FTA Rate: {comb_fta:.3f} | OREB%: {comb_oreb*100:.1f}% | TOV%: {comb_tov*100:.1f}%")
        print(f"   High-Floor Scoring Share (Paint+FT): {high_floor_share*100:.1f}% ({away_tri} {a_floor_share*100:.1f}%, {home_tri} {h_floor_share*100:.1f}%) | Fastbreak: {comb_fb*100:.1f}% | 3PT Reliance: {comb_3pt*100:.1f}%")

        print("\n4. BENCH SCORING CONTINUITY, GAME-TOTAL SD & OT/FOUL ENVIRONMENT:")
        print(f"   Starters ORTG: {away_tri} {a_st_ortg:.1f} / {home_tri} {h_st_ortg:.1f} | Bench ORTG: {away_tri} {a_bn_ortg:.1f} / {home_tri} {h_bn_ortg:.1f} (Combined: {combined_bench_ortg:.1f}, Lg Avg {lg_avg_bench_ortg:.1f})")
        print(
            f"   Historical Game Total SD: {away_tri} {a_tot_sd:.1f}p (p20 {a_tot_p20:.0f} / p80 {a_tot_p80:.0f}) | "
            f"{home_tri} {h_tot_sd:.1f}p (p20 {h_tot_p20:.0f} / p80 {h_tot_p80:.0f}) -> Avg Floor {combined_p20_floor:.1f} / Ceiling {combined_p80_ceiling:.1f}"
        )
        if abs(main_spread) < 5.0:
            ot_note = "Tight Spread (Over Tailwind / ⚠️ Under OT & Late-Foul Risk)"
        elif abs(main_spread) <= 7.5:
            ot_note = "Competitive (Balanced OT/Foul Profile)"
        else:
            ot_note = "Moderate Spread (Lower OT Risk / Mild Over Drag)"
        print(f"   Spread Competitiveness: |{main_spread:+.1f}| -> {ot_note}")

        print("\n5. GROUNDED MARKET-ANCHORED FAIR TOTALS (CONSERVATIVE DIRECTIONAL INJURY BUFFER):")
        print(
            f"   Over  (OUT+Q Ded -{inj_total_ded_over:.2f}p): Base {base_matchup_total:.2f}p | Rest {rest_total_adj:+.2f}p "
            f"-> Raw {raw_model_total_over:.2f}p -> Anchored: {anchored_fair_total_over:.2f} pts"
        )
        print(
            f"   Under (OUT   Ded -{inj_total_ded_under:.2f}p): Base {base_matchup_total:.2f}p | Rest {rest_total_adj:+.2f}p "
            f"-> Raw {raw_model_total_under:.2f}p -> Anchored: {anchored_fair_total_under:.2f} pts\n"
        )

    print("=" * 98)
    print(f"📊 MASTER COMPARISON TABLE: BEST QUALIFYING TOTAL PER GAME IN {ODDS_MIN_TOTALS:.2f} - {ODDS_MAX_TOTALS:.2f} (1/GAME CAP)")
    print("=" * 98)
    if game_best_tickets:
        crowned_top2, eliminated_games = select_top_total_tickets_per_game(game_best_tickets, max_games=2)
        ranked_all_games = crowned_top2 + eliminated_games
        print("| Rank | Matchup | Alt Total (Football.com) | Odds (BE%) | Main Total & Spread | Fair Total (Buffer) | Mkt Prob% | Model Prob% | Equity | Anchored EV | Score |")
        print("| :---: | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for idx_r, tk in enumerate(ranked_all_games, start=1):
            print(
                f"| **#{idx_r}** | **{tk['matchup']}** | **{tk['market']}** | **{tk['odds_num']:.2f}** ({tk['be_prob']*100:.1f}%) | "
                f"{tk['main_total']:.1f} (Sp {tk['main_spread']:+.1f}) | {tk['anchored_fair_total']:.2f}p (**{tk['buffer_pts']:+.2f}p**) | "
                f"{tk['mkt_devig_p']*100:.1f}% | **{tk['model_p']*100:.1f}%** | **{tk['equity_pct']:+.1f}%** | **{tk['ev_pct']:+.2f}%** | **{tk['ticket_score']:+.2f}** |"
            )

        print("\n" + "=" * 98)
        print(f"🏆 STAGE 2 TOP 2 LOWEST-VARIANCE MATCH TOTALS ({side_hdr} | {ODDS_MIN_TOTALS:.2f} - {ODDS_MAX_TOTALS:.2f} ODDS | MAX 1/GAME)")
        print("=" * 98)
        positive_crowned = [tk for tk in crowned_top2 if tk["equity_pct"] > 0.0]
        if not positive_crowned:
            top1 = ranked_all_games[0]
            side_word = "Over" if top1["side"] == "over" else "Under"
            print(
                f"🛑 PASS / NO BET: None of the best-per-game Alternate Totals across {len(ranked_all_games)} qualified matchups holds positive equity in [{ODDS_MIN_TOTALS:.2f} - {ODDS_MAX_TOTALS:.2f}].\n"
                f"   Closest candidate: {top1['matchup']} — {top1['market']} @ {top1['odds_num']:.2f} "
                f"(Model {side_word}%: {top1['model_p']*100:.1f}% vs Market: {top1['mkt_devig_p']*100:.1f}%, Equity: {top1['equity_pct']:+.1f}%, EV: {top1['ev_pct']:+.2f}%)."
            )
        else:
            for crown_i, bt in enumerate(positive_crowned, start=1):
                side_upper = bt["side"].upper()
                side_title = "Over" if bt["side"] == "over" else "Under"
                verdict_tag = (
                    f"CROWNED #{crown_i} LOWEST-VARIANCE MATCH TOTAL {side_upper}"
                    if bt["ev_pct"] > 0
                    else f"CROWNED #{crown_i} POSITIVE-EQUITY MATCH TOTAL {side_upper} (BELOW FULL VIG HURDLE)"
                )
                print(f"\n### 👑 #{crown_i}: {verdict_tag} ({ODDS_MIN_TOTALS:.2f} - {ODDS_MAX_TOTALS:.2f} ODDS)")
                print(f"* **Matchup:** {bt['matchup']} ({bt['date_wat']} {bt['time_wat']})")
                print(f"* **Official Ticket:** **{bt['market']} (incl. OT)**")
                print(f"* **Book & Decimal Odds:** **Football.com @ {bt['odds_num']:.2f}** (Break-Even: {bt['be_prob']*100:.1f}%)")
                print(f"* **Market-Anchored Fair Total:** **{bt['anchored_fair_total']:.2f} pts** (Raw Model: {bt['raw_model_total']:.2f} pts | Main Total: {bt['main_total']:.1f} | Buffer: **{bt['buffer_pts']:+.2f} pts**)")
                print(f"* **{side_title} Probability:** **{bt['model_p']*100:.1f}%** (Football.com Devigged: {bt['mkt_devig_p']*100:.1f}%) | **{side_title} Equity: {bt['equity_pct']:+.1f}%** | **Anchored EV: {bt['ev_pct']:+.2f}%**")
                ot_warn = " | ⚠️ Close Spread (OT/Late-Foul Risk)" if (bt["side"] == "under" and abs(bt["main_spread"]) < 5.0) else ""
                print(f"* **Line Movement & Environment:** {bt['total_trend']} | Main Spread: {bt['main_spread']:+.1f}{ot_warn} | Pace: {bt['pace_game']:.1f}")
                if bt["side"] == "over":
                    print(f"* **Floor Profile:** High-Floor Share (Paint+FT) {bt['high_floor_share']*100:.1f}% | Combined Bench ORTG {bt['combined_bench_ortg']:.1f} | Avg Game Total SD {bt['combined_total_sd']:.1f}p")
                else:
                    print(f"* **Ceiling Profile:** 3PT Reliance {bt['comb_3pt']*100:.1f}% | FTA Rate {bt['comb_fta']:.3f} | Combined Bench ORTG {bt['combined_bench_ortg']:.1f} | Avg 80th% Ceiling {bt['combined_p80_ceiling']:.1f} | SD {bt['combined_total_sd']:.1f}p")

            if eliminated_games:
                print(f"\n### ❌ ELIMINATED CANDIDATE MATCHUPS ({len(eliminated_games)} GAMES BELOW TOP 2):")
                for idx_e, el in enumerate(eliminated_games, start=len(positive_crowned) + 1):
                    print(
                        f"* **#{idx_e} {el['matchup']} — {el['market']} @ {el['odds_num']:.2f}:** "
                        f"Score {el['ticket_score']:+.2f} | Buffer {el['buffer_pts']:+.2f}p | "
                        f"Equity {el['equity_pct']:+.1f}% | EV {el['ev_pct']:+.2f}%"
                    )
    else:
        print(f"🛑 PASS / NO BET: No qualifying Alternate Total lines found inside {ODDS_MIN_TOTALS:.2f} - {ODDS_MAX_TOTALS:.2f}.")
    print("=" * 98)


def run_stage2_sides(cli_games=None):
    print("=" * 94)
    print(f"🏀 STAGE 2 DEEP-DIVE AUDIT: ALL QUALIFIED GAMES — 2-WAY & SPREADS ({ODDS_MIN:.2f} - {ODDS_MAX:.2f} ODDS)")
    print("=" * 94)

    nba = NBAClient()
    curr_s = current_season()
    prev_s = previous_season()

    target_games, meta_map = load_candidate_games(nba, cli_games)
    if not target_games:
        print("❌ No qualified sides candidates found. Run `python run_audit_pipeline.py --mode sides` first.")
        return

    print(f"Season: Current={curr_s} | Prior={prev_s} | Auditing All {len(target_games)} Qualified Candidates: {target_games}\n")

    # 1. Fetch Live Football.com Odds, Background CDN Line Movement & Schedule
    fc_df = nba.football_com_odds()
    odds_df = nba.live_odds()
    sched_df = safe_set_index(nba.upcoming_games(days=2, tz="WAT"), "game_id")

    # 2. Fetch Four Factors & Scoring Profiles (Current + Prior for blending)
    print("[1/4] Fetching Four Factors & Scoring Shot-Variance profiles...")
    ff_curr = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Four Factors"), "TEAM_ID")
    ff_prev = safe_set_index(nba.league_team_stats(season=prev_s, measure_type="Four Factors"), "TEAM_ID")
    sc_curr = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Scoring"), "TEAM_ID")
    sc_prev = safe_set_index(nba.league_team_stats(season=prev_s, measure_type="Scoring"), "TEAM_ID")

    # 3. Fetch Starters vs. Bench Splits (Current + Prior for blending)
    print("[2/4] Fetching Starting 5 vs. Bench unit Advanced splits...")
    st_curr = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Advanced", starter_bench_nullable="Starters"), "TEAM_ID")
    st_prev = safe_set_index(nba.league_team_stats(season=prev_s, measure_type="Advanced", starter_bench_nullable="Starters"), "TEAM_ID")
    bn_curr = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Advanced", starter_bench_nullable="Bench"), "TEAM_ID")
    bn_prev = safe_set_index(nba.league_team_stats(season=prev_s, measure_type="Advanced", starter_bench_nullable="Bench"), "TEAM_ID")

    # 4. Fetch Clutch Execution & Game Logs for Margin SD
    print("[3/4] Fetching Game Logs (Margin SD) & Clutch Execution metrics...")
    clutch_df = safe_set_index(
        nba.get(
            "leaguedashteamclutch",
            season=curr_s,
            season_type_all_star="Regular Season",
            clutch_time="Last 5 Minutes",
            ahead_behind="Ahead or Behind",
            point_diff=5,
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="PerGame",
        ).df(),
        "TEAM_ID",
    )

    clutch_base = safe_set_index(
        nba.get(
            "leaguedashteamclutch",
            season=curr_s,
            season_type_all_star="Regular Season",
            clutch_time="Last 5 Minutes",
            ahead_behind="Ahead or Behind",
            point_diff=5,
            measure_type_detailed_defense="Base",
            per_mode_detailed="PerGame",
        ).df(),
        "TEAM_ID",
    )

    games_curr = nba.games(season=curr_s)
    adv_curr_cache = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Advanced"), "TEAM_ID")
    meta_map = _ensure_standalone_meta(nba, curr_s, prev_s, target_games, meta_map, sched_df, adv_curr=adv_curr_cache)
    lg_st_curr = float(st_curr["NET_RATING"].mean()) if not st_curr.empty else 0.0
    lg_st_prev = float(st_prev["NET_RATING"].mean()) if not st_prev.empty else lg_st_curr
    lg_bn_curr = float(bn_curr["NET_RATING"].mean()) if not bn_curr.empty else 0.0
    lg_bn_prev = float(bn_prev["NET_RATING"].mean()) if not bn_prev.empty else lg_bn_curr

    num_candidates = 0
    all_candidate_tickets = []
    tq_fallback = None

    for rank_idx, gid in enumerate(target_games, start=1):
        m_meta = meta_map.get(gid, {})
        s_row = sched_df.loc[gid] if not sched_df.empty and gid in sched_df.index else None
        odds_res = audit_matchup_odds(fc_df, odds_df, gid, m_meta, s_row)
        if not odds_res:
            continue
        if s_row is not None:
            matchup_str = s_row["matchup"] if not isinstance(s_row, pd.DataFrame) else s_row["matchup"].iloc[0]
            date_wat = s_row["date_wat"] if not isinstance(s_row, pd.DataFrame) else s_row["date_wat"].iloc[0]
            time_wat = s_row["time_wat"] if not isinstance(s_row, pd.DataFrame) else s_row["time_wat"].iloc[0]
        else:
            matchup_str = m_meta.get("matchup", f"Game {gid}")
            date_wat = m_meta.get("date_wat", "Upcoming")
            time_wat = m_meta.get("time_wat", "")

        # Enforce Stage 1 fav_side lock if Stage 1 recorded it
        stage1_fav_raw = str(m_meta.get("fav_side", "") or "").lower()
        if not stage1_fav_raw and m_meta.get("p_home_devig") is not None and pd.notna(m_meta.get("p_home_devig")):
            stage1_fav_raw = "home" if float(m_meta["p_home_devig"]) >= 0.5 else "away"
        if stage1_fav_raw in ("home", "away") and odds_res["fav_side"] != stage1_fav_raw:
            print(
                f"⚠️ REJECTED BY STAGE 2 FAV-SIDE LOCK {matchup_str} [ID: {gid}]: "
                f"Live favorite flipped ({stage1_fav_raw.upper()} -> {odds_res['fav_side'].upper()})."
            )
            continue

        fav_is_home = odds_res["fav_side"] == "home"
        fav_id = odds_res["home_tid"] if fav_is_home else odds_res["away_tid"]
        dog_id = odds_res["away_tid"] if fav_is_home else odds_res["home_tid"]

        fav_rest = _meta_int(m_meta, "h_rest" if fav_is_home else "a_rest", 1)
        dog_rest = _meta_int(m_meta, "a_rest" if fav_is_home else "h_rest", 1)
        fav_b2b = bool(m_meta.get("h_b2b" if fav_is_home else "a_b2b", False))
        fav_3in4 = bool(m_meta.get("h_3in4" if fav_is_home else "a_3in4", False))
        dog_tri = m_meta.get("away_tri" if fav_is_home else "home_tri", "OPP")
        fav_top_q = m_meta.get("h_top_q" if fav_is_home else "a_top_q", [])
        fav_top_out = m_meta.get("h_top_out" if fav_is_home else "a_top_out", [])

        live_reasons = evaluate_sides_safety_gates(
            fav_is_road=not fav_is_home,
            fav_b2b=fav_b2b,
            fav_3in4=fav_3in4,
            dog_rest=dog_rest,
            dog_tri=dog_tri,
            fav_top_q=fav_top_q,
            fav_top_out=fav_top_out,
            fav_trend=odds_res["ml_trend_dir"],
            fav_open=odds_res["avg_ml_open"],
            fav_cdn_curr=odds_res["cdn_ml_curr"],
            fav_spread=odds_res["fav_avg_spread"],
            fav_open_spread=odds_res["fav_open_spread"],
            has_side_in_window=bool(odds_res["qual_tickets"]),
            fav_cdn_spread_curr=odds_res["cdn_sp_curr"],
        )
        if live_reasons:
            print(f"⚠️ REJECTED BY SIDES SAFETY GATES {matchup_str} [ID: {gid}]: {'; '.join(live_reasons)}")
            continue

        ff_fav = blend_four_factors(ff_curr, ff_prev, sc_curr, sc_prev, fav_id)
        ff_dog = blend_four_factors(ff_curr, ff_prev, sc_curr, sc_prev, dog_id)

        fav_name = ff_fav.get("team_name", "Favorite")

        fav_st_net = blend_league_centered_unit_stat(st_curr, st_prev, fav_id, lg_st_curr, lg_st_prev, col="NET_RATING", default_val=0.0)
        dog_st_net = blend_league_centered_unit_stat(st_curr, st_prev, dog_id, lg_st_curr, lg_st_prev, col="NET_RATING", default_val=0.0)
        fav_bn_net = blend_league_centered_unit_stat(bn_curr, bn_prev, fav_id, lg_bn_curr, lg_bn_prev, col="NET_RATING", default_val=0.0)
        dog_bn_net = blend_league_centered_unit_stat(bn_curr, bn_prev, dog_id, lg_bn_curr, lg_bn_prev, col="NET_RATING", default_val=0.0)
        bench_diff = fav_bn_net - dog_bn_net

        # Margin Consistency (Empirical-Bayes shrunk Game-to-game Margin SD)
        fav_sd, fav_med = compute_game_margin_stats(games_curr, fav_id)
        dog_sd, dog_med = compute_game_margin_stats(games_curr, dog_id)

        # Clutch stats
        fav_cl_net = float(clutch_df.loc[fav_id]["NET_RATING"]) if not clutch_df.empty and fav_id in clutch_df.index else 0.0
        dog_cl_net = float(clutch_df.loc[dog_id]["NET_RATING"]) if not clutch_df.empty and dog_id in clutch_df.index else 0.0
        fav_cl_ft = float(clutch_base.loc[fav_id]["FT_PCT"]) * 100 if not clutch_base.empty and fav_id in clutch_base.index else 78.0
        dog_cl_ft = float(clutch_base.loc[dog_id]["FT_PCT"]) * 100 if not clutch_base.empty and dog_id in clutch_base.index else 78.0

        poss_edge = (ff_fav["possession_margin"] - ff_dog["possession_margin"]) * 100 if ff_fav and ff_dog else 0.0
        efg_diff = (ff_fav["efg"] - ff_dog["efg"]) * 100 if ff_fav and ff_dog else 0.0
        tov_adv = (ff_dog["tov"] - ff_fav["tov"]) * 100 if ff_fav and ff_dog else 0.0
        oreb_adv = (ff_fav["oreb"] - ff_dog["oreb"]) * 100 if ff_fav and ff_dog else 0.0

        # Grounded Market-Anchored Fair Margin Calculation
        tq_fav = m_meta.get("tq_h" if fav_is_home else "tq_a", {})
        tq_dog = m_meta.get("tq_a" if fav_is_home else "tq_h", {})
        if not tq_fav or not tq_dog:
            if tq_fallback is None:
                adv_prev = safe_set_index(nba.league_team_stats(season=prev_s, measure_type="Advanced"), "TEAM_ID")
                adv_l10 = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Advanced", last_n_games=10), "TEAM_ID")
                tq_fallback = compute_team_quality_map(adv_curr_cache, adv_prev, adv_l10)
            tq_fav = tq_fav or tq_fallback.get(fav_id, {})
            tq_dog = tq_dog or tq_fallback.get(dog_id, {})

        eff_net_diff = _meta_float(tq_fav, "eff_net", 0.0) - _meta_float(tq_dog, "eff_net", 0.0)
        pace_game = (_meta_float(tq_fav, "eff_pace", 99.5) + _meta_float(tq_dog, "eff_pace", 99.5)) / 2.0
        hca = 2.0 if fav_is_home else -2.0

        # Continuous rest impact: +/- 0.4 pts per day of rest advantage/disadvantage, capped at +/- 1.6 pts
        rest_adj = compute_sides_rest_adj(fav_rest, dog_rest, fav_3in4)

        fav_out = m_meta.get("h_out" if fav_is_home else "a_out", []) or []
        fav_q = m_meta.get("h_q" if fav_is_home else "a_q", []) or []
        dog_out = m_meta.get("a_out" if fav_is_home else "h_out", []) or []
        fav_inj_ded = compute_active_share_injury_delta(fav_out + fav_q, _meta_int(tq_fav, "gp", 10))
        dog_inj_ded = compute_active_share_injury_delta(dog_out, _meta_int(tq_dog, "gp", 10))
        net_inj_adj = dog_inj_ded - fav_inj_ded

        raw_model_margin = eff_net_diff * (pace_game / 100.0) + hca + rest_adj + net_inj_adj
        market_implied_margin = float(
            odds_res.get(
                "mu_mkt_margin",
                -float(odds_res["fav_avg_spread"])
                if odds_res["fav_avg_spread"] != 0
                else float(norm.ppf(np.clip(odds_res["devig_2way_p"], 0.05, 0.95)) * SIGMA_MARGIN),
            )
        )
        raw_edge = np.clip(raw_model_margin - market_implied_margin, -10.0, 10.0)
        shrunk_edge = 0.25 * raw_edge
        anchored_fair_margin = market_implied_margin + shrunk_edge

        # Evaluate EVERY qualifying Favorite ticket in [1.45, 1.61] with variance/starter/clutch structural weights
        scored_tickets = []
        st_diff = fav_st_net - dog_st_net
        cl_diff = fav_cl_net - dog_cl_net
        for t in odds_res["qual_tickets"]:
            st = evaluate_ticket(t, anchored_fair_margin, market_implied_margin, odds_res["devig_2way_p"])
            t_score = (
                st["cover_equity_pct"] * 2.5
                + st["ev_pct"] * 1.5
                + (st["model_p"] - 0.60) * 8.0
                + poss_edge * 0.15
                + min(1.5, max(-1.5, bench_diff * 0.10))
                + min(1.5, max(-1.5, st_diff * 0.08))
                + min(1.0, max(-1.0, cl_diff * 0.05))
                - max(0.0, fav_sd - 14.5) * 0.25
            )
            st["ticket_score"] = t_score
            st["matchup"] = matchup_str
            st["date_wat"] = date_wat
            st["time_wat"] = time_wat
            st["fav_name"] = fav_name
            st["rank_idx"] = rank_idx
            st["anchored_fair_margin"] = anchored_fair_margin
            st["raw_model_margin"] = raw_model_margin
            st["ml_trend"] = odds_res["ml_trend"]
            st["sp_trend"] = odds_res["sp_trend"]
            st["poss_edge"] = poss_edge
            st["bench_diff"] = bench_diff
            st["fav_st_net"] = fav_st_net
            st["fav_bn_net"] = fav_bn_net
            st["fav_cl_net"] = fav_cl_net
            scored_tickets.append(st)
            all_candidate_tickets.append(st)

        scored_tickets.sort(
            key=lambda x: (1 if x["cover_equity_pct"] > 0 else 0, x["ticket_score"], x["ev_pct"], x["cover_equity_pct"], x["model_p"]),
            reverse=True,
        )
        num_candidates += 1

        print("-" * 94)
        print(f"🔍 CANDIDATE #{rank_idx}: {matchup_str} ({date_wat} {time_wat}) [ID: {gid}]")
        print("-" * 94)
        print(f"1. FOOTBALL.COM ODDS & FULL FAVORITE SPREAD LADDER AUDIT (Target Window: {ODDS_MIN:.2f} - {ODDS_MAX:.2f}):")
        print(f"   Favored Team: {fav_name} ({odds_res['fav_side'].upper()})")
        print(f"   2-Way Moneyline: {odds_res['ml_source']} {odds_res['avg_ml_odds']:.3f} (CDN Open: {odds_res['avg_ml_open']:.3f}) | {odds_res['ml_trend']} | Devig Win%: {odds_res['devig_2way_p']*100:.1f}%")
        print(f"   Main Handicap:   {odds_res['sp_source']} {odds_res['fav_avg_spread']:+.1f} (CDN Open: {odds_res['fav_open_spread']:+.1f}) | {odds_res['sp_trend']} | Devig Cover%: {odds_res['devig_spread_p']*100:.1f}%")

        if odds_res["all_fav_2way"]:
            print("   [Football.com 2-Way Match Winner]:")
            for b in odds_res["all_fav_2way"]:
                in_w = f"✅ [IN {ODDS_MIN:.2f}-{ODDS_MAX:.2f}]" if ODDS_MIN <= b["odds_num"] <= ODDS_MAX else "  [OUTSIDE]"
                op_s = f"{b['open_odds_num']:.3f}" if pd.notna(b["open_odds_num"]) else "N/A"
                print(f"     - {b['book']:<14} | Winner (incl. OT)       | Odds: {b['odds_num']:.3f} (CDN Open: {op_s}, Trend: {b['odds_trend']}) {in_w}")

        if odds_res["all_fav_spread"]:
            print(f"   [Football.com Favorite Handicap Ladder Around {ODDS_MIN:.2f}-{ODDS_MAX:.2f} + Main Line]:")
            for b in odds_res["all_fav_spread"]:
                in_w = f"✅ [IN {ODDS_MIN:.2f}-{ODDS_MAX:.2f}]" if ODDS_MIN <= b["odds_num"] <= ODDS_MAX else "  [OUTSIDE]"
                print(f"     - {b['book']:<14} | {b['market']:<23} | Odds: {b['odds_num']:.3f} (Devig Cover%: {b['mkt_devig_p']*100:.1f}%, Trend: {b['odds_trend']}) {in_w}")

        if scored_tickets:
            print(f"\n   [ALL {len(scored_tickets)} QUALIFYING FOOTBALL.COM FAVORITE LINES IN {ODDS_MIN:.2f} - {ODDS_MAX:.2f} FOR {matchup_str}]:")
            for idx_t, st in enumerate(scored_tickets, start=1):
                print(
                    f"     #{idx_t} {fav_name} {st['market']:<18} | Football.com @ {st['odds_num']:.3f} (Break-Even: {st['be_prob']*100:.1f}%) | "
                    f"Buffer: {st['buffer_pts']:+.2f}p | Mkt Cover%: {st['mkt_devig_p']*100:.1f}% -> Model Cover%: {st['model_p']*100:.1f}% | "
                    f"Equity: {st['cover_equity_pct']:+.1f}% | EV: {st['ev_pct']:+.2f}% | Score: {st['ticket_score']:+.2f}"
                )

        print(f"\n2. FOUR FACTORS & SHOT-VARIANCE PROFILE (Blended GP={ff_fav.get('gp', 0)}):")
        f_efg = ff_fav.get("efg", 0.54) * 100
        d_efg = ff_dog.get("efg", 0.54) * 100
        f_fta = ff_fav.get("fta", 0.25)
        d_fta = ff_dog.get("fta", 0.25)
        f_tov = ff_fav.get("tov", 0.14) * 100
        d_tov = ff_dog.get("tov", 0.14) * 100
        f_orb = ff_fav.get("oreb", 0.25) * 100
        d_orb = ff_dog.get("oreb", 0.25) * 100
        f_3pt = ff_fav.get("pct_pts_3pt", 0.35) * 100
        print(f"   EFG%: Fav {f_efg:.1f}% vs Dog {d_efg:.1f}% ({efg_diff:+.1f}%) | FTA Rate: Fav {f_fta:.3f} vs Dog {d_fta:.3f}")
        print(f"   TOV%: Fav {f_tov:.1f}% vs Dog {d_tov:.1f}% (Turnover Adv: {tov_adv:+.1f}%) | OREB%: Fav {f_orb:.1f}% vs Dog {d_orb:.1f}% ({oreb_adv:+.1f}%)")
        print(f"   3PT Scoring Reliance: Fav {f_3pt:.1f}% of pts from 3PT | Net Possession Edge: {poss_edge:+.2f}%")

        print("\n3. STARTING 5 vs. BENCH UNIT STABILITY (CENTERED VS. LG AVG):")
        print(f"   Starters Net Rtg: Fav {fav_st_net:+.1f} vs Dog {dog_st_net:+.1f} (Diff: {fav_st_net - dog_st_net:+.1f})")
        print(f"   Bench Net Rtg:    Fav {fav_bn_net:+.1f} vs Dog {dog_bn_net:+.1f} (Bench Diff: {bench_diff:+.1f})")

        print("\n4. MARGIN CONSISTENCY, CLUTCH EXECUTION & GROUNDED PROJECTION:")
        print(f"   Game Margin SD: Fav {fav_sd:.1f} pts (Median {fav_med:+.1f}) | Dog {dog_sd:.1f} pts (Median {dog_med:+.1f})")
        print(f"   Clutch (Last 5m <=5p): Fav Net {fav_cl_net:+.1f} (FT% {fav_cl_ft:.1f}%) | Dog Net {dog_cl_net:+.1f} (FT% {dog_cl_ft:.1f}%)")
        print(f"   Grounded Margin: Raw Model {raw_model_margin:+.2f} pts (Active-Share Inj Adj: {net_inj_adj:+.2f} pts, Rest Adj: {rest_adj:+.2f} pts) -> Market-Anchored Fair Margin: {anchored_fair_margin:+.2f} pts\n")

    print("=" * 94)
    print(f"📊 PILLAR 1 FULL MARKDOWN TABLE: ALL FOOTBALL.COM FAVORITE LINES IN {ODDS_MIN:.2f} - {ODDS_MAX:.2f} ({num_candidates} QUALIFIED MATCHES)")
    print("=" * 94)
    if all_candidate_tickets:
        all_candidate_tickets.sort(
            key=lambda x: (1 if x["cover_equity_pct"] > 0 else 0, x["ticket_score"], x["ev_pct"], x["cover_equity_pct"], x["model_p"]),
            reverse=True,
        )
        print("| Rank | Matchup | Favorite & Line (Football.com) | Odds (Break-Even) | Main Spread / CDN Trend | Fair Margin (Buffer) | Mkt Devig% | Model Cover% | Cover Equity | Anchored EV | Composite Score |")
        print("| :---: | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for idx_all, tk in enumerate(all_candidate_tickets, start=1):
            print(
                f"| **#{idx_all}** | **{tk['matchup']}** | **{tk['fav_name']} {tk['market']}** | **{tk['odds_num']:.2f}** ({tk['be_prob']*100:.1f}%) | "
                f"{tk['sp_trend']} | {tk['anchored_fair_margin']:+.2f}p (**{tk['buffer_pts']:+.2f}p**) | {tk['mkt_devig_p']*100:.1f}% | "
                f"**{tk['model_p']*100:.1f}%** | **{tk['cover_equity_pct']:+.1f}%** | **{tk['ev_pct']:+.2f}%** | **{tk['ticket_score']:+.2f}** |"
            )
    else:
        print(f"No qualifying Football.com Favorite lines found inside {ODDS_MIN:.2f} - {ODDS_MAX:.2f}.")

    print("\n" + "=" * 94)
    print(f"🏆 STAGE 2 HEAD-TO-HEAD ELIMINATION & FINAL VERDICT (ALL {len(all_candidate_tickets)} LINES CONSIDERED | {ODDS_MIN:.2f} - {ODDS_MAX:.2f} ODDS)")
    print("=" * 94)

    if not all_candidate_tickets:
        print(f"🛑 PASS / NO BET: None of the qualified Stage 1 candidates has a qualifying play inside [{ODDS_MIN:.2f} - {ODDS_MAX:.2f}].")
        return

    bt = all_candidate_tickets[0]

    if bt["cover_equity_pct"] <= 0.0:
        print(
            f"🛑 PASS / NO BET: None of the {len(all_candidate_tickets)} available Football.com Favorite lines across {num_candidates} qualified candidates holds positive cover equity in [{ODDS_MIN:.2f} - {ODDS_MAX:.2f}].\n"
            f"   Closest candidate: {bt['matchup']} — {bt['fav_name']} {bt['market']} @ {bt['odds_num']:.2f} "
            f"(Model Cover%: {bt['model_p']*100:.1f}% vs Market: {bt['mkt_devig_p']*100:.1f}%, Equity: {bt['cover_equity_pct']:+.1f}%, EV: {bt['ev_pct']:+.2f}%)."
        )
    else:
        verdict_tag = "CROWNED SINGLE LOWEST-VARIANCE PLAY" if bt["ev_pct"] > 0 else "CROWNED POSITIVE-EQUITY PLAY (BELOW FULL VIG HURDLE)"
        print(f"\n### 👑 {verdict_tag} ({ODDS_MIN:.2f} - {ODDS_MAX:.2f} ODDS)")
        print(f"* **Matchup:** {bt['matchup']} ({bt['date_wat']} {bt['time_wat']})")
        print(f"* **Official Ticket:** **{bt['fav_name']} — {bt['market']}**")
        print(f"* **Book & Decimal Odds:** **Football.com @ {bt['odds_num']:.2f}** (Break-Even: {bt['be_prob']*100:.1f}%)")
        print(f"* **Market-Anchored Fair Margin:** **{bt['anchored_fair_margin']:+.2f} pts** (Raw Model: {bt['raw_model_margin']:+.2f} pts | Cover Buffer: **{bt['buffer_pts']:+.2f} pts**)")
        print(f"* **Win / Cover Probability:** **{bt['model_p']*100:.1f}%** (Football.com Devigged: {bt['mkt_devig_p']*100:.1f}%) | **Cover Equity: {bt['cover_equity_pct']:+.1f}%** | **Anchored EV: {bt['ev_pct']:+.2f}%**")
        print(f"* **Line Movement:** 2-Way {bt['ml_trend']} | Main Spread {bt['sp_trend']}")
        print(f"* **Structural Profile:** Four Factors Poss Edge {bt['poss_edge']:+.2f}% | Starters Net {bt['fav_st_net']:+.1f} / Bench Net {bt['fav_bn_net']:+.1f} (Bench Diff {bt['bench_diff']:+.1f}) | Clutch Net {bt['fav_cl_net']:+.1f}")

    if len(all_candidate_tickets) > 1:
        print(f"\n### ❌ ELIMINATED QUALIFYING FAVORITE LINES IN {ODDS_MIN:.2f} - {ODDS_MAX:.2f} ({len(all_candidate_tickets) - 1} OTHER LINES CONSIDERED):")
        for idx_elim, r_bt in enumerate(all_candidate_tickets[1:], start=2):
            print(
                f"* **#{idx_elim} {r_bt['matchup']} — {r_bt['fav_name']} {r_bt['market']} @ {r_bt['odds_num']:.2f} (Football.com):** "
                f"Composite Score {r_bt['ticket_score']:+.2f} (vs #{1} {bt['ticket_score']:+.2f}) | "
                f"Fair Margin: {r_bt['anchored_fair_margin']:+.2f}p (Buffer: {r_bt['buffer_pts']:+.2f}p) | "
                f"Model Cover%: {r_bt['model_p']*100:.1f}% vs Mkt Devig%: {r_bt['mkt_devig_p']*100:.1f}% "
                f"(Cover Equity: {r_bt['cover_equity_pct']:+.1f}%, EV: {r_bt['ev_pct']:+.2f}%)"
            )
    print("=" * 94)


def run_stage2():
    parser = argparse.ArgumentParser(description="Stage 2 Deep-Dive Audit Engine (Dual-Mode: totals default / sides preserved)")
    parser.add_argument(
        "--mode",
        choices=["totals", "sides"],
        default="totals",
        help="Audit mode: 'totals' (default, Top 2 Match Total Overs/Unders in 1.45-1.55) or 'sides' (Top 1 Winner/Spread in 1.45-1.61)",
    )
    parser.add_argument(
        "--totals-side",
        choices=["both", "over", "under"],
        default="both",
        help="Totals direction filter for --mode totals: 'both' (default), 'over', or 'under'",
    )
    parser.add_argument("games", nargs="*", help="Optional game IDs to audit")
    args = parser.parse_args()

    if args.mode == "sides":
        run_stage2_sides(args.games)
    else:
        run_stage2_totals(args.games, totals_side=args.totals_side)


if __name__ == "__main__":
    run_stage2()
