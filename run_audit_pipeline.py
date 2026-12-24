import argparse
import json
import math
import sys

import numpy as np
import pandas as pd

from nba_toolkit import NBAClient, current_season, previous_season
from pipeline_common import (  # noqa: F401
    ODDS_MAX,
    ODDS_MAX_TOTALS,
    ODDS_MIN,
    ODDS_MIN_TOTALS,
    SIGMA_MARGIN,
    TOP_PLAYER_K_ROOKIE,
    TOP_PLAYER_K_VET,
    TOP_PLAYER_MAX_INACTIVE_DAYS,
    TOP_PLAYER_MIN_WEIGHT,
    TOP_PLAYER_REHAB_MIN_TEAM_GP,
    TOP_PLAYER_ZERO_GP_MAX_TEAM_GP,
    _filter_team_injuries,
    _find_player_entry,
    _latest_team_for_group,
    _player_raw_score,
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
    compute_rest_from_dates,
    compute_rest_total_adj,
    compute_sides_rest_adj,
    compute_team_quality_map,
    evaluate_sides_safety_gates,
    evaluate_totals_safety_gates,
    infer_favorite_from_spread,
    lookup_player_stats,
    normalize_player_name,
    parse_injuries_for_team,
    resolve_fc_side_opening_fallback,
    safe_set_index,
    sanitize_json_payload,
    select_fc_main_spread_row,
    select_fc_main_total_row,
)


def fmt_inj(out_list: list[dict], q_list: list[dict]) -> str:
    """Format OUT and Questionable injury lists concisely (top 3 by PPG desc, then MPG desc)."""
    def _safe_num(val) -> float:
        if val is None:
            return -1.0
        try:
            f = float(val)
            return f if math.isfinite(f) else -1.0
        except (TypeError, ValueError):
            return -1.0

    def _rank_key(p: dict) -> tuple[float, float, str]:
        return (-_safe_num(p.get("ppg")), -_safe_num(p.get("mpg")), str(p.get("name", "")))

    def _fmt_group(items: list[dict] | None) -> str:
        if not items:
            return "None"
        ranked = sorted(items, key=_rank_key)
        shown = ", ".join(f"{p.get('name', 'Unknown')} ({p.get('ppg', 0.0)}p)" for p in ranked[:3])
        extra = len(ranked) - 3
        return f"{shown} (+{extra} more)" if extra > 0 else shown

    return f"OUT: {_fmt_group(out_list)} | Q: {_fmt_group(q_list)}"


def run_stage1(mode: str | None = None, totals_side: str | None = None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if mode is None or totals_side is None:
        parser = argparse.ArgumentParser(description="Stage 1 Pre-Game Slate Audit Pipeline")
        parser.add_argument(
            "--mode",
            choices=["totals", "sides"],
            default="totals",
            help="Pipeline mode: 'totals' (default, 1.45-1.55 Match Total Overs/Unders) or 'sides' (1.45-1.61 Winner/Spread)",
        )
        parser.add_argument(
            "--totals-side",
            choices=["both", "over", "under"],
            default="both",
            help="Totals direction filter for --mode totals: 'both' (default), 'over', or 'under'",
        )
        args, _ = parser.parse_known_args()
        if mode is None:
            mode = args.mode
        if totals_side is None:
            totals_side = args.totals_side

    totals_side = str(totals_side or "both").strip().lower()
    side_suffix = f" | SIDE: {totals_side.upper()}" if mode == "totals" else ""
    print(f"=== STARTING PRE-GAME AUDIT PIPELINE (MODE: {mode.upper()}{side_suffix}) ===")
    nba = NBAClient()
    curr_s = current_season()
    prev_s = previous_season()
    print(f"Season: current={curr_s}, previous={prev_s}")

    # 1. SCHEDULE & LIVE ODDS (Primary: Football.com | Background Movement Anchor: NBA CDN)
    print("\n[Step 1] Fetching schedule, Football.com odds, and NBA CDN opening-line anchor...")
    ug = nba.upcoming_games(days=2, tz="WAT")
    fc_df = nba.football_com_odds()
    odds_df = nba.live_odds()

    fc_matched_gids = set()
    if not fc_df.empty and not ug.empty and {"away_tri", "home_tri", "start_time_utc"}.issubset(fc_df.columns):
        for _, g_row in ug.iterrows():
            a_t, h_t = g_row["matchup"].split(" @ ")
            sub_fc = fc_df[(fc_df["away_tri"] == a_t) & (fc_df["home_tri"] == h_t)]
            if not sub_fc.empty:
                dt_diff = (sub_fc["start_time_utc"] - g_row["timestamp_utc"]).abs().dt.total_seconds()
                if (dt_diff < 43200).any():
                    fc_matched_gids.add(g_row["game_id"])

    valid_game_ids = (
        fc_matched_gids
        if fc_matched_gids
        else (set(odds_df["gameId"].unique()) if not odds_df.empty and "gameId" in odds_df.columns else set())
    )
    slate_games = (
        ug[ug["game_id"].isin(valid_game_ids)].copy().reset_index(drop=True)
        if not ug.empty and "game_id" in ug.columns
        else pd.DataFrame()
    )
    print(f"Total upcoming games with live Football.com odds: {len(slate_games)}")

    # 2. ADAPTIVE TEAM QUALITY
    print("\n[Step 2] Fetching team stats & computing adaptive ratings...")
    stats_curr = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Advanced"), "TEAM_ID")
    stats_prev = safe_set_index(nba.league_team_stats(season=prev_s, measure_type="Advanced"), "TEAM_ID")
    stats_l10 = safe_set_index(nba.league_team_stats(season=curr_s, measure_type="Advanced", last_n_games=10), "TEAM_ID")
    lg_avg_ortg = float(stats_curr["OFF_RATING"].mean()) if not stats_curr.empty and "OFF_RATING" in stats_curr.columns else 114.5
    team_quality = compute_team_quality_map(stats_curr, stats_prev, stats_l10)

    # 3. REST & SCHEDULE FATIGUE
    print("\n[Step 3] Fetching games schedule & computing rest days...")
    sched_raw = nba.schedule(raw=True)
    team_schedule_dates = build_team_schedule_dates(sched_raw)

    # 4. LIVE INJURY & LINEUP AUDIT
    print("\n[Step 4] Fetching injuries, lineups, and player game logs...")
    injuries_df = nba.injuries()
    p_logs_curr = nba.all_player_game_logs(season=curr_s)
    p_logs_prev = nba.all_player_game_logs(season=prev_s)

    print("Precomputing player stats lookup tables...")
    player_stats_curr = build_player_stats_lookup(p_logs_curr)
    player_stats_prev = build_player_stats_lookup(p_logs_prev)
    team_last_dates = build_team_last_game_dates(p_logs_curr)
    teams_df = nba.teams()
    tid_to_tri = (
        {int(r["id"]): str(r["abbreviation"]) for _, r in teams_df.iterrows()}
        if teams_df is not None and not teams_df.empty
        else {}
    )
    tri_to_name = (
        {str(r["abbreviation"]): str(r["full_name"]) for _, r in teams_df.iterrows()}
        if teams_df is not None and not teams_df.empty and "full_name" in teams_df.columns
        else {}
    )
    team_gp_by_tri = {}
    if not stats_curr.empty and "GP" in stats_curr.columns:
        for tid_val, s_row in stats_curr.iterrows():
            tri_val = tid_to_tri.get(int(tid_val))
            if tri_val and pd.notna(s_row["GP"]):
                team_gp_by_tri[tri_val] = int(s_row["GP"])
    team_top_players = build_team_top_players(
        p_logs_curr,
        p_logs_prev,
        team_gp_by_tri=team_gp_by_tri,
        top_n=3,
        injuries_df=injuries_df,
    )

    print("\n--- PROCESSING MATCHUPS ---")
    audit_results = []

    for _, g in slate_games.iterrows():
        gid = g["game_id"]
        matchup_str = g["matchup"]
        away_tri, home_tri = matchup_str.split(" @ ")

        g_fc = pd.DataFrame()
        if not fc_df.empty:
            sub_fc = fc_df[(fc_df["away_tri"] == away_tri) & (fc_df["home_tri"] == home_tri)].copy()
            if not sub_fc.empty:
                dt_diff = (sub_fc["start_time_utc"] - g["timestamp_utc"]).abs().dt.total_seconds()
                g_fc = sub_fc[dt_diff < 43200].copy()

        g_odds = odds_df[odds_df["gameId"] == gid] if not odds_df.empty and "gameId" in odds_df.columns else pd.DataFrame()
        if g_fc.empty and g_odds.empty:
            continue

        if not g_fc.empty:
            home_tid = int(g_fc.iloc[0]["home_tid"])
            away_tid = int(g_fc.iloc[0]["away_tid"])
        else:
            home_tid = int(g_odds.iloc[0]["homeTeamId"])
            away_tid = int(g_odds.iloc[0]["awayTeamId"])

        game_dt_et = g["timestamp_utc"].tz_convert("America/New_York").date()

        cdn_agg = aggregate_cdn_odds_for_game(g_odds, power_devig_fn=nba._power_devig)
        home_probs_cdn = cdn_agg["home_probs_cdn"]
        away_probs_cdn = cdn_agg["away_probs_cdn"]
        cdn_ho_curr = cdn_agg["cdn_ho_curr"]
        cdn_ao_curr = cdn_agg["cdn_ao_curr"]
        avg_ho_open = cdn_agg["avg_ho_open"]
        avg_ao_open = cdn_agg["avg_ao_open"]
        cdn_h_spread_curr = cdn_agg["cdn_h_spread_curr"]
        cdn_a_spread_curr = cdn_agg["cdn_a_spread_curr"]
        avg_h_open_spread = cdn_agg["avg_h_open_spread"]
        avg_a_open_spread = cdn_agg["avg_a_open_spread"]

        fc_lines_records = []
        main_total = np.nan
        open_total = np.nan
        main_over_odds = np.nan
        open_over_odds = np.nan
        main_over_devig = 0.5
        main_under_odds = np.nan
        open_under_odds = np.nan
        main_under_devig = 0.5
        total_trend = "flat"
        has_over_in_window = False
        best_window_over_line = np.nan
        best_window_over_odds = np.nan
        best_window_over_devig = np.nan
        has_under_in_window = False
        best_window_under_line = np.nan
        best_window_under_odds = np.nan
        best_window_under_devig = np.nan
        fc_h_sp_devig = 0.5
        fc_a_sp_devig = 0.5
        has_side_in_window = False
        best_window_side_spread = np.nan
        best_window_side_odds = np.nan
        best_window_side_devig = np.nan
        fc_tot = pd.DataFrame()

        if not g_fc.empty:
            fc_2w = g_fc[g_fc["market"] == "2way"] if "market" in g_fc.columns else pd.DataFrame()
            fc_sp = g_fc[g_fc["market"] == "spread"] if "market" in g_fc.columns else pd.DataFrame()
            fc_sp_main = select_fc_main_spread_row(fc_sp)

            if not fc_sp_main.empty:
                avg_h_spread = float(fc_sp_main.iloc[0]["home_spread"])
                avg_a_spread = float(fc_sp_main.iloc[0]["away_spread"])
                raw_h_sp_p = fc_sp_main.iloc[0].get("home_prob_devig", np.nan)
                raw_a_sp_p = fc_sp_main.iloc[0].get("away_prob_devig", np.nan)
                if pd.notna(raw_h_sp_p) and pd.notna(raw_a_sp_p):
                    fc_h_sp_devig = float(raw_h_sp_p)
                    fc_a_sp_devig = float(raw_a_sp_p)
                else:
                    sp_ho = pd.to_numeric(fc_sp_main.iloc[0].get("home_odds"), errors="coerce")
                    sp_ao = pd.to_numeric(fc_sp_main.iloc[0].get("away_odds"), errors="coerce")
                    if pd.notna(sp_ho) and pd.notna(sp_ao) and float(sp_ho) > 1.0 and float(sp_ao) > 1.0:
                        fc_h_sp_devig, fc_a_sp_devig = nba._power_devig(float(sp_ho), float(sp_ao))
                    else:
                        fc_h_sp_devig, fc_a_sp_devig = 0.5, 0.5
            else:
                avg_h_spread = cdn_h_spread_curr
                avg_a_spread = cdn_a_spread_curr

            if not fc_2w.empty:
                avg_ho = float(fc_2w.iloc[0]["home_odds"])
                avg_ao = float(fc_2w.iloc[0]["away_odds"])
                raw_h_2w = fc_2w.iloc[0].get("home_prob_devig", np.nan)
                raw_a_2w = fc_2w.iloc[0].get("away_prob_devig", np.nan)
                if pd.notna(raw_h_2w) and pd.notna(raw_a_2w):
                    p_home_devig = float(raw_h_2w)
                    p_away_devig = float(raw_a_2w)
                elif avg_ho > 1.0 and avg_ao > 1.0:
                    p_home_devig, p_away_devig = nba._power_devig(avg_ho, avg_ao)
                else:
                    p_home_devig, p_away_devig = infer_favorite_from_spread(avg_h_spread)
            elif home_probs_cdn:
                avg_ho = cdn_ho_curr
                avg_ao = cdn_ao_curr
                p_home_devig = float(np.mean(home_probs_cdn))
                p_away_devig = float(np.mean(away_probs_cdn))
            else:
                avg_ho = np.nan
                avg_ao = np.nan
                p_home_devig, p_away_devig = infer_favorite_from_spread(avg_h_spread)

            fav_side_col_sp = "home_spread" if p_home_devig >= 0.5 else "away_spread"
            fav_side_col_od = "home_odds" if p_home_devig >= 0.5 else "away_odds"
            fav_side_col_pr = "home_prob_devig" if p_home_devig >= 0.5 else "away_prob_devig"
            side_window_cands = []
            for _, fl in g_fc.iterrows():
                mkt_name = fl.get("market")
                if mkt_name not in ("2way", "spread"):
                    continue
                od_val = pd.to_numeric(fl.get(fav_side_col_od), errors="coerce")
                if pd.isna(od_val) or not (ODDS_MIN <= float(od_val) <= ODDS_MAX):
                    continue
                sp_val = 0.0 if mkt_name == "2way" else pd.to_numeric(fl.get(fav_side_col_sp), errors="coerce")
                if pd.isna(sp_val):
                    continue
                pr_val = pd.to_numeric(fl.get(fav_side_col_pr), errors="coerce")
                side_window_cands.append((
                    float(sp_val),
                    -float(od_val),
                    float(od_val),
                    float(pr_val) if pd.notna(pr_val) else np.nan,
                ))
            if side_window_cands:
                has_side_in_window = True
                best_sw = max(side_window_cands, key=lambda x: (x[0], x[1]))
                best_window_side_spread = best_sw[0]
                best_window_side_odds = best_sw[2]
                best_window_side_devig = best_sw[3]

            if "market" in g_fc.columns:
                fc_tot = g_fc[g_fc["market"] == "total"].copy()
            if not fc_tot.empty:
                fc_tot_main = select_fc_main_total_row(fc_tot)
                main_total = float(fc_tot_main.iloc[0]["total_line"])
                open_tot_raw = fc_tot_main.iloc[0].get("open_total_line", main_total)
                open_total = float(open_tot_raw) if pd.notna(open_tot_raw) and float(open_tot_raw) > 0 else main_total
                main_over_odds = float(fc_tot_main.iloc[0]["over_odds"])
                open_ov_raw = fc_tot_main.iloc[0].get("open_over_odds", main_over_odds)
                open_over_odds = float(open_ov_raw) if pd.notna(open_ov_raw) and float(open_ov_raw) > 0 else main_over_odds
                raw_main_un = pd.to_numeric(fc_tot_main.iloc[0].get("under_odds"), errors="coerce")
                main_under_odds = float(raw_main_un) if pd.notna(raw_main_un) else np.nan
                open_un_raw = fc_tot_main.iloc[0].get("open_under_odds", main_under_odds)
                open_under_odds = float(open_un_raw) if pd.notna(open_un_raw) and float(open_un_raw) > 0 else main_under_odds
                raw_ov_devig = fc_tot_main.iloc[0].get("over_prob_devig", np.nan)
                if pd.notna(raw_ov_devig):
                    main_over_devig = float(raw_ov_devig)
                else:
                    if pd.notna(main_under_odds) and main_over_odds > 1.0 and float(main_under_odds) > 1.0:
                        main_over_devig, _ = nba._power_devig(main_over_odds, float(main_under_odds))
                    else:
                        main_over_devig = 0.5
                raw_un_devig = fc_tot_main.iloc[0].get("under_prob_devig", np.nan)
                main_under_devig = float(raw_un_devig) if pd.notna(raw_un_devig) else (1.0 - main_over_devig)

                total_trend = classify_total_trend(main_total, open_total, main_over_odds, open_over_odds)

                qual_tot_rows = fc_tot[
                    (fc_tot["over_odds"] >= ODDS_MIN_TOTALS) & (fc_tot["over_odds"] <= ODDS_MAX_TOTALS)
                ].sort_values("total_line", ascending=True)
                if not qual_tot_rows.empty:
                    has_over_in_window = True
                    best_window_over_line = float(qual_tot_rows.iloc[0]["total_line"])
                    best_window_over_odds = float(qual_tot_rows.iloc[0]["over_odds"])
                    bw_devig = qual_tot_rows.iloc[0].get("over_prob_devig", np.nan)
                    if pd.notna(bw_devig):
                        best_window_over_devig = float(bw_devig)
                    else:
                        bw_un = pd.to_numeric(qual_tot_rows.iloc[0].get("under_odds"), errors="coerce")
                        if pd.notna(bw_un) and best_window_over_odds > 1.0 and float(bw_un) > 1.0:
                            best_window_over_devig, _ = nba._power_devig(best_window_over_odds, float(bw_un))

                if "under_odds" in fc_tot.columns:
                    qual_un_rows = fc_tot[
                        (fc_tot["under_odds"] >= ODDS_MIN_TOTALS) & (fc_tot["under_odds"] <= ODDS_MAX_TOTALS)
                    ].sort_values("total_line", ascending=False)
                    if not qual_un_rows.empty:
                        has_under_in_window = True
                        best_window_under_line = float(qual_un_rows.iloc[0]["total_line"])
                        best_window_under_odds = float(qual_un_rows.iloc[0]["under_odds"])
                        bw_un_devig = qual_un_rows.iloc[0].get("under_prob_devig", np.nan)
                        if pd.notna(bw_un_devig):
                            best_window_under_devig = float(bw_un_devig)
                        else:
                            bw_ov = pd.to_numeric(qual_un_rows.iloc[0].get("over_odds"), errors="coerce")
                            if pd.notna(bw_ov) and best_window_under_odds > 1.0 and float(bw_ov) > 1.0:
                                _, best_window_under_devig = nba._power_devig(float(bw_ov), best_window_under_odds)

            def _opt_f(row_obj, col_name: str, default_val=0.0):
                val = row_obj.get(col_name) if hasattr(row_obj, "get") else None
                if val is None or pd.isna(val):
                    return default_val
                try:
                    f = float(val)
                    return f if math.isfinite(f) else default_val
                except (TypeError, ValueError):
                    return default_val

            for _, fl in g_fc.iterrows():
                fc_lines_records.append({
                    "market": fl["market"],
                    "market_desc": fl["market_desc"],
                    "is_main_line": bool(fl["is_main_line"]),
                    "home_spread": _opt_f(fl, "home_spread", 0.0),
                    "away_spread": _opt_f(fl, "away_spread", 0.0),
                    "home_odds": _opt_f(fl, "home_odds", 0.0),
                    "away_odds": _opt_f(fl, "away_odds", 0.0),
                    "home_prob_devig": _opt_f(fl, "home_prob_devig", 0.0),
                    "away_prob_devig": _opt_f(fl, "away_prob_devig", 0.0),
                    "total_line": _opt_f(fl, "total_line", 0.0),
                    "over_odds": _opt_f(fl, "over_odds", 0.0),
                    "under_odds": _opt_f(fl, "under_odds", 0.0),
                    "over_prob_devig": _opt_f(fl, "over_prob_devig", 0.0),
                    "under_prob_devig": _opt_f(fl, "under_prob_devig", 0.0),
                    "open_total_line": _opt_f(fl, "open_total_line", 0.0),
                    "open_over_odds": _opt_f(fl, "open_over_odds", 0.0),
                    "open_under_odds": _opt_f(fl, "open_under_odds", 0.0),
                    "open_home_odds": _opt_f(fl, "open_home_odds", None),
                    "open_away_odds": _opt_f(fl, "open_away_odds", None),
                    "open_home_spread": _opt_f(fl, "open_home_spread", None),
                    "open_away_spread": _opt_f(fl, "open_away_spread", None),
                })
        else:
            avg_ho = cdn_ho_curr
            avg_ao = cdn_ao_curr
            avg_h_spread = cdn_h_spread_curr
            avg_a_spread = cdn_a_spread_curr
            if home_probs_cdn:
                p_home_devig = float(np.mean(home_probs_cdn))
                p_away_devig = float(np.mean(away_probs_cdn))
            else:
                p_home_devig, p_away_devig = infer_favorite_from_spread(avg_h_spread)

        fc_open = resolve_fc_side_opening_fallback(g_fc)
        ref_ho_curr = cdn_ho_curr if pd.notna(cdn_ho_curr) else avg_ho
        ref_ao_curr = cdn_ao_curr if pd.notna(cdn_ao_curr) else avg_ao
        ref_h_spread_curr = cdn_h_spread_curr if pd.notna(cdn_h_spread_curr) else avg_h_spread
        ref_a_spread_curr = cdn_a_spread_curr if pd.notna(cdn_a_spread_curr) else avg_a_spread

        if pd.isna(cdn_ho_curr) and pd.notna(fc_open["fc_open_ho"]):
            avg_ho_open = fc_open["fc_open_ho"]
        if pd.isna(cdn_ao_curr) and pd.notna(fc_open["fc_open_ao"]):
            avg_ao_open = fc_open["fc_open_ao"]
        if pd.isna(cdn_h_spread_curr) and pd.notna(fc_open["fc_open_h_spread"]):
            avg_h_open_spread = fc_open["fc_open_h_spread"]
        if pd.isna(cdn_a_spread_curr) and pd.notna(fc_open["fc_open_a_spread"]):
            avg_a_open_spread = fc_open["fc_open_a_spread"]

        if pd.isna(avg_ho_open):
            avg_ho_open = ref_ho_curr
        if pd.isna(avg_ao_open):
            avg_ao_open = ref_ao_curr
        if pd.isna(avg_h_open_spread):
            avg_h_open_spread = ref_h_spread_curr
        if pd.isna(avg_a_open_spread):
            avg_a_open_spread = ref_a_spread_curr

        if pd.notna(ref_ho_curr) and pd.notna(avg_ho_open):
            h_trend = "up" if (ref_ho_curr - avg_ho_open) > 0.02 else ("down" if (ref_ho_curr - avg_ho_open) < -0.02 else "flat")
        else:
            h_trend = "flat"

        if pd.notna(ref_ao_curr) and pd.notna(avg_ao_open):
            a_trend = "up" if (ref_ao_curr - avg_ao_open) > 0.02 else ("down" if (ref_ao_curr - avg_ao_open) < -0.02 else "flat")
        else:
            a_trend = "flat"

        tq_h = team_quality.get(home_tid, {})
        tq_a = team_quality.get(away_tid, {})
        eff_net_diff_h = tq_h.get("eff_net", 0.0) - tq_a.get("eff_net", 0.0)

        h_rest, h_b2b, h_3in4 = compute_rest_from_dates(team_schedule_dates, home_tri, game_dt_et)
        a_rest, a_b2b, a_3in4 = compute_rest_from_dates(team_schedule_dates, away_tri, game_dt_et)
        rest_diff_h = h_rest - a_rest

        h_inj = _filter_team_injuries(injuries_df, home_tri, tri_to_name.get(home_tri, ""))
        a_inj = _filter_team_injuries(injuries_df, away_tri, tri_to_name.get(away_tri, ""))
        h_out, h_q = parse_injuries_for_team(
            h_inj,
            home_tri,
            player_stats_curr,
            player_stats_prev,
            ref_date=team_last_dates.get(home_tri),
            game_date=game_dt_et,
        )
        a_out, a_q = parse_injuries_for_team(
            a_inj,
            away_tri,
            player_stats_curr,
            player_stats_prev,
            ref_date=team_last_dates.get(away_tri),
            game_date=game_dt_et,
        )

        h_top = team_top_players.get(home_tri, [])[:2]
        a_top = team_top_players.get(away_tri, [])[:2]
        h_top_norm = {normalize_player_name(tp) for tp in h_top}
        a_top_norm = {normalize_player_name(tp) for tp in a_top}

        h_top_q = [p["name"] for p in h_q if normalize_player_name(p["name"]) in h_top_norm]
        a_top_q = [p["name"] for p in a_q if normalize_player_name(p["name"]) in a_top_norm]
        h_top_out = [p["name"] for p in h_out if normalize_player_name(p["name"]) in h_top_norm]
        a_top_out = [p["name"] for p in a_out if normalize_player_name(p["name"]) in a_top_norm]

        # Stage 1 Totals projections aligned 1-to-1 with Stage 2 (conservative directional Q-as-OUT separation)
        sigma_mkt_tot, mu_mkt_total = calibrate_total_sigma_and_mu(fc_tot, main_total, main_over_devig)
        sigma_mkt_tot_under = calibrate_under_sigma(fc_tot, main_total, main_under_devig)
        pace_game = (tq_h.get("eff_pace", 99.5) + tq_a.get("eff_pace", 99.5)) / 2.0
        exp_h_ortg = tq_h.get("eff_off", 114.5) + (tq_a.get("eff_def", 114.5) - lg_avg_ortg)
        exp_a_ortg = tq_a.get("eff_off", 114.5) + (tq_h.get("eff_def", 114.5) - lg_avg_ortg)
        base_matchup_total = (exp_h_ortg + exp_a_ortg) * (pace_game / 100.0)
        rest_total_adj = compute_rest_total_adj(h_rest, a_rest, h_3in4, a_3in4, h_b2b=h_b2b, a_b2b=a_b2b)
        gp_h = int(tq_h.get("gp", 10))
        gp_a = int(tq_a.get("gp", 10))
        h_inj_ded = compute_bilateral_injury_total_deduction(h_out + h_q, gp_h)
        a_inj_ded = compute_bilateral_injury_total_deduction(a_out + a_q, gp_a)
        inj_total_ded = h_inj_ded + a_inj_ded
        inj_total_ded_under = (
            compute_bilateral_injury_total_deduction(h_out, gp_h)
            + compute_bilateral_injury_total_deduction(a_out, gp_a)
        )
        raw_model_total = base_matchup_total + rest_total_adj - inj_total_ded
        raw_model_total_under = base_matchup_total + rest_total_adj - inj_total_ded_under
        if pd.notna(mu_mkt_total):
            anchored_total = mu_mkt_total + 0.25 * float(np.clip(raw_model_total - mu_mkt_total, -12.0, 12.0))
            totals_stage1_edge = anchored_total - mu_mkt_total
            anchored_total_under = mu_mkt_total + 0.25 * float(np.clip(raw_model_total_under - mu_mkt_total, -12.0, 12.0))
            totals_under_stage1_edge = mu_mkt_total - anchored_total_under
        else:
            anchored_total = raw_model_total
            totals_stage1_edge = 0.0
            anchored_total_under = raw_model_total_under
            totals_under_stage1_edge = 0.0
        totals_stage1_buffer = (anchored_total - best_window_over_line) if pd.notna(best_window_over_line) else -99.0
        totals_under_stage1_buffer = (
            (best_window_under_line - anchored_total_under) if pd.notna(best_window_under_line) else -99.0
        )

        ts_val = g.get("timestamp_utc") if hasattr(g, "get") else None
        ts_iso = ts_val.isoformat() if isinstance(ts_val, pd.Timestamp) and pd.notna(ts_val) else None
        audit_results.append({
            "game_id": gid,
            "date_wat": g["date_wat"],
            "time_wat": g["time_wat"],
            "timestamp_utc": ts_iso,
            "matchup": matchup_str,
            "home_tri": home_tri,
            "away_tri": away_tri,
            "home_tid": home_tid,
            "away_tid": away_tid,
            "p_home_devig": p_home_devig,
            "p_away_devig": p_away_devig,
            "avg_ho": avg_ho,
            "avg_ao": avg_ao,
            "avg_ho_open": avg_ho_open,
            "avg_ao_open": avg_ao_open,
            "h_trend": h_trend,
            "a_trend": a_trend,
            "avg_h_spread": avg_h_spread,
            "avg_h_open_spread": avg_h_open_spread,
            "avg_a_spread": avg_a_spread,
            "avg_a_open_spread": avg_a_open_spread,
            "lg_avg_ortg": lg_avg_ortg,
            "main_total": main_total,
            "open_total": open_total,
            "main_over_odds": main_over_odds,
            "open_over_odds": open_over_odds,
            "main_over_devig": main_over_devig,
            "main_under_odds": main_under_odds,
            "open_under_odds": open_under_odds,
            "main_under_devig": main_under_devig,
            "sigma_mkt_tot": sigma_mkt_tot,
            "sigma_mkt_tot_under": sigma_mkt_tot_under,
            "mu_mkt_total": mu_mkt_total,
            "total_trend": total_trend,
            "has_over_in_window": has_over_in_window,
            "best_window_over_line": best_window_over_line,
            "best_window_over_odds": best_window_over_odds,
            "best_window_over_devig": best_window_over_devig,
            "has_under_in_window": has_under_in_window,
            "best_window_under_line": best_window_under_line,
            "best_window_under_odds": best_window_under_odds,
            "best_window_under_devig": best_window_under_devig,
            "fc_h_sp_devig": fc_h_sp_devig,
            "fc_a_sp_devig": fc_a_sp_devig,
            "has_side_in_window": has_side_in_window,
            "best_window_side_spread": best_window_side_spread,
            "best_window_side_odds": best_window_side_odds,
            "best_window_side_devig": best_window_side_devig,
            "pace_game": pace_game,
            "rest_total_adj": rest_total_adj,
            "inj_total_ded": inj_total_ded,
            "inj_total_ded_under": inj_total_ded_under,
            "raw_model_total": raw_model_total,
            "anchored_total": anchored_total,
            "totals_stage1_buffer": totals_stage1_buffer,
            "totals_stage1_edge": totals_stage1_edge,
            "raw_model_total_under": raw_model_total_under,
            "anchored_total_under": anchored_total_under,
            "totals_under_stage1_buffer": totals_under_stage1_buffer,
            "totals_under_stage1_edge": totals_under_stage1_edge,
            "tq_h": tq_h,
            "tq_a": tq_a,
            "eff_net_diff_h": eff_net_diff_h,
            "h_rest": h_rest,
            "a_rest": a_rest,
            "h_b2b": h_b2b,
            "a_b2b": a_b2b,
            "h_3in4": h_3in4,
            "a_3in4": a_3in4,
            "rest_diff_h": rest_diff_h,
            "h_out": h_out,
            "h_q": h_q,
            "a_out": a_out,
            "a_q": a_q,
            "h_top": h_top,
            "a_top": a_top,
            "h_top_q": h_top_q,
            "a_top_q": a_top_q,
            "h_top_out": h_top_out,
            "a_top_out": a_top_out,
            "fc_lines": fc_lines_records,
            "cdn_ho_curr": cdn_ho_curr,
            "cdn_ao_curr": cdn_ao_curr,
            "cdn_h_spread_curr": cdn_h_spread_curr,
            "cdn_a_spread_curr": cdn_a_spread_curr,
        })

    print(f"Processed {len(audit_results)} matchups.")

    # 5. EVALUATE STAGE 1 SAFETY GATES (BOTH TOTALS & SIDES) & SERIALIZE SINGLE SOURCE OF TRUTH
    qualified_games = []
    disqualified_games = []
    qualified_totals_games = []
    disqualified_totals_games = []

    for m in audit_results:
        if m["p_home_devig"] >= 0.5:
            fav_side = "HOME"
            fav_tri = m["home_tri"]
            dog_tri = m["away_tri"]
            fav_odds = m["avg_ho"]
            fav_open = m["avg_ho_open"]
            raw_cdn_ml = m.get("cdn_ho_curr")
            fav_cdn_curr = raw_cdn_ml if raw_cdn_ml is not None and pd.notna(raw_cdn_ml) else fav_odds
            fav_trend = m["h_trend"]
            fav_spread = m["avg_h_spread"]
            raw_cdn_sp = m.get("cdn_h_spread_curr")
            fav_cdn_spread_curr = raw_cdn_sp if raw_cdn_sp is not None and pd.notna(raw_cdn_sp) else fav_spread
            fav_open_spread = m.get("avg_h_open_spread", fav_spread)
            fav_main_spread_devig = m.get("fc_h_sp_devig", 0.5)
            fav_devig = m["p_home_devig"]
            eff_net_adv = m["eff_net_diff_h"]
            fav_tq = m["tq_h"]
            dog_tq = m["tq_a"]
            fav_rest = m["h_rest"]
            dog_rest = m["a_rest"]
            fav_b2b = m["h_b2b"]
            fav_3in4 = m.get("h_3in4", False)
            fav_is_road = False
            fav_top_q = m["h_top_q"]
            fav_top_out = m["h_top_out"]
            fav_out = m["h_out"]
            fav_q = m["h_q"]
            dog_out = m["a_out"]
            dog_q = m["a_q"]
        else:
            fav_side = "AWAY"
            fav_tri = m["away_tri"]
            dog_tri = m["home_tri"]
            fav_odds = m["avg_ao"]
            fav_open = m["avg_ao_open"]
            raw_cdn_ml = m.get("cdn_ao_curr")
            fav_cdn_curr = raw_cdn_ml if raw_cdn_ml is not None and pd.notna(raw_cdn_ml) else fav_odds
            fav_trend = m["a_trend"]
            fav_spread = m["avg_a_spread"]
            raw_cdn_sp = m.get("cdn_a_spread_curr")
            fav_cdn_spread_curr = raw_cdn_sp if raw_cdn_sp is not None and pd.notna(raw_cdn_sp) else fav_spread
            fav_open_spread = m.get("avg_a_open_spread", fav_spread)
            fav_main_spread_devig = m.get("fc_a_sp_devig", 0.5)
            fav_devig = m["p_away_devig"]
            eff_net_adv = -m["eff_net_diff_h"]
            fav_tq = m["tq_a"]
            dog_tq = m["tq_h"]
            fav_rest = m["a_rest"]
            dog_rest = m["h_rest"]
            fav_b2b = m["a_b2b"]
            fav_3in4 = m.get("a_3in4", False)
            fav_is_road = True
            fav_top_q = m["a_top_q"]
            fav_top_out = m["a_top_out"]
            fav_out = m["a_out"]
            fav_q = m["a_q"]
            dog_out = m["h_out"]
            dog_q = m["h_q"]

        has_side_in_window = bool(m.get("has_side_in_window", False))
        best_window_side_spread = m.get("best_window_side_spread")
        best_window_side_odds = m.get("best_window_side_odds")

        reasons = evaluate_sides_safety_gates(
            fav_is_road=fav_is_road,
            fav_b2b=fav_b2b,
            fav_3in4=fav_3in4,
            dog_rest=dog_rest,
            dog_tri=dog_tri,
            fav_top_q=fav_top_q,
            fav_top_out=fav_top_out,
            fav_trend=fav_trend,
            fav_open=fav_open,
            fav_cdn_curr=fav_cdn_curr,
            fav_spread=fav_spread,
            fav_open_spread=fav_open_spread,
            has_side_in_window=has_side_in_window,
            fav_cdn_spread_curr=fav_cdn_spread_curr,
        )

        # Stage 1 Sides grounded margin aligned 1-to-1 with Stage 2 (asymmetric Q-as-OUT buffer)
        sigma_mkt_margin, mu_mkt_margin = calibrate_margin_sigma_and_mu(
            fav_spread, fav_devig, fav_main_spread_devig
        )
        rest_sides_adj = compute_sides_rest_adj(fav_rest, dog_rest, fav_3in4)
        fav_inj_ded_sides = compute_active_share_injury_delta(fav_out + fav_q, int(fav_tq.get("gp", 10)))
        dog_inj_ded_sides = compute_active_share_injury_delta(dog_out, int(dog_tq.get("gp", 10)))
        net_inj_sides_adj = dog_inj_ded_sides - fav_inj_ded_sides
        hca_sides = 2.0 if fav_side == "HOME" else -2.0
        raw_model_margin = (
            eff_net_adv * (float(m.get("pace_game", 99.5)) / 100.0)
            + hca_sides
            + rest_sides_adj
            + net_inj_sides_adj
        )
        sides_stage1_edge = 0.25 * float(np.clip(raw_model_margin - mu_mkt_margin, -10.0, 10.0))
        anchored_fair_margin = mu_mkt_margin + sides_stage1_edge
        sides_stage1_buffer = (
            (anchored_fair_margin + float(best_window_side_spread))
            if has_side_in_window and best_window_side_spread is not None and pd.notna(best_window_side_spread)
            else -99.0
        )

        home_tri = m["home_tri"]
        away_tri = m["away_tri"]
        totals_gate_common = dict(
            home_tri=home_tri,
            away_tri=away_tri,
            h_top_out=m["h_top_out"],
            h_top_q=m["h_top_q"],
            a_top_out=m["a_top_out"],
            a_top_q=m["a_top_q"],
            h_b2b=m["h_b2b"],
            a_b2b=m["a_b2b"],
            h_3in4=m["h_3in4"],
            a_3in4=m["a_3in4"],
            h_rest=m["h_rest"],
            a_rest=m["a_rest"],
            main_h_spread=m["avg_h_spread"],
            total_trend=m["total_trend"],
            open_total=m["open_total"],
            open_over_odds=m["open_over_odds"],
            main_total=m["main_total"],
            main_over_odds=m["main_over_odds"],
            open_under_odds=m["open_under_odds"],
            main_under_odds=m["main_under_odds"],
        )
        reasons_totals_over = evaluate_totals_safety_gates(
            **totals_gate_common,
            has_over_in_window=m["has_over_in_window"],
            side="over",
        )
        reasons_totals_under = evaluate_totals_safety_gates(
            **totals_gate_common,
            has_under_in_window=m["has_under_in_window"],
            side="under",
        )

        dq_over = bool(reasons_totals_over)
        dq_under = bool(reasons_totals_under)
        if totals_side == "over":
            is_dq_totals = dq_over
            reasons_totals = list(reasons_totals_over)
        elif totals_side == "under":
            is_dq_totals = dq_under
            reasons_totals = list(reasons_totals_under)
        else:
            is_dq_totals = dq_over and dq_under
            reasons_totals = []
            if is_dq_totals:
                if reasons_totals_over:
                    reasons_totals.append(f"Over: {'; '.join(reasons_totals_over)}")
                if reasons_totals_under:
                    reasons_totals.append(f"Under: {'; '.join(reasons_totals_under)}")

        m["is_disqualified"] = bool(len(reasons) > 0)
        m["disqualification_reasons"] = reasons
        m["is_disqualified_totals_over"] = dq_over
        m["disqualification_reasons_totals_over"] = reasons_totals_over
        m["is_disqualified_totals_under"] = dq_under
        m["disqualification_reasons_totals_under"] = reasons_totals_under
        m["is_disqualified_totals"] = is_dq_totals
        m["disqualification_reasons_totals"] = reasons_totals
        m["fav_side"] = fav_side
        m["fav_tri"] = fav_tri
        m["dog_tri"] = dog_tri
        m["fav_b2b"] = fav_b2b
        m["fav_3in4"] = fav_3in4
        m["fav_rest"] = fav_rest
        m["dog_rest"] = dog_rest
        m["rest_diff"] = fav_rest - dog_rest
        m["sigma_mkt_margin"] = sigma_mkt_margin
        m["mu_mkt_margin"] = mu_mkt_margin
        m["rest_sides_adj"] = rest_sides_adj
        m["net_inj_sides_adj"] = net_inj_sides_adj
        m["raw_model_margin"] = raw_model_margin
        m["anchored_fair_margin"] = anchored_fair_margin
        m["sides_stage1_buffer"] = sides_stage1_buffer
        m["sides_stage1_edge"] = sides_stage1_edge

        fav_inj_str = fmt_inj(fav_out, fav_q)
        dog_inj_str = fmt_inj(dog_out, dog_q)
        h_inj_str = fmt_inj(m["h_out"], m["h_q"])
        a_inj_str = fmt_inj(m["a_out"], m["a_q"])

        row_summary = {
            "game_id": m["game_id"],
            "matchup": m["matchup"],
            "date_wat": m["date_wat"],
            "time_wat": m["time_wat"],
            "fav_tri": fav_tri,
            "dog_tri": dog_tri,
            "fav_side": fav_side,
            "fav_odds": fav_odds,
            "fav_open": fav_open,
            "fav_trend": fav_trend,
            "fav_spread": fav_spread,
            "fav_open_spread": fav_open_spread,
            "fav_devig": fav_devig,
            "eff_net_adv": eff_net_adv,
            "best_window_side_spread": best_window_side_spread,
            "best_window_side_odds": best_window_side_odds,
            "raw_model_margin": raw_model_margin,
            "anchored_fair_margin": anchored_fair_margin,
            "sides_stage1_buffer": sides_stage1_buffer,
            "sides_stage1_edge": sides_stage1_edge,
            "fav_gp": fav_tq.get("gp", 0),
            "fav_l10": fav_tq.get("l10_net", 0.0),
            "rest_diff": fav_rest - dog_rest,
            "fav_b2b": fav_b2b,
            "fav_3in4": fav_3in4,
            "fav_inj_str": fav_inj_str,
            "dog_inj_str": dog_inj_str,
            "reasons": reasons,
        }
        if reasons:
            disqualified_games.append(row_summary)
        else:
            qualified_games.append(row_summary)

        qual_over_ok = totals_side in ("both", "over") and not dq_over
        qual_under_ok = totals_side in ("both", "under") and not dq_under
        side_rank_cands = []
        if qual_over_ok:
            side_rank_cands.append((m["totals_stage1_buffer"], m["totals_stage1_edge"]))
        if qual_under_ok:
            side_rank_cands.append((m["totals_under_stage1_buffer"], m["totals_under_stage1_edge"]))
        best_tot_buf, best_tot_edge = max(side_rank_cands) if side_rank_cands else (-99.0, 0.0)

        tot_summary = {
            "game_id": m["game_id"],
            "matchup": m["matchup"],
            "date_wat": m["date_wat"],
            "time_wat": m["time_wat"],
            "home_tri": home_tri,
            "away_tri": away_tri,
            "main_total": m["main_total"],
            "open_total": m["open_total"],
            "main_over_odds": m["main_over_odds"],
            "main_under_odds": m["main_under_odds"],
            "total_trend": m["total_trend"],
            "qual_over_ok": qual_over_ok,
            "qual_under_ok": qual_under_ok,
            "reasons_over": reasons_totals_over,
            "reasons_under": reasons_totals_under,
            "best_window_over_line": m["best_window_over_line"],
            "best_window_over_odds": m["best_window_over_odds"],
            "best_window_over_devig": m["best_window_over_devig"],
            "best_window_under_line": m["best_window_under_line"],
            "best_window_under_odds": m["best_window_under_odds"],
            "best_window_under_devig": m["best_window_under_devig"],
            "raw_model_total": m["raw_model_total"],
            "anchored_total": m["anchored_total"],
            "totals_stage1_buffer": m["totals_stage1_buffer"],
            "totals_stage1_edge": m["totals_stage1_edge"],
            "raw_model_total_under": m["raw_model_total_under"],
            "anchored_total_under": m["anchored_total_under"],
            "totals_under_stage1_buffer": m["totals_under_stage1_buffer"],
            "totals_under_stage1_edge": m["totals_under_stage1_edge"],
            "best_totals_buffer": best_tot_buf,
            "best_totals_edge": best_tot_edge,
            "pace_game": m["pace_game"],
            "abs_spread": abs(float(m["avg_h_spread"])) if pd.notna(m["avg_h_spread"]) else 99.0,
            "avg_h_spread": m["avg_h_spread"],
            "h_rest": m["h_rest"],
            "a_rest": m["a_rest"],
            "h_b2b": m["h_b2b"],
            "a_b2b": m["a_b2b"],
            "h_inj_str": h_inj_str,
            "a_inj_str": a_inj_str,
            "reasons": reasons_totals,
        }
        if is_dq_totals:
            disqualified_totals_games.append(tot_summary)
        else:
            qualified_totals_games.append(tot_summary)

    with open("audit_intermediate.json", "w", encoding="utf-8") as f:
        json.dump(sanitize_json_payload(audit_results), f, allow_nan=False, indent=2)

    print("Saved audit_intermediate.json successfully.\n")

    if mode == "totals":
        qualified_totals_games.sort(
            key=lambda x: (x["best_totals_buffer"], x["best_totals_edge"], -x["abs_spread"]),
            reverse=True,
        )
        print("=" * 100)
        print(
            f"=== STAGE 1 QUALIFIED TOTALS CANDIDATES ({len(qualified_totals_games)}/{len(audit_results)} "
            f"PASSED BILATERAL GATES | SIDE: {totals_side.upper()}) ==="
        )
        print("=" * 100)
        for i, q in enumerate(qualified_totals_games, 1):
            mt_s = f"{q['main_total']:.1f}" if pd.notna(q["main_total"]) else "N/A"
            op_s = f"{q['open_total']:.1f}" if pd.notna(q["open_total"]) else "N/A"
            sp_s = f"{q['avg_h_spread']:+.1f}" if pd.notna(q["avg_h_spread"]) else "N/A"
            dir_tags = []
            if q["qual_over_ok"]:
                dir_tags.append("OVER")
            if q["qual_under_ok"]:
                dir_tags.append("UNDER")
            dir_str = " + ".join(dir_tags)

            win_parts = []
            if q["qual_over_ok"]:
                bw_l = f"{q['best_window_over_line']:.1f}" if pd.notna(q["best_window_over_line"]) else "N/A"
                bw_o = f"{q['best_window_over_odds']:.2f}" if pd.notna(q["best_window_over_odds"]) else "N/A"
                win_parts.append(f"Over {bw_l} @ {bw_o} (Buf {q['totals_stage1_buffer']:+.1f}p)")
            if q["qual_under_ok"]:
                bw_ul = f"{q['best_window_under_line']:.1f}" if pd.notna(q["best_window_under_line"]) else "N/A"
                bw_uo = f"{q['best_window_under_odds']:.2f}" if pd.notna(q["best_window_under_odds"]) else "N/A"
                win_parts.append(f"Under {bw_ul} @ {bw_uo} (Buf {q['totals_under_stage1_buffer']:+.1f}p)")
            win_str = " | ".join(win_parts)

            proj_parts = []
            if q["qual_over_ok"]:
                proj_parts.append(f"Over Fair: {q['anchored_total']:.1f} (Raw {q['raw_model_total']:.1f})")
            if q["qual_under_ok"]:
                proj_parts.append(f"Under Fair: {q['anchored_total_under']:.1f} (Raw {q['raw_model_total_under']:.1f})")
            proj_str = " | ".join(proj_parts)

            print(
                f"#{i} | {q['matchup']} ({q['date_wat']} {q['time_wat']}) [ID: {q['game_id']}] [{dir_str}]\n"
                f"   Main Total: {mt_s} (Open {op_s}, Trend: {q['total_trend']}) | Main Spread: {sp_s} | Pace: {q['pace_game']:.1f}\n"
                f"   Best 1.45-1.55 Lines: {win_str}\n"
                f"   {proj_str}\n"
                f"   Rest: {q['away_tri']} {q['a_rest']}d (B2B={q['a_b2b']}) @ {q['home_tri']} {q['h_rest']}d (B2B={q['h_b2b']})\n"
                f"   {q['away_tri']} Injuries: {q['a_inj_str']}\n"
                f"   {q['home_tri']} Injuries: {q['h_inj_str']}"
            )
            print("-" * 100)

        if qualified_totals_games:
            all_tot_str = ", ".join(f"#{i} {q['matchup']} [ID: {q['game_id']}]" for i, q in enumerate(qualified_totals_games, 1))
            print(f"🎯 ALL {len(qualified_totals_games)} QUALIFIED CANDIDATES ADVANCING TO STAGE 2 TOTALS AUDIT: {all_tot_str}")

        print(f"\n=== DISQUALIFIED TOTALS MATCHUPS ({len(disqualified_totals_games)}) ===")
        for d in disqualified_totals_games:
            mt_s = f"{d['main_total']:.1f}" if pd.notna(d["main_total"]) else "N/A"
            print(
                f"❌ {d['matchup']} ({d['date_wat']} {d['time_wat']}) | Main Total: {mt_s} -> "
                f"Reasons: {'; '.join(d['reasons'])}"
            )
    else:
        qualified_games.sort(
            key=lambda x: (x["sides_stage1_buffer"], x["sides_stage1_edge"], x["fav_devig"]),
            reverse=True,
        )

        print("=" * 100)
        print(f"=== STAGE 1 QUALIFIED CANDIDATES ({len(qualified_games)}/{len(audit_results)} PASSED SAFETY GATES) ===")
        print("=" * 100)
        for i, q in enumerate(qualified_games, 1):
            sp_s = f"{q['fav_spread']:+.1f}" if pd.notna(q["fav_spread"]) else "N/A"
            fo_s = f"{q['fav_odds']:.3f}" if pd.notna(q["fav_odds"]) else "N/A"
            op_s = f"{q['fav_open']:.3f}" if pd.notna(q["fav_open"]) else "N/A"
            bw_sp = q.get("best_window_side_spread")
            bw_od = q.get("best_window_side_odds")
            bw_lbl = f"{bw_sp:+.1f} @ {bw_od:.2f}" if bw_sp is not None and pd.notna(bw_sp) and bw_od is not None and pd.notna(bw_od) else "N/A"
            print(
                f"#{i} | {q['matchup']} ({q['date_wat']} {q['time_wat']}) [ID: {q['game_id']}]\n"
                f"   Fav: {q['fav_tri']} ({q['fav_side']}) | ML: {fo_s} (Open {op_s}, Trend: {q['fav_trend']}) | "
                f"Spread: {sp_s} | Best {ODDS_MIN:.2f}-{ODDS_MAX:.2f}: {bw_lbl} | Devig Win%: {q['fav_devig']*100:.1f}%\n"
                f"   Raw Model Margin: {q['raw_model_margin']:+.1f} | Anchored Fair Margin: {q['anchored_fair_margin']:+.1f} | Buffer: {q['sides_stage1_buffer']:+.1f}p | "
                f"Eff Net Diff: {q['eff_net_adv']:+.2f} (GP={q['fav_gp']}, L10 Net={q['fav_l10']:+.1f}) | Rest Adv: {q['rest_diff']:+d}d (B2B={q['fav_b2b']})\n"
                f"   {q['fav_tri']} Injuries: {q['fav_inj_str']}\n"
                f"   {q['dog_tri']} Injuries: {q['dog_inj_str']}"
            )
            print("-" * 100)

        if qualified_games:
            all_sides_str = ", ".join(f"#{i} {q['matchup']} [ID: {q['game_id']}]" for i, q in enumerate(qualified_games, 1))
            print(f"🎯 ALL {len(qualified_games)} QUALIFIED CANDIDATES ADVANCING TO STAGE 2 AUDIT: {all_sides_str}")

        print(f"\n=== DISQUALIFIED MATCHUPS ({len(disqualified_games)}) ===")
        for d in disqualified_games:
            fo_s = f"{d['fav_odds']:.3f}" if pd.notna(d["fav_odds"]) else "N/A"
            print(
                f"❌ {d['matchup']} ({d['date_wat']} {d['time_wat']}) | Fav: {d['fav_tri']} ({fo_s}) -> "
                f"Reasons: {'; '.join(d['reasons'])} | {d['fav_tri']} Inj: {d['fav_inj_str']}"
            )


if __name__ == "__main__":
    run_stage1()
