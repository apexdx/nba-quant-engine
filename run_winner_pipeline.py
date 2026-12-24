"""Phase 2 Live CLI: Market-Anchored Symmetric NBA Match Winner & Margin Pipeline + CLV Shadow Logger.

Workflows:
  1. Live 8:30-9:00 PM WAT Slate Run (Full Ranked Board + Top-5 BETs + Shadow Snapshot):
       .venv/bin/python run_winner_pipeline.py
  2. Pre-Tip CLV Snapshot (optional, ~15-60 min before tip):
       .venv/bin/python run_winner_pipeline.py --capture-closing
  3. Next-Day Auto-Grading & Cumulative Shadow Scorecard:
       .venv/bin/python run_winner_pipeline.py --grade
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_toolkit import NBAClient, current_season, previous_season
from pipeline_common import (
    _filter_team_injuries,
    aggregate_cdn_odds_for_game,
    build_player_stats_lookup,
    build_team_schedule_dates,
    compute_rest_from_dates,
    infer_favorite_from_spread,
    parse_injuries_for_team,
    sanitize_json_payload,
    select_fc_main_spread_row,
)
from winner_pipeline import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_LOOKAHEAD_HOURS,
    WINNER_ODDS_MAX,
    WINNER_ODDS_MIN,
    WinnerModelParams,
    anchor_margin_to_market,
    build_live_team_and_player_state,
    calibrate_symmetric_market_margin,
    capture_closing_lines,
    compute_live_team_injury_shock,
    detect_game_flags,
    extract_probable_player_names,
    filter_upcoming_after_wat_cutoff,
    grade_completed_games,
    predict_game_symmetric_margin,
    rank_board_and_select_top5,
    record_slate_snapshot,
    select_match_pick,
)


def _parse_hhmm(val: str) -> tuple[int, int]:
    parts = str(val).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM for --wat-cutoff, got {val!r}")
    return int(parts[0]), int(parts[1])


def _fmt_inj_brief(details: list[dict[str, Any]], key: str, max_items: int = 3) -> str:
    if not details:
        return "None"
    shown = [f"{d['name']} ({d[key]:.1f}p)" for d in details[:max_items]]
    extra = len(details) - max_items
    if extra > 0:
        shown.append(f"+{extra} more")
    return ", ".join(shown)


def _print_scorecard(res: dict[str, Any]) -> None:
    sc = res["scorecard"]
    print("\n" + "=" * 92)
    print(f"PHASE 2 SHADOW & CLV SCORECARD (Newly Graded: {res['newly_graded']} | Total: {sc['n_total']} | Graded: {sc['n_graded']} | Pending: {sc['n_pending']})")
    print("=" * 92)
    if sc["n_graded"] == 0:
        print("  No completed games graded yet.")
        return

    ma = sc["margin_accuracy"]
    print("\n### 1. Live Margin Accuracy Race (Graded Games)")
    print(f"  {'Model':<20} {'MAE':>8} {'RMSE':>8} {'Win%':>8}")
    for k, label in [("market_only", "Market-Only (FC)"), ("market_anchored", "Market-Anchored"), ("standalone_model", "Standalone Model")]:
        m = ma[k]
        print(f"  {label:<20} {m['mae']:>8.3f} {m['rmse']:>8.3f} {m['win_acc_pct']:>7.2f}%")

    print("\n### 2. Betting & CLV Performance by Tier / Risk Slice")
    print(f"  {'Slice':<30} {'N':>4} {'Record':>10} {'Hit%':>7} {'PredP%':>7} {'ROI%':>8} {'Units':>8} {'CLV_Sp':>8} {'CLV_P%':>8}")
    for k, label in [
        ("top5_bets", "Top-5 BETs (All)"),
        ("clean_bets_no_q_star", "Top-5 BETs (Clean, no Q-STAR)"),
        ("q_star_bets", "Top-5 BETs (Q-STAR flagged)"),
        ("underdog_bets", "Top-5 BETs (Underdog flips)"),
        ("passed_games", "Passed Games (Board)"),
        ("sharp_fade_blocked_counterfactual", "Blocked [SHARP-FADE] (Saved?)"),
    ]:
        s = sc.get(k, {})
        if not s or s.get("n", 0) == 0:
            continue
        clv_s = f"{s['avg_clv_spread_pts']:+.2f}p" if s.get("avg_clv_spread_pts") is not None else "N/A"
        clv_p = f"{s['avg_clv_prob_pct']:+.2f}%" if s.get("avg_clv_prob_pct") is not None else "N/A"
        print(
            f"  {label:<30} {s['n']:>4} {s['record']:>10} {s['hit_rate_pct']:>6.2f}% "
            f"{s['avg_pred_p_pct']:>6.2f}% {s['roi_pct']:>+7.2f}% {s['profit_units']:>+8.2f} {clv_s:>8} {clv_p:>8}"
        )
    print()


def _print_board(
    board: list[dict[str, Any]],
    bets: list[dict[str, Any]],
    n_discarded: int,
    cutoff_str: str,
    alpha: float,
    min_ev: float,
    top_n: int,
    hours_ahead: float = DEFAULT_LOOKAHEAD_HOURS,
) -> None:
    print("\n" + "=" * 116)
    print(
        f"SYMMETRIC NBA MATCH WINNER & MARGIN BOARD | Cutoff >= {cutoff_str} | Next {hours_ahead:g}h "
        f"(Discarded: {n_discarded}) | Window: [{WINNER_ODDS_MIN:.2f}-{WINNER_ODDS_MAX:.2f}] | alpha={alpha:.2f} | EV>{min_ev:+.1f}%"
    )
    print("=" * 116)

    if not board:
        print(f"  No eligible upcoming NBA games found with live Football.com odds within the next {hours_ahead:g}h after {cutoff_str}.")
        return

    hdr = (
        f"{'Rk':>2} {'Tier':<7} {'Tip (WAT)':<16} {'Matchup':<10} {'Winner':<6} "
        f"{'ProjMgn':>8} {'MktMgn':>7} {'WinP%':>6} {'Pick':<11} {'Odds':>5} "
        f"{'HitP%':>6} {'EV%':>7} {'Flags'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in board:
        pick_lbl = r.get("pick_label") or "NONE"
        odds_s = f"{r['pick_odds']:.2f}" if r.get("pick_odds") is not None else " N/A"
        hit_s = f"{r['pick_model_p']*100:.1f}%" if r.get("pick_model_p") is not None else "  N/A"
        ev_s = f"{r['pick_ev_pct']:+.2f}%" if r.get("pick_ev_pct") is not None else "   N/A"
        fl_s = ",".join(r.get("flags", [])) if r.get("flags") else "-"
        mkt_w_mgn = r["mu_mkt_home"] if r["winner_is_home"] else -r["mu_mkt_home"]
        print(
            f"{r['board_rank']:>2} {r['tier']:<7} {r['tip_wat']:<16} {r['matchup']:<10} {r['proj_winner']:<6} "
            f"{r['proj_winner_margin']:>+7.2f}p {mkt_w_mgn:>+6.2f}p {r['proj_winner_p_win']*100:>5.1f}% "
            f"{pick_lbl:<11} {odds_s:>5} {hit_s:>6} {ev_s:>7} {fl_s}"
        )

    print(f"\n### TOP {top_n} ACTUAL BETS ({len(bets)} qualified out of {len(board)} eligible games)")
    if not bets:
        print("  NO BETS TODAY — no eligible game cleared the EV > 0% profitability floor and sharp-fade guardrails.")
    else:
        for b in bets:
            print(
                f"  [{b['tier']}] {b['matchup']} ({b['tip_wat']}) -> **{b['pick_label']} @ {b['pick_odds']:.2f}** "
                f"| Hit P: {b['pick_model_p']*100:.1f}% (Mkt: {b['pick_mkt_devig_p']*100:.1f}%, Edge: {b['pick_edge_pct']:+.2f}%) "
                f"| EV: {b['pick_ev_pct']:+.2f}% | Proj Winner: {b['proj_winner']} by {b['proj_winner_margin']:+.2f}p "
                f"(Raw: {b['raw_winner_margin']:+.2f}p, Mkt: {(b['mu_mkt_home'] if b['winner_is_home'] else -b['mu_mkt_home']):+.2f}p)"
            )
            print(
                f"          Rule: {b['selection_rule']} | Sigma: {b['sigma_game']:.2f} (mkt={b['sigma_mkt']:.2f}, q_inj={b['sigma_inj']:.2f}) "
                f"| OUT: {b['out_summary']} | Q: {b['q_summary']}"
            )
    print()


def run_live_board(
    nba: NBAClient,
    wat_cutoff: str = "20:30",
    alpha: float = 0.25,
    min_ev_pct: float = 0.0,
    top_n: int = 5,
    block_q_star: bool = False,
    block_adverse_move: bool = True,
    hours_ahead: float = DEFAULT_LOOKAHEAD_HOURS,
    log_shadow: bool = True,
    ledger_path: str | Path = DEFAULT_LEDGER_PATH,
    output_json: str | Path | None = "winner_board_latest.json",
) -> dict[str, Any]:
    """Execute the full Phase 2 live 8:30-9:00 PM WAT Match Winner & Margin workflow."""
    if float(hours_ahead) <= 0.0:
        raise ValueError(f"hours_ahead must be > 0, got {hours_ahead!r}")
    cutoff_h, cutoff_m = _parse_hhmm(wat_cutoff)
    now_utc = datetime.now(timezone.utc)
    now_wat = pd.Timestamp(now_utc).tz_convert("Etc/GMT-1")
    end_wat = now_wat + pd.Timedelta(hours=float(hours_ahead))
    curr_s = current_season()
    prev_s = previous_season()
    params = WinnerModelParams(anchor_alpha=float(alpha))

    fetch_days = max(1, math.ceil(float(hours_ahead) / 24.0))
    print(
        f"[Phase 2] Fetching upcoming schedule (window: {now_wat.strftime('%b %d %I:%M %p')} -> "
        f"{end_wat.strftime('%b %d %I:%M %p')} WAT [{hours_ahead:g}h], cutoff >= {cutoff_h:02d}:{cutoff_m:02d} WAT)..."
    )
    ug = nba.upcoming_games(days=fetch_days, tz="WAT")
    elig_ug, disc_ug = filter_upcoming_after_wat_cutoff(
        ug,
        now_utc=now_utc,
        cutoff_wat_hour=cutoff_h,
        cutoff_wat_minute=cutoff_m,
        hours_ahead=float(hours_ahead),
    )
    fc_df = nba.football_com_odds()
    cdn_df = nba.live_odds()

    # Match eligible upcoming games to Football.com lines
    matched_games = []
    if not elig_ug.empty and fc_df is not None and not fc_df.empty and {"away_tri", "home_tri", "start_time_utc"}.issubset(fc_df.columns):
        for _, g_row in elig_ug.iterrows():
            matchup_raw = g_row.get("matchup")
            if not isinstance(matchup_raw, str) or " @ " not in matchup_raw:
                continue
            a_t, h_t = matchup_raw.split(" @ ", 1)
            sub_fc = fc_df[(fc_df["away_tri"] == a_t) & (fc_df["home_tri"] == h_t)].copy()
            if not sub_fc.empty:
                dt_diff = (pd.to_datetime(sub_fc["start_time_utc"], utc=True) - g_row["timestamp_utc"]).abs().dt.total_seconds()
                sub_fc = sub_fc[dt_diff < 43200].copy()
            if not sub_fc.empty:
                matched_games.append((g_row, sub_fc))

    print(
        f"  Upcoming in next {hours_ahead:g}h after {cutoff_h:02d}:{cutoff_m:02d} WAT: "
        f"{len(elig_ug)} (discarded {len(disc_ug)}) | With live Football.com odds: {len(matched_games)}"
    )
    if not matched_games:
        if elig_ug.empty:
            print(
                f"  Note: Window [{now_wat.strftime('%I:%M %p')} -> {end_wat.strftime('%I:%M %p')} WAT] has 0 NBA tips. "
                f"If running outside 8:30-9:00 PM WAT, pass --hours <N> to expand."
            )
        _print_board([], [], len(disc_ug), f"{cutoff_h:02d}:{cutoff_m:02d} WAT", alpha, min_ev_pct, top_n, hours_ahead=hours_ahead)
        return {
            "board": [],
            "bets": [],
            "discarded_count": len(disc_ug),
            "lookahead_hours": float(hours_ahead),
        }

    print(f"[Phase 2] Building symmetric SOS, Four Factors, Team HCA, and causal player-impact state ({curr_s} / {prev_s})...")
    games_curr_raw = nba.games(season=curr_s, season_type="Regular Season")
    games_prev_raw = nba.games(season=prev_s, season_type="Regular Season")
    plogs_curr_raw = nba.all_player_game_logs(season=curr_s, season_type="Regular Season")
    plogs_prev_raw = nba.all_player_game_logs(season=prev_s, season_type="Regular Season")
    sched_raw = nba.schedule(season=curr_s, raw=True)
    injuries_df = nba.injuries()

    state = build_live_team_and_player_state(
        games_curr_raw, games_prev_raw, plogs_curr_raw, plogs_prev_raw,
        curr_season_str=curr_s, prev_season_str=prev_s, as_of_date=None, params=params,
    )
    team_schedule_dates = build_team_schedule_dates(sched_raw)
    p_stats_curr = build_player_stats_lookup(plogs_curr_raw)
    p_stats_prev = build_player_stats_lookup(plogs_prev_raw)

    teams_df = nba.teams()
    tri_to_name = (
        {str(r["abbreviation"]): str(r["full_name"]) for _, r in teams_df.iterrows()}
        if teams_df is not None and not teams_df.empty and "full_name" in teams_df.columns
        else {}
    )

    game_rows: list[dict[str, Any]] = []
    for g_row, g_fc in matched_games:
        gid = str(g_row["game_id"])
        matchup_str = str(g_row["matchup"])
        away_tri, home_tri = matchup_str.split(" @ ")
        home_tid = int(g_fc.iloc[0]["home_tid"])
        away_tid = int(g_fc.iloc[0]["away_tid"])

        tip_utc = g_row["timestamp_utc"]
        game_dt_et = tip_utc.tz_convert("America/New_York").date()
        tip_wat_dt = tip_utc.tz_convert("Etc/GMT-1")
        tip_wat_str = tip_wat_dt.strftime("%b %d %I:%M %p")

        # Rest & fatigue strictly from prior schedule dates (< game_dt_et)
        h_rest, h_b2b, h_3in4 = compute_rest_from_dates(team_schedule_dates, home_tri, game_dt_et)
        a_rest, a_b2b, a_3in4 = compute_rest_from_dates(team_schedule_dates, away_tri, game_dt_et)

        # Live injuries (symmetric Home & Away)
        h_t_inj = _filter_team_injuries(injuries_df, home_tri, tri_to_name.get(home_tri, ""))
        a_t_inj = _filter_team_injuries(injuries_df, away_tri, tri_to_name.get(away_tri, ""))
        h_out, h_q = parse_injuries_for_team(h_t_inj, home_tri, p_stats_curr, p_stats_prev, game_date=game_dt_et)
        a_out, a_q = parse_injuries_for_team(a_t_inj, away_tri, p_stats_curr, p_stats_prev, game_date=game_dt_et)
        h_prob_names = extract_probable_player_names(h_t_inj)
        a_prob_names = extract_probable_player_names(a_t_inj)

        h_shock = compute_live_team_injury_shock(home_tid, h_out, h_q, h_prob_names, state)
        a_shock = compute_live_team_injury_shock(away_tid, a_out, a_q, a_prob_names, state)

        # Standalone symmetric margin prediction
        pred = predict_game_symmetric_margin(
            home_tid=home_tid,
            away_tid=away_tid,
            home_rest=h_rest,
            away_rest=a_rest,
            home_b2b=h_b2b,
            away_b2b=a_b2b,
            home_3in4=h_3in4,
            away_3in4=a_3in4,
            home_inj_shock=h_shock,
            away_inj_shock=a_shock,
            state=state,
        )

        # Football.com devigged market margin & sigma calibration
        fc_2w = g_fc[g_fc["market"] == "2way"]
        fc_sp_main = select_fc_main_spread_row(g_fc[g_fc["market"] == "spread"])
        fc_main_h_sp = float(fc_sp_main.iloc[0]["home_spread"]) if not fc_sp_main.empty else np.nan
        fc_main_h_sp_p = float(fc_sp_main.iloc[0]["home_prob_devig"]) if (not fc_sp_main.empty and pd.notna(fc_sp_main.iloc[0].get("home_prob_devig"))) else 0.50

        if not fc_2w.empty and pd.notna(fc_2w.iloc[0].get("home_prob_devig")):
            p_home_ml = float(fc_2w.iloc[0]["home_prob_devig"])
        elif not fc_2w.empty:
            p_home_ml, _ = nba._power_devig(float(fc_2w.iloc[0]["home_odds"]), float(fc_2w.iloc[0]["away_odds"]))
        else:
            p_home_ml, _ = infer_favorite_from_spread(fc_main_h_sp, sigma_margin=state["sigma_era"])

        mu_mkt_home, sigma_mkt = calibrate_symmetric_market_margin(
            p_home_ml=p_home_ml,
            home_main_spread=fc_main_h_sp,
            p_home_sp=fc_main_h_sp_p,
            fallback_sigma=state["sigma_era"],
        )

        # Market-anchored symmetric fair margin
        mu_anchored_home, shrunk_res = anchor_margin_to_market(
            mu_raw_standalone_home=pred["mu_raw_standalone_home"],
            mu_mkt_home=mu_mkt_home,
            params=params,
        )

        winner_is_home = mu_anchored_home >= 0.0
        proj_winner = home_tri if winner_is_home else away_tri
        mkt_fav_is_home = mu_mkt_home >= 0.0
        is_underdog_pick = winner_is_home != mkt_fav_is_home

        sigma_inj = float(pred["sigma_inj"])
        sigma_game = float(np.sqrt(sigma_mkt * sigma_mkt + sigma_inj * sigma_inj))
        proj_winner_margin = mu_anchored_home if winner_is_home else -mu_anchored_home
        raw_winner_margin = pred["mu_raw_standalone_home"] if winner_is_home else -pred["mu_raw_standalone_home"]
        proj_winner_p_win = float(norm.cdf(proj_winner_margin / sigma_game))

        # 1.45-1.75 ML-or-Spread ticket selection
        pick = select_match_pick(
            fc_game_df=g_fc,
            winner_is_home=winner_is_home,
            winner_tri=proj_winner,
            mu_anchored_home=mu_anchored_home,
            mu_mkt_home=mu_mkt_home,
            sigma_mkt=sigma_mkt,
            sigma_inj=sigma_inj,
            odds_min=WINNER_ODDS_MIN,
            odds_max=WINNER_ODDS_MAX,
            min_ev_pct=min_ev_pct,
        )

        # NBA CDN sharp line movement check
        g_cdn = cdn_df[cdn_df["gameId"] == gid] if (cdn_df is not None and not cdn_df.empty and "gameId" in cdn_df.columns) else pd.DataFrame()
        cdn_agg = aggregate_cdn_odds_for_game(g_cdn, power_devig_fn=nba._power_devig)

        flags, adverse_cdn_move = detect_game_flags(
            winner_is_home=winner_is_home,
            h_max_q_impact=h_shock["max_q_impact"],
            a_max_q_impact=a_shock["max_q_impact"],
            h_b2b=h_b2b,
            a_b2b=a_b2b,
            cdn_open_home_spread=cdn_agg["avg_h_open_spread"],
            cdn_curr_home_spread=cdn_agg["cdn_h_spread_curr"],
            is_underdog_pick=is_underdog_pick,
        )

        out_sum = f"{away_tri}: {_fmt_inj_brief(a_shock['out_details'], 'pts_impact')} | {home_tri}: {_fmt_inj_brief(h_shock['out_details'], 'pts_impact')}"
        q_sum = f"{away_tri}: {_fmt_inj_brief(a_shock['q_details'], 'full_out_impact')} | {home_tri}: {_fmt_inj_brief(h_shock['q_details'], 'full_out_impact')}"

        game_rows.append({
            "game_id": gid,
            "season": curr_s,
            "slate_date_wat": str(g_row.get("slate_date_wat", "")),
            "tip_utc": tip_utc.isoformat(),
            "tip_wat": tip_wat_str,
            "matchup": matchup_str,
            "home_tid": home_tid,
            "away_tid": away_tid,
            "home_tri": home_tri,
            "away_tri": away_tri,
            "home_rest": h_rest,
            "away_rest": a_rest,
            "home_b2b": h_b2b,
            "away_b2b": a_b2b,
            "mu_sos_base": pred["mu_sos_base"],
            "mu_inj_net": pred["mu_inj_net"],
            "mu_ctx_net": pred["mu_ctx_net"],
            "mu_raw_standalone_home": pred["mu_raw_standalone_home"],
            "mu_mkt_home": round(mu_mkt_home, 3),
            "mu_anchored_home": round(mu_anchored_home, 3),
            "shrunk_residual_home": round(shrunk_res, 3),
            "anchor_alpha": float(alpha),
            "sigma_mkt": round(sigma_mkt, 3),
            "sigma_inj": round(sigma_inj, 3),
            "sigma_game": round(sigma_game, 3),
            "proj_winner": proj_winner,
            "winner_is_home": winner_is_home,
            "proj_winner_margin": round(proj_winner_margin, 2),
            "raw_winner_margin": round(raw_winner_margin, 2),
            "proj_winner_p_win": round(proj_winner_p_win, 5),
            "is_underdog_pick": is_underdog_pick,
            "has_pick": bool(pick.get("has_pick", False)),
            "ev_qualified": bool(pick.get("ev_qualified", False)),
            "pick_market": pick.get("market_code"),
            "pick_label": pick.get("pick_label"),
            "pick_spread": pick.get("spread_num"),
            "pick_odds": pick.get("odds_num"),
            "pick_model_p": pick.get("model_p"),
            "pick_mkt_devig_p": pick.get("mkt_devig_p"),
            "pick_edge_pct": pick.get("edge_pct"),
            "pick_ev_pct": pick.get("ev_pct"),
            "pick_buffer_pts": pick.get("buffer_pts"),
            "selection_rule": pick.get("selection_rule"),
            "pass_reason": pick.get("pass_reason", ""),
            "fc_main_home_spread": round(fc_main_h_sp, 2) if pd.notna(fc_main_h_sp) else None,
            "cdn_curr_home_spread": round(float(cdn_agg["cdn_h_spread_curr"]), 2) if pd.notna(cdn_agg["cdn_h_spread_curr"]) else None,
            "cdn_open_home_spread": round(float(cdn_agg["avg_h_open_spread"]), 2) if pd.notna(cdn_agg["avg_h_open_spread"]) else None,
            "adverse_cdn_move_pts": adverse_cdn_move,
            "flags": flags,
            "out_summary": out_sum,
            "q_summary": q_sum,
        })

    board, bets = rank_board_and_select_top5(
        game_rows,
        top_n=top_n,
        min_ev_pct=min_ev_pct,
        block_q_star=block_q_star,
        block_adverse_move=block_adverse_move,
    )

    _print_board(
        board, bets, len(disc_ug), f"{cutoff_h:02d}:{cutoff_m:02d} WAT", alpha, min_ev_pct, top_n, hours_ahead=hours_ahead
    )

    ledger_stats = None
    if log_shadow and board:
        ledger_stats = record_slate_snapshot(board, ledger_path=ledger_path, run_utc=now_utc)
        print(
            f"[Phase 2] Shadow ledger updated at {ledger_path} "
            f"(inserted={ledger_stats['inserted']}, updated={ledger_stats['updated']}, total={ledger_stats['total']})"
        )

    payload = {
        "generated_utc": now_utc.isoformat(),
        "season": curr_s,
        "wat_cutoff": f"{cutoff_h:02d}:{cutoff_m:02d} WAT",
        "lookahead_hours": float(hours_ahead),
        "anchor_alpha": float(alpha),
        "min_ev_pct": float(min_ev_pct),
        "top_n": int(top_n),
        "discarded_early_or_started": len(disc_ug),
        "eligible_games_count": len(board),
        "bets_count": len(bets),
        "ledger_stats": ledger_stats,
        "bets": bets,
        "board": board,
    }
    if output_json:
        out_p = Path(output_json)
        out_p.write_text(json.dumps(sanitize_json_payload(payload), indent=2, allow_nan=False), encoding="utf-8")
        print(f"[Phase 2] Saved RFC-8259 board snapshot to {out_p}")

    return payload


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Phase 2 Market-Anchored Symmetric NBA Match Winner & Margin Pipeline")
    parser.add_argument("--wat-cutoff", default="20:30", help="Discard games tipping before this WAT time (HH:MM)")
    parser.add_argument("--alpha", type=float, default=0.25, help="Market-anchor residual blend weight (default 0.25)")
    parser.add_argument("--min-ev", type=float, default=0.0, help="Minimum EV%% profitability floor for Top-N bets")
    parser.add_argument("--top-n", type=int, default=5, help="Maximum number of Top-N actual bets per slate")
    parser.add_argument(
        "--hours",
        type=float,
        default=DEFAULT_LOOKAHEAD_HOURS,
        help="Upcoming schedule lookahead window in hours (default 8.5 for 8:30-9:00 PM WAT runs)",
    )
    parser.add_argument("--block-q-star", action="store_true", help="Hard-exclude [Q-STAR] games from Top-N BETs")
    parser.add_argument("--allow-sharp-fade", action="store_true", help="Disable hard block on >=1.5p adverse CDN spread fade")
    parser.add_argument("--no-log", action="store_true", help="Dry run without writing to the shadow ledger")
    parser.add_argument("--ledger-path", default=str(DEFAULT_LEDGER_PATH), help="Path to git-tracked JSONL shadow ledger")
    parser.add_argument("--output-json", default="winner_board_latest.json", help="Latest board JSON artifact path")
    parser.add_argument("--capture-closing", action="store_true", help="Capture pre-tip closing lines & CLV for pending ledger entries")
    parser.add_argument("--grade", action="store_true", help="Grade completed ledger games via official NBA logs and print scorecard")
    args = parser.parse_args(argv)

    nba = NBAClient()

    if args.capture_closing:
        res = capture_closing_lines(nba, ledger_path=args.ledger_path)
        print(f"[Phase 2] Captured closing lines for {res['updated']} pending games (ledger total={res['total']}).")
        if not args.grade:
            return 0

    if args.grade:
        res = grade_completed_games(nba, season=current_season(), ledger_path=args.ledger_path)
        _print_scorecard(res)
        return 0

    run_live_board(
        nba,
        wat_cutoff=args.wat_cutoff,
        alpha=args.alpha,
        min_ev_pct=args.min_ev,
        top_n=args.top_n,
        block_q_star=args.block_q_star,
        block_adverse_move=not args.allow_sharp_fade,
        hours_ahead=args.hours,
        log_shadow=not args.no_log,
        ledger_path=args.ledger_path,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
