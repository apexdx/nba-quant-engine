"""Git-tracked JSONL Shadow & CLV Ledger and Post-Game Auto-Grader for Phase 2 live validation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline_common import aggregate_cdn_odds_for_game, sanitize_json_payload, select_fc_main_spread_row
from validation.data_loader import build_canonical_games_df

DEFAULT_LEDGER_PATH = Path("data/winner_shadow_ledger.jsonl")


def load_ledger(ledger_path: str | Path = DEFAULT_LEDGER_PATH) -> list[dict[str, Any]]:
    """Load all shadow ledger entries from JSONL file (empty list if file does not yet exist)."""
    p = Path(ledger_path)
    if not p.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        entries.append(json.loads(s))
    return entries


def save_ledger(entries: list[dict[str, Any]], ledger_path: str | Path = DEFAULT_LEDGER_PATH) -> Path:
    """Atomically write RFC-8259 JSONL ledger sorted chronologically by tip_utc and game_id."""
    p = Path(ledger_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(entries, key=lambda r: (str(r.get("tip_utc", "")), str(r.get("game_id", ""))))
    lines = [json.dumps(sanitize_json_payload(rec), allow_nan=False) for rec in ordered]
    content = ("\n".join(lines) + "\n") if lines else ""
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(p)
    return p


def record_slate_snapshot(
    board_rows: list[dict[str, Any]],
    ledger_path: str | Path = DEFAULT_LEDGER_PATH,
    run_utc: datetime | pd.Timestamp | None = None,
) -> dict[str, int]:
    """Upsert today's 8:30-9:00 PM WAT board snapshot into the shadow ledger without overwriting graded games."""
    ts_utc = pd.Timestamp(run_utc) if run_utc is not None else pd.Timestamp(datetime.now(timezone.utc))
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.tz_localize("UTC")
    else:
        ts_utc = ts_utc.tz_convert("UTC")
    run_iso = ts_utc.isoformat()

    existing = load_ledger(ledger_path)
    by_gid = {str(r["game_id"]): r for r in existing if r.get("game_id")}

    inserted = 0
    updated = 0
    skipped_graded = 0

    for row in board_rows:
        gid = str(row["game_id"])
        prev = by_gid.get(gid)
        if prev is not None and prev.get("graded", False):
            skipped_graded += 1
            continue

        snap = {
            "game_id": gid,
            "season": row.get("season"),
            "slate_date_wat": str(row.get("slate_date_wat", "")),
            "tip_utc": str(row.get("tip_utc", "")),
            "tip_wat": str(row.get("tip_wat", "")),
            "matchup": str(row.get("matchup", "")),
            "home_tid": int(row["home_tid"]),
            "away_tid": int(row["away_tid"]),
            "home_tri": str(row["home_tri"]),
            "away_tri": str(row["away_tri"]),
            "logged_utc": run_iso,
            # Margin & sigma projections (Home perspective)
            "mu_mkt_home": row.get("mu_mkt_home"),
            "mu_raw_standalone_home": row.get("mu_raw_standalone_home"),
            "mu_anchored_home": row.get("mu_anchored_home"),
            "anchor_alpha": row.get("anchor_alpha"),
            "sigma_mkt": row.get("sigma_mkt"),
            "sigma_inj": row.get("sigma_inj"),
            "sigma_game": row.get("sigma_game"),
            # Winner & Pick
            "proj_winner": row.get("proj_winner"),
            "winner_is_home": bool(row.get("winner_is_home", True)),
            "proj_winner_margin": row.get("proj_winner_margin"),
            "proj_winner_p_win": row.get("proj_winner_p_win"),
            "is_underdog_pick": bool(row.get("is_underdog_pick", False)),
            "has_pick": bool(row.get("has_pick", False)),
            "pick_market": row.get("pick_market"),
            "pick_label": row.get("pick_label"),
            "pick_spread": row.get("pick_spread"),
            "pick_odds": row.get("pick_odds"),
            "pick_model_p": row.get("pick_model_p"),
            "pick_mkt_devig_p": row.get("pick_mkt_devig_p"),
            "pick_ev_pct": row.get("pick_ev_pct"),
            "selection_rule": row.get("selection_rule"),
            "board_rank": row.get("board_rank"),
            "tier": row.get("tier"),
            "is_bet": bool(row.get("is_bet", False)),
            "bet_rank": row.get("bet_rank"),
            "flags": list(row.get("flags", [])),
            "block_reasons": list(row.get("block_reasons", [])),
            # Market entry snapshot for CLV tracking
            "entry_fc_home_spread": row.get("fc_main_home_spread"),
            "entry_cdn_home_spread": row.get("cdn_curr_home_spread"),
            "adverse_cdn_move_pts": row.get("adverse_cdn_move_pts"),
            "out_summary": row.get("out_summary"),
            "q_summary": row.get("q_summary"),
            # Closing line & post-game grade fields (preserved if already captured)
            "closing_captured_utc": prev.get("closing_captured_utc") if prev else None,
            "close_fc_home_spread": prev.get("close_fc_home_spread") if prev else None,
            "close_cdn_home_spread": prev.get("close_cdn_home_spread") if prev else None,
            "close_pick_odds": prev.get("close_pick_odds") if prev else None,
            "close_pick_devig_p": prev.get("close_pick_devig_p") if prev else None,
            "clv_spread_pts": prev.get("clv_spread_pts") if prev else None,
            "clv_prob_pct": prev.get("clv_prob_pct") if prev else None,
            "graded": False,
            "actual_home_pts": None,
            "actual_away_pts": None,
            "actual_home_margin": None,
            "winner_correct": None,
            "pick_result": None,
            "pick_profit_units": None,
        }

        if prev is None:
            inserted += 1
        else:
            updated += 1
        by_gid[gid] = snap

    save_ledger(list(by_gid.values()), ledger_path=ledger_path)
    return {"inserted": inserted, "updated": updated, "skipped_graded": skipped_graded, "total": len(by_gid)}


def update_closing_lines_from_frames(
    entries: list[dict[str, Any]],
    fc_df: pd.DataFrame,
    cdn_odds_df: pd.DataFrame,
    power_devig_fn=None,
    now_utc: datetime | pd.Timestamp | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Attach latest pre-tip Football.com and NBA CDN closing lines & CLV to pending ungraded entries."""
    ref_utc = pd.Timestamp(now_utc) if now_utc is not None else pd.Timestamp(datetime.now(timezone.utc))
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.tz_localize("UTC")
    else:
        ref_utc = ref_utc.tz_convert("UTC")
    now_iso = ref_utc.isoformat()

    updated_count = 0
    out: list[dict[str, Any]] = []

    for rec in entries:
        r = dict(rec)
        if r.get("graded", False):
            out.append(r)
            continue

        tip_ts = pd.to_datetime(r.get("tip_utc"), errors="coerce", utc=True)
        # Only update closing snapshot while game has not tipped yet (or within 10 min grace window)
        if pd.notna(tip_ts) and tip_ts < (ref_utc - pd.Timedelta(minutes=10)):
            out.append(r)
            continue

        gid = str(r["game_id"])
        h_tri = str(r.get("home_tri", ""))
        a_tri = str(r.get("away_tri", ""))
        winner_is_home = bool(r.get("winner_is_home", True))
        sign_w = 1.0 if winner_is_home else -1.0

        changed = False

        # Match Football.com lines
        if fc_df is not None and not fc_df.empty and {"away_tri", "home_tri"}.issubset(fc_df.columns):
            sub_fc = fc_df[(fc_df["away_tri"] == a_tri) & (fc_df["home_tri"] == h_tri)].copy()
            if not sub_fc.empty and pd.notna(tip_ts) and "start_time_utc" in sub_fc.columns:
                dt_diff = (pd.to_datetime(sub_fc["start_time_utc"], utc=True) - tip_ts).abs().dt.total_seconds()
                sub_fc = sub_fc[dt_diff < 43200]

            if not sub_fc.empty:
                fc_sp_main = select_fc_main_spread_row(sub_fc[sub_fc["market"] == "spread"])
                if not fc_sp_main.empty:
                    close_h_sp = float(fc_sp_main.iloc[0]["home_spread"])
                    r["close_fc_home_spread"] = round(close_h_sp, 2)
                    entry_sp = r.get("entry_fc_home_spread")
                    if entry_sp is not None and pd.notna(entry_sp):
                        # Positive CLV when spread moves in favor of our winner
                        # (Home winner: home_spread drops e.g. -4.5 -> -6.0 => entry - close = +1.5)
                        # (Away winner: home_spread rises e.g. -4.5 -> -3.0 => close - entry = +1.5)
                        r["clv_spread_pts"] = round(sign_w * (float(entry_sp) - close_h_sp), 2)
                    changed = True

                # Match exact pick market & spread line to compute pick probability CLV
                pmkt = r.get("pick_market")
                od_col = "home_odds" if winner_is_home else "away_odds"
                pr_col = "home_prob_devig" if winner_is_home else "away_prob_devig"
                sp_col = "home_spread" if winner_is_home else "away_spread"

                matched_line = pd.DataFrame()
                if pmkt == "2way":
                    matched_line = sub_fc[sub_fc["market"] == "2way"].head(1)
                elif pmkt == "spread" and r.get("pick_spread") is not None:
                    sp_rows = sub_fc[sub_fc["market"] == "spread"]
                    if not sp_rows.empty:
                        sp_diff = (pd.to_numeric(sp_rows[sp_col], errors="coerce") - float(r["pick_spread"])).abs()
                        matched_line = sp_rows[sp_diff < 1e-4].head(1)

                if not matched_line.empty:
                    cl_od = pd.to_numeric(matched_line.iloc[0].get(od_col), errors="coerce")
                    cl_pr = pd.to_numeric(matched_line.iloc[0].get(pr_col), errors="coerce")
                    if pd.notna(cl_od) and float(cl_od) > 1.0:
                        r["close_pick_odds"] = round(float(cl_od), 3)
                    if pd.notna(cl_pr) and 0.0 < float(cl_pr) < 1.0:
                        r["close_pick_devig_p"] = round(float(cl_pr), 5)
                        entry_p = r.get("pick_mkt_devig_p")
                        if entry_p is not None and pd.notna(entry_p):
                            r["clv_prob_pct"] = round((float(cl_pr) - float(entry_p)) * 100.0, 2)
                        changed = True

        # Match NBA CDN consensus spread
        if cdn_odds_df is not None and not cdn_odds_df.empty and "gameId" in cdn_odds_df.columns:
            g_cdn = cdn_odds_df[cdn_odds_df["gameId"] == gid]
            if not g_cdn.empty:
                cdn_agg = aggregate_cdn_odds_for_game(g_cdn, power_devig_fn=power_devig_fn)
                if pd.notna(cdn_agg["cdn_h_spread_curr"]):
                    r["close_cdn_home_spread"] = round(float(cdn_agg["cdn_h_spread_curr"]), 2)
                    changed = True

        if changed:
            r["closing_captured_utc"] = now_iso
            updated_count += 1
        out.append(r)

    return out, updated_count


def grade_entries_from_canonical_games(
    entries: list[dict[str, Any]],
    canonical_games_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], int]:
    """Grade all completed games in the shadow ledger using official NBA canonical game results."""
    if canonical_games_df is None or canonical_games_df.empty:
        return entries, 0

    results_by_gid = {
        str(row.game_id): (float(row.home_pts), float(row.away_pts), float(row.home_margin))
        for row in canonical_games_df.itertuples(index=False)
    }

    newly_graded = 0
    out: list[dict[str, Any]] = []
    for rec in entries:
        r = dict(rec)
        gid = str(r.get("game_id", ""))
        if not r.get("graded", False) and gid in results_by_gid:
            h_pts, a_pts, h_margin = results_by_gid[gid]
            r["actual_home_pts"] = round(h_pts, 1)
            r["actual_away_pts"] = round(a_pts, 1)
            r["actual_home_margin"] = round(h_margin, 1)

            winner_is_home = bool(r.get("winner_is_home", True))
            actual_winner_margin = h_margin if winner_is_home else -h_margin
            r["winner_correct"] = bool(actual_winner_margin > 0.0)

            if r.get("has_pick", False) and r.get("pick_odds") is not None:
                pmkt = r.get("pick_market")
                odds_val = float(r["pick_odds"])
                cover_margin = actual_winner_margin if pmkt == "2way" else (actual_winner_margin + float(r.get("pick_spread", 0.0)))
                if abs(cover_margin) < 1e-9:
                    r["pick_result"] = "PUSH"
                    r["pick_profit_units"] = 0.0
                elif cover_margin > 0.0:
                    r["pick_result"] = "WIN"
                    r["pick_profit_units"] = round(odds_val - 1.0, 4)
                else:
                    r["pick_result"] = "LOSS"
                    r["pick_profit_units"] = -1.0

            r["graded"] = True
            newly_graded += 1
        out.append(r)

    return out, newly_graded


def summarize_shadow_scorecard(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute cumulative Phase 2 Shadow & CLV Scorecard across all graded entries."""
    graded = [r for r in entries if r.get("graded", False)]
    pending = [r for r in entries if not r.get("graded", False)]

    if not graded:
        return {
            "n_total": len(entries),
            "n_graded": 0,
            "n_pending": len(pending),
            "message": "No completed games graded yet.",
        }

    def _subset_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        picked = [r for r in rows if r.get("has_pick", False) and r.get("pick_result") in ("WIN", "LOSS", "PUSH")]
        if not picked:
            return {"n": 0}
        wins = sum(1 for r in picked if r["pick_result"] == "WIN")
        losses = sum(1 for r in picked if r["pick_result"] == "LOSS")
        pushes = sum(1 for r in picked if r["pick_result"] == "PUSH")
        decided = wins + losses
        profit = float(sum(float(r.get("pick_profit_units", 0.0)) for r in picked))
        clv_sp = [float(r["clv_spread_pts"]) for r in picked if r.get("clv_spread_pts") is not None]
        clv_pr = [float(r["clv_prob_pct"]) for r in picked if r.get("clv_prob_pct") is not None]
        avg_ev = float(np.mean([float(r["pick_ev_pct"]) for r in picked if r.get("pick_ev_pct") is not None]))
        avg_p = float(np.mean([float(r["pick_model_p"]) * 100.0 for r in picked if r.get("pick_model_p") is not None]))
        return {
            "n": len(picked),
            "record": f"{wins}-{losses}-{pushes}",
            "hit_rate_pct": round(100.0 * wins / max(1, decided), 2),
            "avg_pred_p_pct": round(avg_p, 2),
            "avg_pred_ev_pct": round(avg_ev, 2),
            "profit_units": round(profit, 3),
            "roi_pct": round(100.0 * profit / max(1, len(picked)), 2),
            "clv_n": len(clv_sp),
            "avg_clv_spread_pts": round(float(np.mean(clv_sp)), 3) if clv_sp else None,
            "avg_clv_prob_pct": round(float(np.mean(clv_pr)), 2) if clv_pr else None,
        }

    # Margin accuracy race: Market-Only vs Market-Anchored vs Standalone Model
    y = np.array([float(r["actual_home_margin"]) for r in graded], dtype=float)
    mu_mkt = np.array([float(r["mu_mkt_home"]) for r in graded], dtype=float)
    mu_anc = np.array([float(r["mu_anchored_home"]) for r in graded], dtype=float)
    mu_raw = np.array([float(r["mu_raw_standalone_home"]) for r in graded], dtype=float)

    def _err_pair(pred: np.ndarray) -> dict[str, float]:
        e = y - pred
        return {
            "mae": round(float(np.mean(np.abs(e))), 3),
            "rmse": round(float(np.sqrt(np.mean(e ** 2))), 3),
            "win_acc_pct": round(100.0 * float(np.mean((pred >= 0.0) == (y > 0.0))), 2),
        }

    bets = [r for r in graded if r.get("is_bet", False)]
    passes = [r for r in graded if not r.get("is_bet", False)]
    q_star_bets = [r for r in bets if "Q-STAR" in (r.get("flags") or [])]
    clean_bets = [r for r in bets if "Q-STAR" not in (r.get("flags") or [])]
    sharp_fade_blocked = [r for r in passes if any(str(f).startswith("SHARP-FADE") for f in (r.get("flags") or []))]
    underdog_bets = [r for r in bets if r.get("is_underdog_pick", False)]

    return {
        "n_total": len(entries),
        "n_graded": len(graded),
        "n_pending": len(pending),
        "margin_accuracy": {
            "market_only": _err_pair(mu_mkt),
            "market_anchored": _err_pair(mu_anc),
            "standalone_model": _err_pair(mu_raw),
        },
        "top5_bets": _subset_stats(bets),
        "clean_bets_no_q_star": _subset_stats(clean_bets),
        "q_star_bets": _subset_stats(q_star_bets),
        "underdog_bets": _subset_stats(underdog_bets),
        "passed_games": _subset_stats(passes),
        "sharp_fade_blocked_counterfactual": _subset_stats(sharp_fade_blocked),
    }


def capture_closing_lines(
    nba,
    ledger_path: str | Path = DEFAULT_LEDGER_PATH,
    now_utc: datetime | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Fetch live Football.com + NBA CDN odds and update pre-tip CLV snapshots in the ledger."""
    entries = load_ledger(ledger_path)
    if not entries:
        return {"updated": 0, "total": 0}
    fc_df = nba.football_com_odds()
    cdn_df = nba.live_odds()
    updated_entries, n_upd = update_closing_lines_from_frames(
        entries, fc_df, cdn_df, power_devig_fn=nba._power_devig, now_utc=now_utc
    )
    save_ledger(updated_entries, ledger_path=ledger_path)
    return {"updated": n_upd, "total": len(updated_entries)}


def grade_completed_games(
    nba,
    season: str,
    ledger_path: str | Path = DEFAULT_LEDGER_PATH,
) -> dict[str, Any]:
    """Fetch completed official NBA game results via cached leaguegamefinder and grade pending entries."""
    entries = load_ledger(ledger_path)
    if not entries:
        return {"newly_graded": 0, "scorecard": summarize_shadow_scorecard([])}
    raw_g = nba.games(season=season, season_type="Regular Season")
    canon_g = build_canonical_games_df(raw_g, season=season)
    graded_entries, n_new = grade_entries_from_canonical_games(entries, canon_g)
    save_ledger(graded_entries, ledger_path=ledger_path)
    return {
        "newly_graded": n_new,
        "scorecard": summarize_shadow_scorecard(graded_entries),
    }
