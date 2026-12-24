"""WAT cutoff filtering, symmetric 1.45-1.75 ML/Spread selection, and Pick-P(Hit) Top-5 board ranking."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from validation.data_loader import filter_schedule_after_wat_cutoff

WINNER_ODDS_MIN = 1.45
WINNER_ODDS_MAX = 1.75
DEFAULT_WAT_CUTOFF_HOUR = 20
DEFAULT_WAT_CUTOFF_MINUTE = 30
DEFAULT_LOOKAHEAD_HOURS = 8.5
DEFAULT_Q_STAR_PTS = 2.0
DEFAULT_ADVERSE_CDN_SPREAD_PTS = 1.5


def filter_upcoming_after_wat_cutoff(
    upcoming_df: pd.DataFrame,
    now_utc: datetime | pd.Timestamp | None = None,
    cutoff_wat_hour: int = DEFAULT_WAT_CUTOFF_HOUR,
    cutoff_wat_minute: int = DEFAULT_WAT_CUTOFF_MINUTE,
    hours_ahead: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter upcoming games to strictly future tips (timestamp_utc > now_utc), within optional hours_ahead
    (inclusive: timestamp_utc <= now_utc + hours_ahead), and at/after cutoff WAT on their NBA slate day.

    Returns:
        (eligible_df, discarded_df)
    """
    if hours_ahead is not None and float(hours_ahead) <= 0.0:
        raise ValueError(f"hours_ahead must be > 0, got {hours_ahead!r}")

    if upcoming_df is None or upcoming_df.empty or "timestamp_utc" not in upcoming_df.columns:
        return pd.DataFrame(), pd.DataFrame()

    ref_utc = pd.Timestamp(now_utc) if now_utc is not None else pd.Timestamp(datetime.now(timezone.utc))
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.tz_localize("UTC")
    else:
        ref_utc = ref_utc.tz_convert("UTC")

    work = upcoming_df.copy()
    ts = pd.to_datetime(work["timestamp_utc"], errors="coerce", utc=True)
    work = work[ts.notna()].copy()
    work["timestamp_utc"] = ts[ts.notna()]

    already_started = work[work["timestamp_utc"] <= ref_utc].copy()
    future_only = work[work["timestamp_utc"] > ref_utc].copy()

    beyond_window = pd.DataFrame()
    if hours_ahead is not None:
        max_utc = ref_utc + pd.Timedelta(hours=float(hours_ahead))
        beyond_window = future_only[future_only["timestamp_utc"] > max_utc].copy()
        future_only = future_only[future_only["timestamp_utc"] <= max_utc].copy()

    elig, pre_cutoff = filter_schedule_after_wat_cutoff(
        future_only, cutoff_wat_hour=cutoff_wat_hour, cutoff_wat_minute=cutoff_wat_minute
    )
    disc_parts = [d for d in (already_started, pre_cutoff, beyond_window) if not d.empty]
    discarded = pd.concat(disc_parts, ignore_index=True) if disc_parts else pd.DataFrame()
    return elig, discarded


def evaluate_symmetric_candidate(
    market_code: str,
    side_tri: str,
    winner_is_home: bool,
    spread_num: float,
    odds_num: float,
    mkt_devig_p: float,
    mu_anchored_home: float,
    mu_mkt_home: float,
    sigma_mkt: float,
    sigma_inj: float = 0.0,
) -> dict[str, Any]:
    """Price a candidate 2way ML or Spread ticket for the projected winner preserving the zero-edge invariant.

    Exact formula:
        p_model = Phi( (z_mkt * sigma_mkt + delta_side) / sqrt(sigma_mkt^2 + sigma_inj^2) )
    where delta_side = sign_winner * (mu_anchored_home - mu_mkt_home).
    - When mu_anchored == mu_mkt and sigma_inj == 0 -> model_p == mkt_devig_p identically (EV = -vig < 0).
    - Positive sigma_inj widens the denominator, strictly pulling high-probability (>50%) picks toward 50%.
    """
    odds_val = float(odds_num)
    mkt_p = float(np.clip(mkt_devig_p, 0.01, 0.99))
    s_mkt = max(1.0, float(sigma_mkt))
    s_inj = max(0.0, float(sigma_inj))
    s_tot = float(np.sqrt(s_mkt * s_mkt + s_inj * s_inj))

    sign_w = 1.0 if winner_is_home else -1.0
    mu_winner = sign_w * float(mu_anchored_home)
    delta_side = sign_w * (float(mu_anchored_home) - float(mu_mkt_home))

    z_mkt = float(norm.ppf(mkt_p))
    z_model = (z_mkt * s_mkt + delta_side) / s_tot
    model_p = float(norm.cdf(z_model))

    be_prob = 1.0 / odds_val if odds_val > 0 else 1.0
    ev_pct = (model_p * odds_val - 1.0) * 100.0
    edge_pct = (model_p - mkt_p) * 100.0

    sp_val = 0.0 if market_code == "2way" else float(spread_num)
    buffer_pts = mu_winner if market_code == "2way" else (mu_winner + sp_val)
    pick_label = f"{side_tri} ML" if market_code == "2way" else f"{side_tri} {sp_val:+.1f}"

    return {
        "market_code": market_code,
        "pick_label": pick_label,
        "spread_num": round(sp_val, 2),
        "odds_num": round(odds_val, 3),
        "mkt_devig_p": round(mkt_p, 5),
        "be_prob": round(be_prob, 5),
        "model_p": round(model_p, 5),
        "edge_pct": round(edge_pct, 2),
        "ev_pct": round(ev_pct, 2),
        "buffer_pts": round(buffer_pts, 2),
        "sigma_game": round(s_tot, 3),
    }


def select_match_pick(
    fc_game_df: pd.DataFrame,
    winner_is_home: bool,
    winner_tri: str,
    mu_anchored_home: float,
    mu_mkt_home: float,
    sigma_mkt: float,
    sigma_inj: float = 0.0,
    odds_min: float = WINNER_ODDS_MIN,
    odds_max: float = WINNER_ODDS_MAX,
    min_ev_pct: float = 0.0,
) -> dict[str, Any]:
    """Select the optimal 1.45-1.75 pick for the projected match winner.

    Rules:
    1. Moneyline First: If projected winner's 2way ML odds are in [odds_min, odds_max], select ML directly.
    2. Spread Fallback: If ML is < odds_min (heavy favorite) OR > odds_max (close game / underdog) OR missing,
       evaluate all Football.com spreads for the projected winner in [odds_min, odds_max].
    3. Win-Probability Priority with Profitability Floor:
       - Among spreads clearing `ev_pct > min_ev_pct`, choose the one with the HIGHEST `model_p`
         (tie-break: highest `ev_pct`, then safest/most positive spread).
       - If no qualifying line clears `min_ev_pct`, still return the highest-`model_p` line in the window
         for full-board visibility with `ev_qualified=False`.
    """
    side_od_col = "home_odds" if winner_is_home else "away_odds"
    side_pr_col = "home_prob_devig" if winner_is_home else "away_prob_devig"
    side_sp_col = "home_spread" if winner_is_home else "away_spread"

    if fc_game_df is None or fc_game_df.empty or "market" not in fc_game_df.columns:
        return {
            "has_pick": False,
            "ev_qualified": False,
            "selection_rule": "NO_ODDS",
            "pass_reason": "No Football.com 2way/spread odds available",
        }

    # 1. Check 2way Moneyline
    fc_2w = fc_game_df[fc_game_df["market"] == "2way"]
    ml_odds_val = np.nan
    if not fc_2w.empty:
        raw_ml = pd.to_numeric(fc_2w.iloc[0].get(side_od_col), errors="coerce")
        raw_pr = pd.to_numeric(fc_2w.iloc[0].get(side_pr_col), errors="coerce")
        if pd.notna(raw_ml) and float(raw_ml) > 1.0:
            ml_odds_val = float(raw_ml)
            if odds_min <= ml_odds_val <= odds_max:
                mkt_p = float(raw_pr) if pd.notna(raw_pr) and 0.0 < float(raw_pr) < 1.0 else (1.0 / ml_odds_val)
                cand = evaluate_symmetric_candidate(
                    market_code="2way",
                    side_tri=winner_tri,
                    winner_is_home=winner_is_home,
                    spread_num=0.0,
                    odds_num=ml_odds_val,
                    mkt_devig_p=mkt_p,
                    mu_anchored_home=mu_anchored_home,
                    mu_mkt_home=mu_mkt_home,
                    sigma_mkt=sigma_mkt,
                    sigma_inj=sigma_inj,
                )
                ev_ok = cand["ev_pct"] > float(min_ev_pct)
                return {
                    **cand,
                    "has_pick": True,
                    "ev_qualified": ev_ok,
                    "ml_odds_winner": round(ml_odds_val, 3),
                    "selection_rule": "ML_IN_WINDOW",
                    "pass_reason": "" if ev_ok else f"ML EV {cand['ev_pct']:+.2f}% <= {min_ev_pct:+.1f}% floor",
                }

    # 2. Spread Fallback (ML < 1.45, ML > 1.75, or ML absent)
    fc_sp = fc_game_df[fc_game_df["market"] == "spread"]
    cands: list[dict[str, Any]] = []
    if not fc_sp.empty:
        for _, row in fc_sp.iterrows():
            raw_od = pd.to_numeric(row.get(side_od_col), errors="coerce")
            raw_sp = pd.to_numeric(row.get(side_sp_col), errors="coerce")
            raw_pr = pd.to_numeric(row.get(side_pr_col), errors="coerce")
            if pd.isna(raw_od) or pd.isna(raw_sp):
                continue
            od_f = float(raw_od)
            if not (odds_min <= od_f <= odds_max):
                continue
            mkt_p = float(raw_pr) if pd.notna(raw_pr) and 0.0 < float(raw_pr) < 1.0 else (1.0 / od_f)
            cands.append(
                evaluate_symmetric_candidate(
                    market_code="spread",
                    side_tri=winner_tri,
                    winner_is_home=winner_is_home,
                    spread_num=float(raw_sp),
                    odds_num=od_f,
                    mkt_devig_p=mkt_p,
                    mu_anchored_home=mu_anchored_home,
                    mu_mkt_home=mu_mkt_home,
                    sigma_mkt=sigma_mkt,
                    sigma_inj=sigma_inj,
                )
            )

    if not cands:
        return {
            "has_pick": False,
            "ev_qualified": False,
            "ml_odds_winner": round(ml_odds_val, 3) if pd.notna(ml_odds_val) else None,
            "selection_rule": "NO_WINDOW_LINE",
            "pass_reason": f"No {winner_tri} spread available in [{odds_min:.2f}, {odds_max:.2f}]",
        }

    if pd.isna(ml_odds_val):
        rule = "SPREAD_NO_ML"
    elif ml_odds_val < odds_min:
        rule = "SPREAD_SHORT_ML"
    else:
        rule = "SPREAD_LONG_ML"

    plus_ev = [c for c in cands if c["ev_pct"] > float(min_ev_pct)]
    if plus_ev:
        best = max(plus_ev, key=lambda c: (c["model_p"], c["ev_pct"], c["spread_num"]))
        return {
            **best,
            "has_pick": True,
            "ev_qualified": True,
            "ml_odds_winner": round(ml_odds_val, 3) if pd.notna(ml_odds_val) else None,
            "selection_rule": rule,
            "pass_reason": "",
            "n_window_spreads": len(cands),
            "n_plus_ev_spreads": len(plus_ev),
        }

    # No +EV spread in window -> pick safest (highest P(Hit)) for board display, marked PASS
    safest = max(cands, key=lambda c: (c["model_p"], c["ev_pct"], c["spread_num"]))
    return {
        **safest,
        "has_pick": True,
        "ev_qualified": False,
        "ml_odds_winner": round(ml_odds_val, 3) if pd.notna(ml_odds_val) else None,
        "selection_rule": rule,
        "pass_reason": f"Best spread EV {safest['ev_pct']:+.2f}% <= {min_ev_pct:+.1f}% floor",
        "n_window_spreads": len(cands),
        "n_plus_ev_spreads": 0,
    }


def detect_game_flags(
    winner_is_home: bool,
    h_max_q_impact: float,
    a_max_q_impact: float,
    h_b2b: bool,
    a_b2b: bool,
    cdn_open_home_spread: float,
    cdn_curr_home_spread: float,
    is_underdog_pick: bool,
    q_star_pts: float = DEFAULT_Q_STAR_PTS,
    adverse_cdn_pts: float = DEFAULT_ADVERSE_CDN_SPREAD_PTS,
) -> tuple[list[str], float]:
    """Compute transparent 8:30 PM WAT risk & context flags and directional adverse CDN spread move (pts).

    Positive `adverse_cdn_move_pts` means the sharp NBA CDN consensus moved AGAINST our projected winner.
    """
    flags: list[str] = []
    if is_underdog_pick:
        flags.append("UNDERDOG")

    max_q = max(float(h_max_q_impact or 0.0), float(a_max_q_impact or 0.0))
    if max_q >= float(q_star_pts):
        flags.append("Q-STAR")

    if h_b2b or a_b2b:
        flags.append("B2B-INJ?")

    adverse_move = 0.0
    if pd.notna(cdn_open_home_spread) and pd.notna(cdn_curr_home_spread):
        # For Home winner, home_spread getting MORE positive (e.g. -5.5 -> -3.5, diff = +2.0) is adverse.
        # For Away winner, home_spread getting MORE negative (e.g. +2.5 -> +0.5, diff = -2.0) is adverse.
        delta_h_sp = float(cdn_curr_home_spread) - float(cdn_open_home_spread)
        adverse_move = delta_h_sp if winner_is_home else -delta_h_sp
        if adverse_move >= float(adverse_cdn_pts):
            flags.append(f"SHARP-FADE({adverse_move:+.1f}p)")

    return flags, round(float(adverse_move), 2)


def rank_board_and_select_top5(
    game_rows: list[dict[str, Any]],
    top_n: int = 5,
    min_ev_pct: float = 0.0,
    block_q_star: bool = False,
    block_adverse_move: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rank all eligible upcoming games by Pick P(Hit) descending and assign Top-N BET vs PASS tiers.

    Defaults reflect Phase 2 engineering policy:
    - `block_q_star=False`: Q-stars are penalized mathematically via sigma_inj + flagged `[Q-STAR]` (not hard-banned).
    - `block_adverse_move=True`: Sharp NBA CDN steam >= 1.5 pts against our projected winner hard-blocks Top-5 BET.
    """
    ranked = sorted(
        game_rows,
        key=lambda r: (
            bool(r.get("has_pick", False)),
            float(r.get("pick_model_p") if r.get("pick_model_p") is not None else -1.0),
            float(r.get("pick_ev_pct") if r.get("pick_ev_pct") is not None else -999.0),
        ),
        reverse=True,
    )

    bets: list[dict[str, Any]] = []
    out_board: list[dict[str, Any]] = []

    for idx, row in enumerate(ranked, start=1):
        rec = dict(row)
        rec["board_rank"] = idx
        flags = list(rec.get("flags", []))
        has_q_star = "Q-STAR" in flags
        has_sharp_fade = any(str(f).startswith("SHARP-FADE") for f in flags)

        block_reasons: list[str] = []
        if not rec.get("has_pick", False):
            block_reasons.append(rec.get("pass_reason") or "No line in [1.45, 1.75]")
        elif not rec.get("ev_qualified", False) or float(rec.get("pick_ev_pct", -999.0)) <= float(min_ev_pct):
            block_reasons.append(rec.get("pass_reason") or f"EV <= {min_ev_pct:+.1f}%")

        if block_adverse_move and has_sharp_fade:
            block_reasons.append(f"Sharp CDN fade ({rec.get('adverse_cdn_move_pts', 0.0):+.1f}p against pick)")
        if block_q_star and has_q_star:
            block_reasons.append("Q-STAR hard block enabled")

        if not block_reasons and len(bets) < int(top_n):
            rec["tier"] = f"BET #{len(bets) + 1}"
            rec["is_bet"] = True
            rec["bet_rank"] = len(bets) + 1
            rec["block_reasons"] = []
            bets.append(rec)
        else:
            if not block_reasons:
                block_reasons.append(f"Outside Top-{top_n} cutoff")
            rec["tier"] = "PASS"
            rec["is_bet"] = False
            rec["bet_rank"] = None
            rec["block_reasons"] = block_reasons

        out_board.append(rec)

    return out_board, bets
