"""Evaluation metrics, calibration, paired bootstrap significance, and WAT injury-uncertainty stress tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from .margin_models import MODEL_NAMES, PHASE1_5_MODEL_NAMES


def compute_model_metrics(
    df: pd.DataFrame,
    model_name: str,
    mu_col: str | None = None,
    sigma_col: str | None = None,
    p_col: str | None = None,
) -> dict[str, Any]:
    """Compute margin error, R^2, calibration slope, winner accuracy, Brier, log loss, NLL, and Top-5 hit rate."""
    if df is None or df.empty:
        return {"n_games": 0}

    mu_c = mu_col or f"mu_{model_name}"
    sg_c = sigma_col or f"sigma_{model_name}"
    p_c = p_col or f"p_home_{model_name}"

    y = df["actual_margin"].to_numpy(dtype=float)
    y_win = df["home_win"].to_numpy(dtype=float)
    mu = df[mu_c].to_numpy(dtype=float)
    sigma = np.maximum(1.0, df[sg_c].to_numpy(dtype=float))
    p_home = np.clip(df[p_c].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)

    err = y - mu
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    bias = float(np.mean(err))
    emp_sd = float(np.std(err, ddof=1)) if len(err) > 1 else 0.0

    # Out-of-sample R^2 (1 - MSE / Var(y)) and linear calibration slope (actual ~ a + b*mu)
    y_var = float(np.var(y))
    r2 = (1.0 - mse / y_var) if y_var > 1e-9 else 0.0
    mu_var = float(np.var(mu))
    if mu_var > 1e-9 and len(y) > 2:
        cal_slope, cal_intercept = [float(v) for v in np.polyfit(mu, y, 1)]
    else:
        cal_slope, cal_intercept = 0.0, float(np.mean(y))

    pred_home = (mu >= 0.0).astype(float)
    win_acc = float(np.mean(pred_home == y_win))
    brier = float(np.mean((p_home - y_win) ** 2))
    log_loss = float(-np.mean(y_win * np.log(p_home) + (1.0 - y_win) * np.log(1.0 - p_home)))
    gauss_nll = float(np.mean(0.5 * np.log(2.0 * np.pi * sigma ** 2) + 0.5 * ((err / sigma) ** 2)))

    pick_p = np.where(mu >= 0.0, p_home, 1.0 - p_home)
    pick_hit = (pred_home == y_win).astype(float)

    cal_rows, ece_all, ece_55_75 = compute_calibration_table(pick_p, pick_hit)

    tmp = pd.DataFrame({
        "game_date": df["game_date"].to_numpy(),
        "pick_p": pick_p,
        "pick_hit": pick_hit,
        "abs_err": np.abs(err),
    })
    top5_mask = tmp.groupby("game_date")["pick_p"].rank(method="first", ascending=False) <= 5
    top5 = tmp[top5_mask]
    top5_hit = float(top5["pick_hit"].mean()) if not top5.empty else 0.0
    top5_pred_p = float(top5["pick_p"].mean()) if not top5.empty else 0.0
    top5_mae = float(top5["abs_err"].mean()) if not top5.empty else 0.0

    close_mask = np.abs(mu) <= 4.0
    road_mask = mu < 0.0
    close_acc = float(np.mean(pick_hit[close_mask])) if np.any(close_mask) else 0.0
    road_acc = float(np.mean(pick_hit[road_mask])) if np.any(road_mask) else 0.0

    return {
        "n_games": int(len(df)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "cal_slope": round(cal_slope, 4),
        "cal_intercept": round(cal_intercept, 4),
        "bias": round(bias, 4),
        "emp_resid_sd": round(emp_sd, 4),
        "mean_pred_sigma": round(float(np.mean(sigma)), 4),
        "win_acc_pct": round(win_acc * 100.0, 2),
        "brier": round(brier, 5),
        "log_loss": round(log_loss, 5),
        "gauss_nll": round(gauss_nll, 5),
        "ece_all_pct": round(ece_all * 100.0, 2),
        "ece_55_75_pct": round(ece_55_75 * 100.0, 2),
        "top5_n": int(len(top5)),
        "top5_pred_p_pct": round(top5_pred_p * 100.0, 2),
        "top5_hit_pct": round(top5_hit * 100.0, 2),
        "top5_mae": round(top5_mae, 4),
        "close_game_n": int(np.sum(close_mask)),
        "close_game_acc_pct": round(close_acc * 100.0, 2),
        "road_pick_n": int(np.sum(road_mask)),
        "road_pick_acc_pct": round(road_acc * 100.0, 2),
        "calibration": cal_rows,
    }


def compute_calibration_table(
    pick_p: np.ndarray,
    pick_hit: np.ndarray,
) -> tuple[list[dict[str, Any]], float, float]:
    """Compute binned calibration table, overall ECE, and [0.55, 0.75] target-window ECE."""
    bins = [
        ("50-55%", 0.50, 0.55),
        ("55-60%", 0.55, 0.60),
        ("60-65%", 0.60, 0.65),
        ("65-70%", 0.65, 0.70),
        ("70-75%", 0.70, 0.75),
        ("75%+", 0.75, 1.01),
    ]
    rows: list[dict[str, Any]] = []
    n_tot = len(pick_p)
    ece_all = 0.0
    ece_w_num = 0.0
    ece_w_den = 0

    for label, lo, hi in bins:
        mask = (pick_p >= lo) & (pick_p < hi)
        n = int(np.sum(mask))
        if n == 0:
            rows.append({"bin": label, "n": 0, "pred_p_pct": None, "actual_pct": None, "gap_pct": None})
            continue
        mp = float(np.mean(pick_p[mask]))
        ma = float(np.mean(pick_hit[mask]))
        gap = ma - mp
        ece_all += (n / max(1, n_tot)) * abs(gap)
        if lo >= 0.55 and hi <= 0.75:
            ece_w_num += n * abs(gap)
            ece_w_den += n
        rows.append({
            "bin": label,
            "n": n,
            "pred_p_pct": round(mp * 100.0, 2),
            "actual_pct": round(ma * 100.0, 2),
            "gap_pct": round(gap * 100.0, 2),
        })

    ece_55_75 = (ece_w_num / ece_w_den) if ece_w_den > 0 else 0.0
    return rows, ece_all, ece_55_75


def paired_bootstrap_diff(
    df: pd.DataFrame,
    model_new: str,
    model_base: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Date-clustered paired bootstrap testing whether model_new beats model_base in RMSE and Brier."""
    if df is None or df.empty:
        return {"rmse_diff": 0.0, "rmse_p_value": 1.0, "brier_diff": 0.0, "brier_p_value": 1.0}

    y = df["actual_margin"].to_numpy(dtype=float)
    y_win = df["home_win"].to_numpy(dtype=float)

    se_new = (y - df[f"mu_{model_new}"].to_numpy(dtype=float)) ** 2
    se_base = (y - df[f"mu_{model_base}"].to_numpy(dtype=float)) ** 2
    br_new = (df[f"p_home_{model_new}"].to_numpy(dtype=float) - y_win) ** 2
    br_base = (df[f"p_home_{model_base}"].to_numpy(dtype=float) - y_win) ** 2

    dates = df["game_date"].to_numpy()
    uniq_dates = np.unique(dates)
    idx_by_date = [np.where(dates == d)[0] for d in uniq_dates]
    n_days = len(idx_by_date)

    day_cnt = np.array([len(ix) for ix in idx_by_date], dtype=float)
    day_se_new = np.array([float(np.sum(se_new[ix])) for ix in idx_by_date])
    day_se_base = np.array([float(np.sum(se_base[ix])) for ix in idx_by_date])
    day_br_new = np.array([float(np.sum(br_new[ix])) for ix in idx_by_date])
    day_br_base = np.array([float(np.sum(br_base[ix])) for ix in idx_by_date])

    obs_rmse_diff = float(np.sqrt(np.mean(se_new)) - np.sqrt(np.mean(se_base)))
    obs_brier_diff = float(np.mean(br_new) - np.mean(br_base))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_days, size=(n_boot, n_days))
    tot_n = np.sum(day_cnt[draws], axis=1)
    boot_rmse_diff = (
        np.sqrt(np.sum(day_se_new[draws], axis=1) / tot_n)
        - np.sqrt(np.sum(day_se_base[draws], axis=1) / tot_n)
    )
    boot_brier_diff = (
        np.sum(day_br_new[draws], axis=1) / tot_n
        - np.sum(day_br_base[draws], axis=1) / tot_n
    )

    rmse_p = float(np.mean(boot_rmse_diff >= 0.0))
    brier_p = float(np.mean(boot_brier_diff >= 0.0))

    return {
        "rmse_diff": round(obs_rmse_diff, 4),
        "rmse_ci95": [round(float(np.percentile(boot_rmse_diff, 2.5)), 4), round(float(np.percentile(boot_rmse_diff, 97.5)), 4)],
        "rmse_p_value": round(rmse_p, 4),
        "brier_diff": round(obs_brier_diff, 5),
        "brier_ci95": [round(float(np.percentile(boot_brier_diff, 2.5)), 5), round(float(np.percentile(boot_brier_diff, 97.5)), 5)],
        "brier_p_value": round(brier_p, 4),
    }


def evaluate_wat_uncertainty_stress_test(
    df: pd.DataFrame,
    mask_rates: tuple[float, ...] = (0.20, 0.35),
    p_play_q: float = 0.50,
    seed: int = 2026,
    mu_col: str = "mu_dynamic_sigma_B4",
    sigma_col: str = "sigma_dynamic_sigma_B4",
    h_det_col: str = "h_inj_details",
    a_det_col: str = "a_inj_details",
    beta_col: str = "beta_inj",
) -> dict[str, Any]:
    """Simulate 8:30-9:00 PM WAT afternoon injury uncertainty by masking a fraction of real absences as Q."""
    if df is None or df.empty:
        return {}

    results: dict[str, Any] = {}
    mu_clean = df[mu_col].to_numpy(dtype=float)
    sigma_clean = df[sigma_col].to_numpy(dtype=float)
    beta_inj = df[beta_col].to_numpy(dtype=float) if beta_col in df.columns else np.ones(len(df))
    h_dets_list = df[h_det_col].tolist()
    a_dets_list = df[a_det_col].tolist()

    for rate in mask_rates:
        rng = np.random.default_rng(seed + int(round(rate * 1000)))
        mu_noisy = mu_clean.copy()
        inj_var = np.zeros(len(df), dtype=float)
        n_q_events = 0

        for i in range(len(df)):
            b = float(beta_inj[i])
            for d in (h_dets_list[i] or []):
                if rng.random() < rate:
                    delta = float(d["impact_pts"]) * b
                    mu_noisy[i] += p_play_q * delta
                    inj_var[i] += p_play_q * (1.0 - p_play_q) * (delta ** 2)
                    n_q_events += 1
            for d in (a_dets_list[i] or []):
                if rng.random() < rate:
                    delta = float(d["impact_pts"]) * b
                    mu_noisy[i] -= p_play_q * delta
                    inj_var[i] += p_play_q * (1.0 - p_play_q) * (delta ** 2)
                    n_q_events += 1

        sigma_uninflated = sigma_clean.copy()
        sigma_inflated = np.sqrt(sigma_clean ** 2 + inj_var)

        eval_df = df[["game_date", "actual_margin", "home_win"]].copy()
        eval_df["mu_uninf"] = mu_noisy
        eval_df["sigma_uninf"] = sigma_uninflated
        eval_df["p_home_uninf"] = norm.cdf(mu_noisy / sigma_uninflated)

        eval_df["mu_inf"] = mu_noisy
        eval_df["sigma_inf"] = sigma_inflated
        eval_df["p_home_inf"] = norm.cdf(mu_noisy / sigma_inflated)

        m_uninf = compute_model_metrics(eval_df, "uninf", "mu_uninf", "sigma_uninf", "p_home_uninf")
        m_inf = compute_model_metrics(eval_df, "inf", "mu_inf", "sigma_inf", "p_home_inf")

        results[f"mask_{int(round(rate * 100))}pct"] = {
            "mask_rate": rate,
            "n_q_events_simulated": n_q_events,
            "games_with_q_var": int(np.sum(inj_var > 0.0)),
            "uninflated_sigma": {
                "mae": m_uninf["mae"],
                "rmse": m_uninf["rmse"],
                "brier": m_uninf["brier"],
                "gauss_nll": m_uninf["gauss_nll"],
                "ece_55_75_pct": m_uninf["ece_55_75_pct"],
                "top5_pred_p_pct": m_uninf["top5_pred_p_pct"],
                "top5_hit_pct": m_uninf["top5_hit_pct"],
            },
            "inflated_sigma": {
                "mae": m_inf["mae"],
                "rmse": m_inf["rmse"],
                "brier": m_inf["brier"],
                "gauss_nll": m_inf["gauss_nll"],
                "ece_55_75_pct": m_inf["ece_55_75_pct"],
                "top5_pred_p_pct": m_inf["top5_pred_p_pct"],
                "top5_hit_pct": m_inf["top5_hit_pct"],
            },
            "brier_delta_inf_minus_uninf": round(m_inf["brier"] - m_uninf["brier"], 6),
            "nll_delta_inf_minus_uninf": round(m_inf["gauss_nll"] - m_uninf["gauss_nll"], 6),
            "top5_calibration_gap_uninf": round(abs(m_uninf["top5_hit_pct"] - m_uninf["top5_pred_p_pct"]), 2),
            "top5_calibration_gap_inf": round(abs(m_inf["top5_hit_pct"] - m_inf["top5_pred_p_pct"]), 2),
        }

    return results


def compute_segment_breakdown(
    df: pd.DataFrame,
    model_names: list[str],
    inj_col: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Break down RMSE and R^2 by season phase (Early/Mid/Late) and high-injury games."""
    if df is None or df.empty:
        return {}
    min_gp = np.minimum(df["home_gp"].to_numpy(dtype=int), df["away_gp"].to_numpy(dtype=int))
    segments: list[tuple[str, np.ndarray]] = [
        ("early_gp_0_14", (min_gp >= 0) & (min_gp < 15)),
        ("mid_gp_15_59", (min_gp >= 15) & (min_gp < 60)),
        ("late_gp_60_plus", min_gp >= 60),
    ]
    if inj_col and inj_col in df.columns:
        inj_abs = df[inj_col].abs().to_numpy(dtype=float)
        segments.append(("high_inj_ge_1_5", inj_abs >= 1.5))
        segments.append(("low_inj_lt_1_5", inj_abs < 1.5))

    out: dict[str, dict[str, Any]] = {}
    for label, mask in segments:
        sub = df[mask]
        if sub.empty:
            continue
        y = sub["actual_margin"].to_numpy(dtype=float)
        y_var = float(np.var(y))
        row: dict[str, Any] = {"n": int(len(sub)), "raw_y_sd": round(float(np.std(y, ddof=1)), 3)}
        for m in model_names:
            err = y - sub[f"mu_{m}"].to_numpy(dtype=float)
            mse = float(np.mean(err ** 2))
            row[m] = {
                "rmse": round(float(np.sqrt(mse)), 3),
                "r2": round(1.0 - mse / y_var, 4) if y_var > 1e-9 else 0.0,
            }
        out[label] = row
    return out


def build_vig_hurdle_diagnostic(metrics: dict[str, Any], raw_y_sd: float | None = None) -> dict[str, Any]:
    """Explicitly labeled parametric vig-hurdle comparison against Football.com's measured overround."""
    r2 = metrics.get("r2") or 0.0
    era_sd = raw_y_sd or 15.98
    closing_r2_lo, closing_r2_hi = 0.25, 0.27
    closing_rmse_band = [
        round(float(np.sqrt(1.0 - closing_r2_hi) * era_sd), 2),
        round(float(np.sqrt(1.0 - closing_r2_lo) * era_sd), 2),
    ]
    return {
        "note": (
            "Parametric diagnostic only (no historical closing odds fabricated). "
            "Football.com measured overround from audit_intermediate.json: "
            "Moneyline 3.01% (avg hold 2.92%), Spread 4.00% (avg hold 3.85%)."
        ),
        "football_com_ml_hold_pct": 2.92,
        "football_com_spread_hold_pct": 3.85,
        "breakeven_hit_rate_at_1_45_pct": round(100.0 / 1.45, 2),
        "breakeven_hit_rate_at_1_60_pct": round(100.0 / 1.60, 2),
        "breakeven_hit_rate_at_1_75_pct": round(100.0 / 1.75, 2),
        "model_rmse": metrics.get("rmse"),
        "model_mae": metrics.get("mae"),
        "model_r2": r2,
        "model_brier": metrics.get("brier"),
        "era_raw_margin_sd": round(era_sd, 3),
        "era_implied_closing_line_rmse_band": closing_rmse_band,
        "standalone_vs_market_assessment": (
            "Model R^2 is inside closing-line territory (>=0.250); strong standalone + market-anchor candidate."
            if r2 >= 0.250
            else (
                "Model R^2 is approaching closing lines (0.240-0.250); best deployed market-anchored with live CLV validation."
                if r2 >= 0.240
                else "Model R^2 trails closing-line territory (<0.240); do not deploy standalone without market anchoring."
            )
        ),
    }


def evaluate_all_models(
    pred_df: pd.DataFrame,
    core_eval_seasons: list[str],
    wat_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Phase 1 overall + per-season metrics, bootstrap significance, stress tests, and Go/No-Go gate."""
    core_df = pred_df[pred_df["season"].isin(core_eval_seasons)].copy()
    overall = {m: compute_model_metrics(core_df, m) for m in MODEL_NAMES}

    per_season: dict[str, dict[str, Any]] = {}
    all_seasons_present = list(dict.fromkeys(pred_df["season"].tolist()))
    for s in all_seasons_present:
        sub = pred_df[pred_df["season"] == s]
        per_season[s] = {m: compute_model_metrics(sub, m) for m in MODEL_NAMES}

    boot_b4_vs_a = paired_bootstrap_diff(core_df, "dynamic_sigma_B4", "baseline_A")
    boot_b3_vs_b1 = paired_bootstrap_diff(core_df, "context_4f_B3", "sos_ridge_B1")
    wat_stress = evaluate_wat_uncertainty_stress_test(core_df)
    raw_sd = float(core_df["actual_margin"].std(ddof=1)) if len(core_df) > 1 else 15.98
    vig_diag = build_vig_hurdle_diagnostic(overall["dynamic_sigma_B4"], raw_y_sd=raw_sd)

    beats_every_season = True
    for s in core_eval_seasons:
        if s not in per_season or per_season[s]["baseline_A"]["n_games"] == 0:
            beats_every_season = False
            continue
        b4_s = per_season[s]["dynamic_sigma_B4"]
        a_s = per_season[s]["baseline_A"]
        if not (b4_s["rmse"] < a_s["rmse"] and b4_s["brier"] < a_s["brier"]):
            beats_every_season = False

    gate_1_beats_baseline = (
        beats_every_season
        and boot_b4_vs_a["rmse_p_value"] < 0.05
        and boot_b4_vs_a["brier_p_value"] < 0.05
    )
    b4_all = overall["dynamic_sigma_B4"]
    gate_2_accuracy_cal = (
        b4_all["rmse"] <= 12.8
        and b4_all["mae"] <= 10.0
        and b4_all["ece_55_75_pct"] <= 2.5
    )
    m20 = wat_stress.get("mask_20pct", {})
    gate_3_wat_resilience = (
        bool(m20)
        and m20["brier_delta_inf_minus_uninf"] <= 0.0005
        and m20["nll_delta_inf_minus_uninf"] <= 0.001
    )

    go_nogo = {
        "gate_1_strict_baseline_improvement": {
            "passed": bool(gate_1_beats_baseline),
            "beats_every_core_season": bool(beats_every_season),
            "rmse_diff": boot_b4_vs_a["rmse_diff"],
            "rmse_p_value": boot_b4_vs_a["rmse_p_value"],
            "brier_diff": boot_b4_vs_a["brier_diff"],
            "brier_p_value": boot_b4_vs_a["brier_p_value"],
        },
        "gate_2_accuracy_and_calibration": {
            "passed": bool(gate_2_accuracy_cal),
            "rmse": b4_all["rmse"],
            "rmse_target": "<= 12.80",
            "mae": b4_all["mae"],
            "mae_target": "<= 10.00",
            "ece_55_75_pct": b4_all["ece_55_75_pct"],
            "ece_target": "<= 2.50%",
        },
        "gate_3_wat_injury_uncertainty": {
            "passed": bool(gate_3_wat_resilience),
            "brier_delta_20pct_mask": m20.get("brier_delta_inf_minus_uninf"),
            "nll_delta_20pct_mask": m20.get("nll_delta_inf_minus_uninf"),
        },
        "overall_verdict": "GO" if (gate_1_beats_baseline and gate_2_accuracy_cal and gate_3_wat_resilience) else "NO-GO / REVIEW",
    }

    return {
        "suite": "phase1",
        "model_names": MODEL_NAMES,
        "core_eval_seasons": core_eval_seasons,
        "overall": overall,
        "per_season": per_season,
        "segments": compute_segment_breakdown(core_df, MODEL_NAMES, inj_col="raw_net_inj_B2"),
        "bootstrap_B4_vs_A": boot_b4_vs_a,
        "bootstrap_B3_vs_B1": boot_b3_vs_b1,
        "wat_injury_stress_test": wat_stress,
        "wat_schedule_audit": wat_audit or {},
        "vig_hurdle_diagnostic": vig_diag,
        "go_nogo": go_nogo,
    }


def evaluate_phase1_5_models(
    pred_df: pd.DataFrame,
    core_eval_seasons: list[str],
    wat_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Phase 1.5 ablation metrics (baseline_A, phase1_B3, C1-C4), segments, bootstraps, and era-aware gates."""
    core_df = pred_df[pred_df["season"].isin(core_eval_seasons)].copy()
    overall = {m: compute_model_metrics(core_df, m) for m in PHASE1_5_MODEL_NAMES}

    per_season: dict[str, dict[str, Any]] = {}
    all_seasons_present = list(dict.fromkeys(pred_df["season"].tolist()))
    for s in all_seasons_present:
        sub = pred_df[pred_df["season"] == s]
        per_season[s] = {m: compute_model_metrics(sub, m) for m in PHASE1_5_MODEL_NAMES}

    boot_c4_vs_a = paired_bootstrap_diff(core_df, "v2_full_context_C4", "baseline_A")
    boot_c4_vs_b3 = paired_bootstrap_diff(core_df, "v2_full_context_C4", "phase1_B3")
    boot_c2_vs_c1 = paired_bootstrap_diff(core_df, "v2_blowout_damped_C2", "v2_sos_decoupled_C1")
    boot_c3_vs_c1 = paired_bootstrap_diff(core_df, "v2_roster_inj_C3", "v2_sos_decoupled_C1")
    boot_c4_vs_c3 = paired_bootstrap_diff(core_df, "v2_full_context_C4", "v2_roster_inj_C3")

    wat_stress = evaluate_wat_uncertainty_stress_test(
        core_df,
        mu_col="mu_v2_full_context_C4",
        sigma_col="sigma_v2_full_context_C4",
        h_det_col="h_inj_details_v2",
        a_det_col="a_inj_details_v2",
        beta_col="beta_inj_v2",
    )
    raw_sd = float(core_df["actual_margin"].std(ddof=1)) if len(core_df) > 1 else 15.98
    vig_diag = build_vig_hurdle_diagnostic(overall["v2_full_context_C4"], raw_y_sd=raw_sd)

    beats_a_every_season = True
    for s in core_eval_seasons:
        if s not in per_season or per_season[s]["baseline_A"]["n_games"] == 0:
            beats_a_every_season = False
            continue
        c4_s = per_season[s]["v2_full_context_C4"]
        a_s = per_season[s]["baseline_A"]
        if not (c4_s["rmse"] < a_s["rmse"] and c4_s["brier"] < a_s["brier"]):
            beats_a_every_season = False

    gate_1 = (
        beats_a_every_season
        and boot_c4_vs_a["rmse_p_value"] < 0.01
        and boot_c4_vs_a["brier_p_value"] < 0.01
        and boot_c4_vs_b3["rmse_p_value"] < 0.05
    )
    c4_all = overall["v2_full_context_C4"]
    gate_2 = (
        c4_all["r2"] >= 0.250
        and c4_all["rmse"] <= 13.83
        and 0.95 <= c4_all["cal_slope"] <= 1.05
        and c4_all["ece_55_75_pct"] <= 2.0
    )
    m20 = wat_stress.get("mask_20pct", {})
    m35 = wat_stress.get("mask_35pct", {})
    gate_3 = (
        bool(m20)
        and m20["brier_delta_inf_minus_uninf"] <= 0.0005
        and m20["nll_delta_inf_minus_uninf"] <= 0.001
        and (not m35 or m35["nll_delta_inf_minus_uninf"] <= 0.001)
    )

    go_nogo = {
        "gate_1_strict_dominance": {
            "passed": bool(gate_1),
            "beats_baseline_every_core_season": bool(beats_a_every_season),
            "c4_vs_a_rmse_diff": boot_c4_vs_a["rmse_diff"],
            "c4_vs_a_rmse_p": boot_c4_vs_a["rmse_p_value"],
            "c4_vs_a_brier_diff": boot_c4_vs_a["brier_diff"],
            "c4_vs_a_brier_p": boot_c4_vs_a["brier_p_value"],
            "c4_vs_b3_rmse_diff": boot_c4_vs_b3["rmse_diff"],
            "c4_vs_b3_rmse_p": boot_c4_vs_b3["rmse_p_value"],
        },
        "gate_2_era_accuracy_and_calibration": {
            "passed": bool(gate_2),
            "r2": c4_all["r2"],
            "r2_target": ">= 0.250",
            "rmse": c4_all["rmse"],
            "rmse_target": "<= 13.83",
            "cal_slope": c4_all["cal_slope"],
            "slope_target": "[0.95, 1.05]",
            "ece_55_75_pct": c4_all["ece_55_75_pct"],
            "ece_target": "<= 2.00%",
        },
        "gate_3_wat_injury_uncertainty": {
            "passed": bool(gate_3),
            "brier_delta_20pct_mask": m20.get("brier_delta_inf_minus_uninf"),
            "nll_delta_20pct_mask": m20.get("nll_delta_inf_minus_uninf"),
            "nll_delta_35pct_mask": m35.get("nll_delta_inf_minus_uninf"),
        },
        "overall_verdict": "GO" if (gate_1 and gate_2 and gate_3) else "NO-GO / REVIEW",
    }

    return {
        "suite": "phase1_5",
        "model_names": PHASE1_5_MODEL_NAMES,
        "core_eval_seasons": core_eval_seasons,
        "overall": overall,
        "per_season": per_season,
        "segments": compute_segment_breakdown(core_df, PHASE1_5_MODEL_NAMES, inj_col="raw_net_inj_C3"),
        "bootstraps": {
            "C4_vs_baseline_A": boot_c4_vs_a,
            "C4_vs_phase1_B3": boot_c4_vs_b3,
            "C2_vs_C1_blowout_damping": boot_c2_vs_c1,
            "C3_vs_C1_roster_inj": boot_c3_vs_c1,
            "C4_vs_C3_context_hca": boot_c4_vs_c3,
        },
        "wat_injury_stress_test": wat_stress,
        "wat_schedule_audit": wat_audit or {},
        "vig_hurdle_diagnostic": vig_diag,
        "go_nogo": go_nogo,
    }
