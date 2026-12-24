"""CLI runner for Phase 1 & Phase 1.5 Walk-Forward Validation of NBA Match Winner & Margin Models.

Usage:
    .venv/bin/python validate_phase1_margin.py --suite phase1_5 --include-current --wat-cutoff 20:30
    .venv/bin/python validate_phase1_margin.py --suite phase1 --include-current --wat-cutoff 20:30
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from nba_toolkit import NBAClient, current_season
from pipeline_common import sanitize_json_payload
from validation.data_loader import (
    audit_wat_schedule_cutoff,
    load_optional_closing_odds,
    load_season_bundle,
)
from validation.evaluator import evaluate_all_models, evaluate_phase1_5_models
from validation.margin_models import (
    MODEL_NAMES,
    RidgeModelConfig,
    run_phase1_5_walkforward_backtest,
    run_walkforward_backtest,
)


def _parse_hhmm(val: str) -> tuple[int, int]:
    parts = str(val).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM for --wat-cutoff, got {val!r}")
    return int(parts[0]), int(parts[1])


def _print_report(report: dict) -> None:
    suite = report.get("suite", "phase1")
    model_names = report.get("model_names", MODEL_NAMES)
    champion = "v2_full_context_C4" if suite == "phase1_5" else "dynamic_sigma_B4"

    print("\n" + "=" * 98)
    print(f"{suite.upper()} WALK-FORWARD VALIDATION REPORT — SYMMETRIC NBA MATCH WINNER & MARGIN ENGINE")
    print("=" * 98)

    core_s = report["core_eval_seasons"]
    overall = report["overall"]
    print(f"\n### 1. Core Out-of-Sample Ablation Table (Seasons: {', '.join(core_s)})")
    hdr = (
        f"{'Model':<22} {'N':>5} {'MAE':>7} {'RMSE':>7} {'R^2':>7} {'Slope':>6} "
        f"{'Win%':>6} {'Brier':>8} {'NLL':>7} {'ECE55-75':>9} {'Top5%':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for m in model_names:
        r = overall[m]
        print(
            f"{m:<22} {r['n_games']:>5} {r['mae']:>7.3f} {r['rmse']:>7.3f} {r['r2']:>7.4f} {r['cal_slope']:>6.3f} "
            f"{r['win_acc_pct']:>5.2f}% {r['brier']:>8.5f} "
            f"{r['gauss_nll']:>7.4f} {r['ece_55_75_pct']:>8.2f}% {r['top5_hit_pct']:>6.2f}%"
        )

    if suite == "phase1_5":
        print("\n### 1b. Paired Cluster Bootstrap Diagnostics")
        for label, b in report["bootstraps"].items():
            print(
                f"  {label:<26}: dRMSE={b['rmse_diff']:+.4f} (CI {b['rmse_ci95']}, p={b['rmse_p_value']:.4f}) | "
                f"dBrier={b['brier_diff']:+.5f} (CI {b['brier_ci95']}, p={b['brier_p_value']:.4f})"
            )
    else:
        boot = report["bootstrap_B4_vs_A"]
        print(
            f"\nPaired Cluster Bootstrap (B4 vs Baseline A): "
            f"RMSE diff = {boot['rmse_diff']:+.4f} (95% CI {boot['rmse_ci95']}, p = {boot['rmse_p_value']:.4f}) | "
            f"Brier diff = {boot['brier_diff']:+.5f} (95% CI {boot['brier_ci95']}, p = {boot['brier_p_value']:.4f})"
        )

    segs = report.get("segments", {})
    if segs:
        print("\n### 2. Segment RMSE Breakdown (Early / Mid / Late / High-Injury)")
        cols_show = [m for m in ("baseline_A", "phase1_B3", "v2_sos_decoupled_C1", "v2_blowout_damped_C2", "v2_roster_inj_C3", "v2_full_context_C4") if m in model_names]
        if not cols_show:
            cols_show = model_names
        shdr = f"{'Segment':<18} {'N':>5} {'RawSD':>6} " + " ".join(f"{c[-9:]:>10}" for c in cols_show)
        print(shdr)
        for slabel, sdict in segs.items():
            vals = " ".join(f"{sdict[c]['rmse']:>10.3f}" for c in cols_show)
            print(f"{slabel:<18} {sdict['n']:>5} {sdict['raw_y_sd']:>6.3f} {vals}")

    print(f"\n### 3. Per-Season Stability (baseline_A vs. {champion})")
    print(f"{'Season':<10} {'N':>5} {'A_RMSE':>8} {'New_RMSE':>9} {'dRMSE':>8} {'New_R^2':>8} {'A_Brier':>9} {'New_Brier':>10} {'New_Win%':>9}")
    for s, m_dict in report["per_season"].items():
        a = m_dict["baseline_A"]
        ch = m_dict[champion]
        if a["n_games"] == 0:
            continue
        print(
            f"{s:<10} {ch['n_games']:>5} {a['rmse']:>8.3f} {ch['rmse']:>9.3f} {ch['rmse'] - a['rmse']:>+8.3f} "
            f"{ch['r2']:>8.4f} {a['brier']:>9.5f} {ch['brier']:>10.5f} {ch['win_acc_pct']:>8.2f}%"
        )

    print(f"\n### 4. {champion} Probability Calibration (Core Seasons)")
    print(f"{'Bin':<10} {'N':>6} {'Pred P%':>9} {'Actual%':>9} {'Gap%':>8}")
    for row in overall[champion]["calibration"]:
        if row["n"] == 0:
            continue
        print(f"{row['bin']:<10} {row['n']:>6} {row['pred_p_pct']:>8.2f}% {row['actual_pct']:>8.2f}% {row['gap_pct']:>+7.2f}%")

    print(f"\n### 5. 8:30 PM WAT Afternoon Injury-Uncertainty Stress Test ({champion})")
    for k, st in report["wat_injury_stress_test"].items():
        u = st["uninflated_sigma"]
        inf = st["inflated_sigma"]
        print(
            f"  [{k}] Q-events={st['n_q_events_simulated']} ({st['games_with_q_var']} games) | "
            f"Uninflated Brier={u['brier']:.5f}, NLL={u['gauss_nll']:.4f}, Top5={u['top5_pred_p_pct']:.2f}%/{u['top5_hit_pct']:.2f}% | "
            f"Sigma-Inflated Brier={inf['brier']:.5f}, NLL={inf['gauss_nll']:.4f}, Top5={inf['top5_pred_p_pct']:.2f}%/{inf['top5_hit_pct']:.2f}%"
        )

    wa = report.get("wat_schedule_audit", {})
    if wa:
        print(f"\n### 6. WAT Schedule Cutoff Audit (Discard Tip-Offs Before {wa.get('cutoff_wat')})")
        print(
            f"  Total Games={wa.get('total_games')} | Eligible={wa.get('eligible_games')} | "
            f"Discarded={wa.get('discarded_games')} ({wa.get('discarded_pct')}%) | "
            f"Avg Eligible/Slate={wa.get('avg_eligible_per_slate')} | "
            f"Slates with >=5 Eligible Games={wa.get('pct_days_with_5_plus')}%"
        )

    vd = report["vig_hurdle_diagnostic"]
    print("\n### 7. Football.com Vig-Hurdle Diagnostic (Parametric — No Fabricated Odds)")
    print(f"  Era Raw Margin SD={vd['era_raw_margin_sd']} | Implied Closing-Line RMSE Band (R^2 0.25-0.27): {vd['era_implied_closing_line_rmse_band']}")
    print(f"  Model RMSE={vd['model_rmse']} | Model R^2={vd['model_r2']} | Model Brier={vd['model_brier']}")
    print(f"  Assessment: {vd['standalone_vs_market_assessment']}")

    gn = report["go_nogo"]
    print(f"\n### 8. {suite.upper()} Go / No-Go Verdict")
    for k, v in gn.items():
        if k == "overall_verdict":
            continue
        print(f"  {k}: {'PASS' if v['passed'] else 'FAIL'} ({v})")
    print(f"  >>> OVERALL VERDICT: {gn['overall_verdict']} <<<\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1 / 1.5 Walk-Forward NBA Winner & Margin Validation")
    parser.add_argument("--suite", choices=["phase1", "phase1_5"], default="phase1_5", help="Validation suite to run")
    parser.add_argument("--seed-season", default="2022-23", help="Prior-seed & initial training season")
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=["2023-24", "2024-25", "2025-26"],
        help="Core completed evaluation seasons",
    )
    parser.add_argument(
        "--include-current",
        action="store_true",
        help="Also include the current in-progress season as an extra YTD holdout",
    )
    parser.add_argument("--wat-cutoff", default="20:30", help="Discard games tipping before this WAT time (HH:MM)")
    parser.add_argument("--odds-csv", default=None, help="Optional path to user-supplied historical closing odds CSV")
    parser.add_argument("--output-json", default=None, help="Output JSON report path")
    args = parser.parse_args(argv)

    t0 = time.time()
    cutoff_h, cutoff_m = _parse_hhmm(args.wat_cutoff)
    nba = NBAClient()

    eval_seasons = list(args.seasons)
    curr_s = current_season()
    if args.include_current and curr_s not in eval_seasons and curr_s != args.seed_season:
        eval_seasons.append(curr_s)

    all_seasons = [args.seed_season, *eval_seasons]
    print(f"[{args.suite}] Loading cached/official NBA game & player logs for seasons: {all_seasons}")
    games_by_season, plogs_by_season = load_season_bundle(nba, all_seasons)
    for s in all_seasons:
        print(f"  {s}: {len(games_by_season[s])} canonical games | {len(plogs_by_season[s])} player-game rows")

    active_eval_seasons = [s for s in eval_seasons if len(games_by_season.get(s, [])) > 0]
    core_eval_seasons = [s for s in args.seasons if s in active_eval_seasons]

    cfg = RidgeModelConfig()
    print(f"[{args.suite}] Running strictly causal walk-forward backtest (seed={args.seed_season}, eval={active_eval_seasons})...")
    if args.suite == "phase1_5":
        pred_df, fitted_params = run_phase1_5_walkforward_backtest(
            games_by_season,
            plogs_by_season,
            seed_season=args.seed_season,
            eval_seasons=active_eval_seasons,
            cfg=cfg,
        )
    else:
        pred_df, fitted_params = run_walkforward_backtest(
            games_by_season,
            plogs_by_season,
            seed_season=args.seed_season,
            eval_seasons=active_eval_seasons,
            cfg=cfg,
        )

    sched_seasons = [s for s in ["2024-25", "2025-26", curr_s] if s in all_seasons]
    print(f"[{args.suite}] Auditing WAT schedule cutoff ({cutoff_h:02d}:{cutoff_m:02d} WAT) on seasons: {sched_seasons}")
    wat_audit = audit_wat_schedule_cutoff(
        nba, sched_seasons, cutoff_wat_hour=cutoff_h, cutoff_wat_minute=cutoff_m
    )

    odds_df = load_optional_closing_odds(args.odds_csv)
    if not odds_df.empty:
        print(f"[{args.suite}] Loaded {len(odds_df)} external closing odds rows from {args.odds_csv}")

    if args.suite == "phase1_5":
        report = evaluate_phase1_5_models(pred_df, core_eval_seasons=core_eval_seasons, wat_audit=wat_audit)
    else:
        report = evaluate_all_models(pred_df, core_eval_seasons=core_eval_seasons, wat_audit=wat_audit)

    report["fitted_params_by_season"] = fitted_params
    report["elapsed_seconds"] = round(time.time() - t0, 2)

    out_name = args.output_json or (
        "reports/phase1_5_validation_report.json" if args.suite == "phase1_5" else "reports/phase1_validation_report.json"
    )
    out_path = Path(out_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(sanitize_json_payload(report), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[{args.suite}] Saved RFC-8259 report to {out_path} ({report['elapsed_seconds']}s)")
    _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
