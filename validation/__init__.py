"""Phase 1 & Phase 1.5 walk-forward validation suite for symmetric NBA Match Winner & Margin modeling."""

from .data_loader import (
    audit_wat_schedule_cutoff,
    build_canonical_games_df,
    filter_schedule_after_wat_cutoff,
    load_optional_closing_odds,
    load_season_bundle,
)
from .evaluator import (
    compute_calibration_table,
    compute_model_metrics,
    compute_segment_breakdown,
    evaluate_all_models,
    evaluate_phase1_5_models,
    evaluate_wat_uncertainty_stress_test,
    paired_bootstrap_diff,
)
from .margin_models import (
    MODEL_NAMES,
    PHASE1_5_MODEL_NAMES,
    RidgeModelConfig,
    damp_blowout_ortg,
    run_phase1_5_walkforward_backtest,
    run_walkforward_backtest,
)

__all__ = [
    "MODEL_NAMES",
    "PHASE1_5_MODEL_NAMES",
    "RidgeModelConfig",
    "audit_wat_schedule_cutoff",
    "build_canonical_games_df",
    "compute_calibration_table",
    "compute_model_metrics",
    "compute_segment_breakdown",
    "damp_blowout_ortg",
    "evaluate_all_models",
    "evaluate_phase1_5_models",
    "evaluate_wat_uncertainty_stress_test",
    "filter_schedule_after_wat_cutoff",
    "load_optional_closing_odds",
    "load_season_bundle",
    "paired_bootstrap_diff",
    "run_phase1_5_walkforward_backtest",
    "run_walkforward_backtest",
]
