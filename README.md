# NBA Quantitative Analytics SDK & Market-Anchored Pricing Pipeline

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/apexdx/nba-quant-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/apexdx/nba-quant-engine/actions/workflows/ci.yml)

**A Quantitative NBA Data SDK, Strictly Causal Walk-Forward Margin Modeling Engine, and Market-Anchored Pricing Pipeline.**

This repository brings together three production Python layers:

1. **`nba_toolkit`** — An introspective NBA Stats/Live/Odds SDK with `curl_cffi` browser TLS impersonation, per-host AIMD adaptive rate limiting, circuit breakers, a zlib-compressed SQLite response cache with data-aware TTLs, `pbpstats` possession/garbage-time modeling, and optical tracking fallbacks for retired upstream endpoints.
2. **`validation/`** — A strictly causal walk-forward validation framework featuring decoupled-prior Bayesian Ridge Strength-of-Schedule (Off/Def/Pace), Hollinger GameScore + team-adjusted plus-minus player-impact injury shocks, Four Factors and schedule-fatigue residual modeling, date-clustered paired bootstrap significance tests, and pre-tip injury-uncertainty Monte Carlo stress tests.
3. **`winner_pipeline/` & Two-Stage Audit Engine** (`run_winner_pipeline.py`, `run_audit_pipeline.py`, `stage2_deepdive.py`) — Market-anchored residual pricing, Power-method devigging (`p_a^k + p_b^k = 1`), symmetric Home/Away margin & winner selection, dual-direction Totals (Overs & Unders with asymmetric OT-skew sigma calibration), and an auto-graded JSONL shadow ledger (`data/winner_shadow_ledger.jsonl`) with CLV tracking hooks.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph L1["Layer 1: Data SDK & Resilient Transport - nba_toolkit"]
        NBA_STATS["stats.nba.com & cdn.nba.com"]
        ESPN["ESPN Injuries / News / Depth Charts"]
        BOOK["Live Odds Feed - Football.com API"]
        TRANSPORT["SmartSession<br/>curl_cffi TLS + AIMD Limiter + Circuit Breaker"]
        CACHE[("SQLite ResponseCache<br/>zlib + WAL + data-aware TTLs")]
        PBP["pbpstats & Optical Tracking Fallback"]
        NBA_STATS --> TRANSPORT
        ESPN --> TRANSPORT
        BOOK --> TRANSPORT
        TRANSPORT <--> CACHE
        TRANSPORT --> PBP
    end

    subgraph L2["Layer 2: Causal Walk-Forward Validation - validation"]
        LOADER["data_loader.py<br/>Canonical Games & WAT Cutoff Audit"]
        MODELS["margin_models.py<br/>Decoupled-Prior Bayesian Ridge SOS<br/>+ Player Impact + Context / 4F"]
        EVAL["evaluator.py<br/>Cluster Bootstrap, Calibration,<br/>Q-Injury Stress Test & Go/No-Go Gate"]
        REPORT[("reports/phase1_5_validation_report.json")]
        LOADER --> MODELS --> EVAL --> REPORT
    end

    subgraph L3["Layer 3: Market-Anchored Live Pricing & Shadow Ledger"]
        COMMON["pipeline_common.py<br/>Shared Modeling, Calibration, Injury,<br/>Odds & Safety-Gate Primitives"]
        S1["Stage 1: run_audit_pipeline.py<br/>Full-Slate Audit: totals or sides"]
        S2["Stage 2: stage2_deepdive.py<br/>Deep-Dive Selection - Max 1 per Game"]
        WP["Phase 2: run_winner_pipeline.py<br/>Symmetric Home/Away Residual Pricing"]
        LEDGER[("data/winner_shadow_ledger.jsonl<br/>Auto-Graded Scorecard & CLV Hooks")]
        COMMON --> S1 --> S2
        COMMON --> WP --> LEDGER
    end

    TRANSPORT --> LOADER
    TRANSPORT --> COMMON
    REPORT -->|Validated Params and NO-GO Gate<br/>Anchored Residual Design| WP
```

### Layer Highlights

- **`nba_toolkit/`**
  - **Dynamic Endpoint Introspection (`catalog.py`, `client.py`):** Discovers and validates parameters across all official `nba_api` stats and live endpoints (`NBAClient.endpoints()`, `NBAClient.describe()`, `NBAClient.get()`), normalizing season formats and resolving external team-name aliases with strict negative guards so non-NBA exhibition teams raise `KeyError`.
  - **Anti-Blocking Transport (`transport.py`, `ratelimit.py`):** Drop-in `SmartSession` replacement plugged into `NBAHTTP`, `NBAStatsHTTP`, `NBALiveHTTP`, and `pbpstats` web loaders. Uses `curl_cffi` browser TLS fingerprinting with canary-based health probes and automatic fallback (`cffi:chrome -> cffi:safari -> cffi:firefox -> requests`), per-host AIMD adaptive pacing (x2.0 backoff on throttle, x0.85 decay on success), periodic breathers, retry-after support, and a closed/open/half-open circuit breaker.
  - **Data-Aware SQLite Cache (`cache.py`):** WAL-mode SQLite store with zlib-compressed response bodies and endpoint-aware TTLs (15–20s live CDN, 60s sportsbook odds, 15m ESPN injuries/news, 1h current-season aggregates, 1d reference tables, 30d completed seasons) plus `stale_if_error` fallback and `offline` mode.
  - **Possession, Lineup & Tracking Modules (`pbp.py`, `lineups.py`, `minutes.py`, `feed.py`, `schedule.py`, `tracking.py`):** Reconstructs possessions and garbage-time-filtered lineup stints via `pbpstats`, merges official/projected starters with 240-minute team regulation constraints, and intercepts retired `stats.nba.com` endpoints (`playerdashptreb`, `playerdashptpass`) via `leaguedashptstats`.
- **`validation/` & `validate_phase1_margin.py`**
  - Evaluates models strictly causally (games and player logs strictly prior to `game_date`) with exponential time decay, decoupled prior-season ridge penalties, Hollinger GameScore + team-adjusted plus-minus player impact, Four Factors edges, schedule fatigue (`B2B`, `3-in-4`, road trips), and rolling era-adaptive margin variance.
  - Computes out-of-sample `MAE`, `RMSE`, `R²`, linear calibration slope, `Win%`, Brier score, Gaussian NLL, `[55%, 75%]` ECE, date-clustered paired bootstraps, and 8:30 PM WAT injury-uncertainty masking stress tests (`mask_20pct`, `mask_35pct`).
- **`winner_pipeline/` & Two-Stage Audit Engine**
  - **Shared Core (`pipeline_common.py`):** Single source of truth for team quality blending (`PRIOR_DECAY_GAMES = 20.0`, smooth L10 ramp from `GP=10` to `30`), Unicode/suffix/alias player normalization, trade-safe prior-aware active-share injury deductions, continuous rest adjustments, market `sigma` calibration, Power-method devigging, CDN per-book deduplication with median spreads, and Stage 1/2 safety gates.
  - **Phase 2 Symmetric Winner Pipeline (`run_winner_pipeline.py`, `winner_pipeline/`):** Prices both Home and Away sides symmetrically inside `[1.45, 1.75]` using market-anchored residuals (`mu_anchored = mu_mkt + alpha * clip(mu_raw - mu_mkt, -10, 10)`, default `alpha = 0.25`), pre-tip injury variance inflation (`sigma_game = sqrt(sigma_mkt² + sigma_inj²)`), zero-edge residual-z probability pricing, sharp-fade guardrails (`>= 1.5` pt adverse CDN spread move), and an atomic RFC-8259 JSONL shadow ledger (`winner_pipeline/ledger.py`).
  - **Two-Stage Audit Engine (`run_audit_pipeline.py`, `stage2_deepdive.py`):** Supports dual modes — default `--mode totals` (`[1.45, 1.55]` Alternate Overs/Unders, Top 2 with max 1 ticket per game) and `--mode sides` (`[1.45, 1.61]` Favorite 2-Way Winner / Handicap Spread, Top 1 play).

---

## Empirical Walk-Forward Validation Results

All metrics below are taken directly from [`reports/phase1_5_validation_report.json`](reports/phase1_5_validation_report.json), generated by `validate_phase1_margin.py --suite phase1_5 --include-current --wat-cutoff 20:30` (seeded on `2022-23`, evaluated causally out-of-sample across **3,680 core regular-season games** in `2023-24`, `2024-25`, and `2025-26`, plus a 247-game `2026-27` YTD holdout).

### Core Out-of-Sample Ablation (`2023-24` – `2025-26`, `n = 3,680`)

| Model | N | MAE | RMSE | R² | Cal Slope | Win% | Brier | ECE (55–75%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_A` | 3,680 | 11.045 | 14.087 | 0.2217 | 0.869 | 67.20% | 0.20510 | 2.66% |
| `phase1_B3` | 3,680 | 10.892 | 13.948 | 0.2369 | 1.008 | 67.39% | 0.20370 | 1.00% |
| `v2_sos_decoupled_C1` | 3,680 | 11.169 | 14.267 | 0.2017 | 1.082 | 66.58% | 0.21020 | 2.21% |
| `v2_blowout_damped_C2` | 3,680 | 11.313 | 14.424 | 0.1840 | 1.461 | 66.55% | 0.21340 | 6.76% |
| `v2_roster_inj_C3` | 3,680 | 10.926 | 13.976 | 0.2339 | 1.044 | 67.96% | 0.20480 | 2.64% |
| `v2_full_context_C4` | 3,680 | 10.886 | 13.946 | 0.2372 | 1.081 | 67.93% | 0.20430 | 3.07% |

### Per-Season Stability (`baseline_A` vs `v2_full_context_C4`)

| Season | Role | N | `baseline_A` RMSE | `C4` RMSE | ΔRMSE | `C4` R² | `baseline_A` Brier | `C4` Brier | `C4` Win% |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2023-24` | Core OOS | 1,230 | 14.023 | 13.856 | −0.166 | 0.2147 | 0.20970 | 0.20750 | 65.53% |
| `2024-25` | Core OOS | 1,225 | 13.911 | 13.796 | −0.115 | 0.2402 | 0.20500 | 0.20390 | 69.31% |
| `2025-26` | Core OOS | 1,225 | 14.323 | 14.182 | −0.141 | 0.2546 | 0.20050 | 0.20140 | 68.98% |
| `2026-27` | YTD Holdout | 247 | 14.937 | 14.890 | −0.047 | 0.1477 | 0.20730 | 0.21080 | 68.02% |

### Key Engineering Decisions

1. **Documented Negative Ablation (`C2` Rejected):** Soft `tanh` blowout damping (`v2_blowout_damped_C2` vs `v2_sos_decoupled_C1`) **degraded RMSE by `+0.157` pts** (`95% CI [+0.097, +0.218]`, `p = 1.000`), degraded Brier score by `+0.0033` (`p = 1.000`), and severely over-compressed predicted margins (calibration slope `1.461`). It was rejected rather than kept. By contrast, adding causal player-impact injury shocks (`C3` vs `C1`) cut RMSE by `−0.290` pts (`95% CI [−0.378, −0.206]`, `p = 0.000`).
2. **Honest Go/No-Go Gate (`NO-GO / REVIEW` on Standalone Pricing):** While `C4` beat `baseline_A` by `−0.141` RMSE (`95% CI [−0.246, −0.038]`, `p = 0.004`), its Brier improvement (`−0.0008`, `p = 0.2365`) and gain over `phase1_B3` (`−0.0026` RMSE, `p = 0.483`) were not statistically significant, and its standalone `R² = 0.2372` (`RMSE = 13.946`) trailed implied closing-line efficiency (`R² ~0.25–0.27`, implied RMSE `[13.64, 13.83]` given era raw margin SD `15.97`). That triggered an explicit **`NO-GO / REVIEW`** verdict on standalone pricing (Gate 1: `FAIL`, Gate 2: `FAIL`, Gate 3 WAT injury-uncertainty stress test: `PASS`) and drove the pivot to the **Phase 2 Market-Anchored Residual Architecture** plus live shadow logging.

### Operational Diagnostics (From Validation Report)

- **Measured Bookmaker Hold (Football.com snapshot):** Moneyline overround `3.01%` (hold `2.92%`), Spread overround `4.00%` (hold `3.85%`); break-even hit rates are `68.97%` at `1.45`, `62.50%` at `1.60`, and `57.14%` at `1.75`.
- **WAT Cutoff Schedule Audit (`2024-25` – `2026-27`, `n = 3,666` games):** Discarding tips before `20:30 WAT` removes `90` games (`2.45%`), leaving `3,576` eligible games (`7.37`/slate avg, `83.92%` of slates with ≥5 games).
- **Pre-Tip Injury Uncertainty Stress Test (`C4`):** Under 20% random Q-event masking (`3,966` events across `2,298` games), Brier delta was `0.0000` and NLL delta was `0.0000` (`−0.0001` at 35% masking across `6,629` events).

---

## Live Shadow Ledger Summary (`data/winner_shadow_ledger.jsonl`)

Computed directly via `winner_pipeline.ledger.summarize_shadow_scorecard(load_ledger())` over the committed Phase 2 shadow ledger (`n = 55` graded games across 7 slates from `2026-11-23` through `2026-11-30`, `0` pending).

### Margin Accuracy Race (`n = 55` Graded Games)

| Model | MAE | RMSE | Win% |
| :--- | ---: | ---: | ---: |
| Market-Only (Football.com) | 10.297 | 12.613 | 58.18% |
| Market-Anchored (`alpha = 0.25`) | 10.206 | 12.582 | 60.00% |
| Standalone Model | 10.163 | 12.703 | 61.82% |

### Betting Slices (Small-Sample Monitoring Only)

| Slice | N | Record | Hit% | Avg Pred P% | Avg EV% | Profit (u) | ROI% | CLV Captured |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Top-5 BETs (All) | 6 | 4-2-0 | 66.67% | 62.99% | +0.81% | +0.32 | +5.33% | 0 / 6 |
| Passed Games (Board) | 49 | 29-20-0 | 59.18% | 63.12% | −4.02% | −5.37 | −10.96% | 0 / 49 |
| Blocked `[SHARP-FADE]` Counterfactual | 6 | 4-2-0 | 66.67% | 60.93% | −4.86% | +0.25 | +4.17% | 0 / 6 |

> **Epistemic caveat:** Closing-line CLV capture (`--capture-closing`) was **not yet populated** on these initial 55 entries (`clv_n = 0`), and `n = 55` total games (`n = 6` qualifying bets) is far too small to support claims of positive expected value. The ledger exists to accumulate verifiable forward evidence before deploying real risk.

---

## Installation

Requires Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Alternative runtime dependency install:

```bash
pip install -r requirements.txt
```

---

## Usage & CLI Reference

### 1. `nba_toolkit` Data SDK CLI

Also installed as the `nba-toolkit` console script via `pyproject.toml`:

```bash
python -m nba_toolkit endpoints --kind all
python -m nba_toolkit describe leaguedashplayerstats
python -m nba_toolkit get leaguedashplayerstats season=2025-26 per_mode_detailed=PerGame --head 10
python -m nba_toolkit player "Stephen Curry"
python -m nba_toolkit team BOS --season 2025-26
python -m nba_toolkit schedule --upcoming --days 3 --tz WAT
python -m nba_toolkit live --tz WAT
python -m nba_toolkit injuries --team LAL
python -m nba_toolkit lineups --team BOS
python -m nba_toolkit pbp possessions 0042300401 --no-garbage
python -m nba_toolkit tracking --player "Nikola Jokic" --measure rebounding
python -m nba_toolkit cache stats
```

### 2. Walk-Forward Validation (`validate_phase1_margin.py`)

```bash
# Run Phase 1.5 ablation suite (writes reports/phase1_5_validation_report.json)
python validate_phase1_margin.py --suite phase1_5 --include-current --wat-cutoff 20:30

# Run Phase 1 suite (writes reports/phase1_validation_report.json)
python validate_phase1_margin.py --suite phase1 --include-current --wat-cutoff 20:30

# Optional custom output path or historical closing odds CSV
python validate_phase1_margin.py --suite phase1_5 --odds-csv path/to/closing_odds.csv --output-json reports/custom.json
```

### 3. Phase 2 Market-Anchored Winner Pipeline (`run_winner_pipeline.py`)

```bash
# Live board run (symmetric Home/Away in [1.45, 1.75], Top 5 EV>0%, logs to shadow ledger)
python run_winner_pipeline.py --wat-cutoff 20:30 --hours 8.5 --alpha 0.25 --min-ev 0.0 --top-n 5

# Optional flags: --block-q-star, --allow-sharp-fade, --no-log, --ledger-path, --output-json
python run_winner_pipeline.py --hours 24 --no-log

# Capture pre-tip closing lines & CLV for pending ledger entries
python run_winner_pipeline.py --capture-closing

# Auto-grade completed games via official NBA logs and print cumulative scorecard
python run_winner_pipeline.py --grade
```

### 4. Two-Stage Audit Engine (`run_audit_pipeline.py` → `stage2_deepdive.py`)

#### Totals Mode (Default, `[1.45, 1.55]`, Top 2, Max 1 Ticket/Game)

- **Stage 1 Gates (`evaluate_totals_safety_gates`):** Disqualifies games with `|Main Spread| > 11.5` (blowout/garbage-time risk), `3-in-4` fatigue vs a rested opponent (`rest >= 2`), bilateral `3-in-4` (Overs only), adverse line movement (`total_trend == "down"` for Overs, `"up"` for Unders), or no qualifying alternate line in `[1.45, 1.55]`. Top-2 `OUT`/`Q` injuries and `B2B` fatigue are **not** hard-blocked; they are priced continuously via `compute_rest_total_adj` and `compute_bilateral_injury_total_deduction` with asymmetric `Q`-as-`OUT` separation (Overs deduct `OUT + Q`; Unders deduct confirmed `OUT` only). **All** qualified candidates advance to Stage 2.
- **Stage 2 Pricing:** Calibrates separate lower-tail (`sigma_over`) and upper-tail (`sigma_under`) implied total SDs from the `[1.40, 1.60]` alternate ladder to capture OT skew, scores Four Factors, Starters vs Bench splits, historical game-total SD / p20 floor / p80 ceiling, and enforces strictly 1 ticket per `game_id`.

```bash
python run_audit_pipeline.py --mode totals --totals-side both   # choices: both|over|under
python stage2_deepdive.py --mode totals --totals-side both
```

#### Sides Mode (`--mode sides`, `[1.45, 1.61]`, Top 1 Favorite Play)

- **Stage 1 Gates (`evaluate_sides_safety_gates`):** Disqualifies Favorites with a Top-2 player `Q` or `OUT`, **Road B2B** (`Home B2B` is priced continuously via `compute_sides_rest_adj`), `3-in-4` fatigue vs a rested opponent (`dog_rest >= 2`), blowout/backdoor risk (`fav_spread < -11.5`, i.e., `|Main Spread| > 11.5`), adverse ML movement (`fav_trend == "up"`), adverse spread movement (`>= +1.0` pt from CDN open), or no Favorite line in `[1.45, 1.61]`. **All** qualified candidates advance to Stage 2.
- **Stage 2 Pricing:** Enforces Stage 1 `fav_side` lock, re-checks live gates, evaluates Four Factors, Starters vs Bench Net Rating, Game Margin SD, Clutch Net Rating, and residual-z market-anchored fair margin to crown the single highest-scoring Favorite line (or `PASS / NO BET`).

```bash
python run_audit_pipeline.py --mode sides
python stage2_deepdive.py --mode sides
```

Specific `game_id`s can also be passed positionally to `stage2_deepdive.py` (e.g., `python stage2_deepdive.py --mode totals 0022600228`).

---

## Project Structure

```text
nba-quant-engine/
├── nba_toolkit/                    # Core NBA Data SDK & SmartSession transport
│   ├── cache.py                    # WAL SQLite zlib response cache + data-aware TTLs
│   ├── catalog.py                  # Dynamic nba_api endpoint & parameter introspection
│   ├── cli.py                      # CLI entrypoint (`nba-toolkit` / `python -m nba_toolkit`)
│   ├── client.py                   # NBAClient, Power devigging, Football.com odds parser
│   ├── config.py                   # Per-host pacing policies, backends & env overrides
│   ├── errors.py                   # Typed transport & circuit-breaker exceptions
│   ├── feed.py                     # ESPN injuries & news feeds
│   ├── lineups.py                  # Official/projected starters, depth charts, on-court units
│   ├── minutes.py                  # Minutes projection with 240-min team constraint
│   ├── pbp.py                      # pbpstats integration & garbage-time detection
│   ├── ratelimit.py                # AIMD AdaptiveRateLimiter & CircuitBreaker
│   ├── schedule.py                 # Official schedule & timezone resolution (ET/WAT/UTC)
│   ├── tracking.py                 # Optical tracking fallback for retired endpoints
│   └── transport.py                # SmartSession (curl_cffi TLS + requests + probes)
├── validation/                     # Causal walk-forward validation engine
│   ├── data_loader.py              # Canonical games, player logs & WAT cutoff audit
│   ├── evaluator.py                # Metrics, ECE, cluster bootstrap, Q-injury stress test
│   └── margin_models.py            # Bayesian Ridge SOS, player impact & ablations
├── winner_pipeline/                # Phase 2 market-anchored winner & shadow ledger
│   ├── ledger.py                   # Atomic JSONL shadow ledger, CLV & auto-grader
│   ├── model.py                    # Symmetric margin engine & injury variance model
│   └── selector.py                 # WAT filtering, 1.45-1.75 selector & Top-5 ranker
├── tests/                          # Offline pytest suites (zero network calls)
│   ├── test_audit_pipeline.py      # Stage 1/2 parity, gates, rest, injury & devig tests
│   ├── test_nba_data_pipeline.py   # SDK, cache, parser, transport & alias guard tests
│   ├── test_phase1_validation.py   # Causality, ridge SOS, bootstrap & stress tests
│   └── test_winner_pipeline.py     # Symmetric calibration, residual-z & ledger tests
├── data/
│   └── winner_shadow_ledger.jsonl  # Phase 2 forward-testing shadow ledger (55 graded)
├── reports/
│   ├── phase1_validation_report.json
│   └── phase1_5_validation_report.json
├── .github/workflows/ci.yml        # Python 3.11 & 3.12 offline lint + pytest matrix
├── pipeline_common.py              # Shared modeling, calibration, odds & gate helpers
├── run_audit_pipeline.py           # Stage 1 full-slate audit CLI
├── stage2_deepdive.py              # Stage 2 deep-dive audit CLI
├── run_winner_pipeline.py          # Phase 2 live board, CLV & grading CLI
├── validate_phase1_margin.py       # Walk-forward validation runner CLI
├── pyproject.toml                  # Packaging, CLI script, pytest & ruff config
├── requirements.txt                # Runtime & test dependencies
└── LICENSE                         # MIT License
```

---

## Offline Testing & Linting

All unit and integration tests run fully offline with zero live HTTP calls:

```bash
ruff check .
python -m compileall -q nba_toolkit winner_pipeline validation pipeline_common.py run_audit_pipeline.py stage2_deepdive.py run_winner_pipeline.py validate_phase1_margin.py
pytest -v
```

---

## License

MIT — see [LICENSE](LICENSE).
