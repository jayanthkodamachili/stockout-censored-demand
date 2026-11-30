<p align="center">
  <img src="docs/banner.svg" alt="stockout-censored-demand banner" width="100%">
</p>

<p align="center">
  <a href="https://github.com/jayanthkodamachili/stockout-censored-demand/actions/workflows/ci.yml"><img src="https://github.com/jayanthkodamachili/stockout-censored-demand/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://jayanthkodamachili.github.io/stockout-censored-demand/"><img src="https://img.shields.io/badge/Interactive_Explorer-GitHub_Pages-1f6feb" alt="Interactive Explorer"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-38bdf8" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/tests-81%20passed-34d399" alt="Tests">
  <img src="https://img.shields.io/badge/coverage-97.91%25-34d399" alt="Coverage">
  <img src="https://img.shields.io/badge/license-MIT-94a3b8" alt="License: MIT">
</p>

<p align="center">
  <strong>Offline SQL on-hand reconstruction, right-censored demand imputation, and closed-loop <code>(R, S)</code> replenishment cost auditing for retail forecasting teams.</strong>
</p>

<p align="center">
  <a href="https://jayanthkodamachili.github.io/stockout-censored-demand/">Interactive GitHub Pages Explorer</a> &middot;
  <a href="docs/adr/">Architecture ADRs</a> &middot;
  <a href="docs/metrics.json">Experiment Receipts</a>
</p>

## The Impossibility

**A POS sales table records units sold rather than units demanded, so any demand model trained on raw sales cannot distinguish a zero-demand day from a zero-inventory stockout day.**

Four questions this repository answers that a standard POS holdout evaluation cannot:

1. When a forecasting model recovers stockout-censored demand, why does it score *worse* on standard observed POS holdout RMSE while saving six figures in warehouse stockout penalties?
2. At what historical stockout prevalence does censoring imputation stop helping and begin losing money to estimation variance?
3. Does imputing partial stockouts (`closing_stock = 0` with `units_sold > 0`) actually beat zero-only stockout imputation on total inventory dollars?
4. Across a mixed 200-SKU retail catalog, on how many individual SKUs does censoring imputation lose money even when the catalog total wins?

## The Uncomfortable Numbers

- **Imputation loses money on 73 of 200 SKUs** (including 22 of 30 SKUs in `genuine_intermittent_c_tier`), even while generating **$110,961.39 net savings** across the full 120,000-row catalog.
- **Imputing all 2,565 partial stockout days costs $4,439.56 more** than zero-only stockout imputation ($218,214.78 vs. $213,775.22), despite reducing the stockout day rate from 1.35% to 1.30%.
- **At 0.01% training stockout prevalence, imputation loses $181.71** against the naive POS baseline and the CLI exits with code `2` (`NO_IMPROVEMENT`).
- **The naive model wins on observed holdout RMSE** (7.5937 vs. 7.9102, making the imputed model look +0.3165 worse on standard POS metrics) while incurring 6,328 extra lost units over 180 days.

Every figure in this document is backed by **81 tests**, **97.91% line coverage**, and deterministic offline experiments re-measured and verified against prose by `make verify` in CI.

## Quickstart

Prerequisites: Python 3.11+ (core dependencies: `numpy`, `pandas`, `scipy`, `PyYAML`; no API keys, no database server, no network access required).

```bash
git clone https://github.com/jayanthkodamachili/stockout-censored-demand.git
cd stockout-censored-demand
python3 -m pip install -e .

# Produce the headline comparison table offline
PYTHONPATH=src python3 -m stockout_censored_demand.cli compare --policy config/default_policy.yaml

# Run full offline verification (hygiene + lint + 81 tests + receipts check)
make verify
```

Or run the entire verification suite inside Docker:

```bash
make docker-verify
```

## 1. Observed RMSE Rewards the Stockout Death Spiral

On the seeded 120,000-row retail ledger (200 SKUs across 5 categories over 600 days; 7.66% training stockout prevalence comprising 3,870 full stockout rows and 2,565 partial stockout rows), training Newton-boosted decision trees on raw `units_sold` produces a lower observed holdout RMSE than training on right-censored imputed demand. In closed-loop `(R, S)` replenishment with ABC-tier dynamic safety stock, that "more accurate" naive model triggers deeper stockouts.

| Metric (180-Day Test Horizon) | Naive POS | Censored Imputed | Delta |
| :--- | ---: | ---: | ---: |
| Observed RMSE (deceptive) | 7.5937 | 7.9102 | +0.3165 worse |
| True Latent RMSE | 7.1507 | 6.2323 | -0.9184 |
| Stockout Day Rate (%) | 1.99% | 1.30% | -0.69 pp |
| Unit Fill Rate (%) | 97.60% | 98.60% | +1.00 pp |
| Holding Cost ($) | $39,623.91 | $43,447.69 | +$3,823.78 |
| Stockout Penalty ($) | $289,552.27 | $174,767.09 | -$114,785.18 |
| **Total Inventory Cost ($)** | **$329,176.17** | **$218,214.78** | **-$110,961.39** |

**What it costs vs. what it buys:** Censored imputation spends +$3,823.78 in holding capital to eliminate $114,785.18 in lost-margin stockout penalties (avoiding 6,328 lost units), a 30:1 cost trade-off on this catalog. See [ADR-003](docs/adr/ADR-003-closed-loop-replenishment-evaluation.md).

## 2. Where Imputation Loses: The Stockout Prevalence Crossover

Censoring imputation is not universally beneficial. Sweeping historical replenishment pressure across seven regimes (`experiments/exp2_stockout_frequency_crossover.py`) exposes the low-stockout boundary where imputing rare censored rows adds split variance and increases total cost.

| Pressure | Train Stockout Prevalence | Naive Cost ($) | Imputed Cost ($) | Net Savings ($) | Verdict |
| :---: | :---: | ---: | ---: | ---: | :--- |
| 0.00 | 0.01% | $69,891.72 | $70,073.43 | -$181.71 | Naive Wins (Exit 2) |
| 0.20 | 0.47% | $74,994.36 | $73,105.12 | +$1,889.24 | Imputation Wins |
| 0.35 | 0.91% | $78,514.82 | $74,678.00 | +$3,836.82 | Imputation Wins |
| 0.60 | 2.11% | $76,600.18 | $74,938.30 | +$1,661.88 | Imputation Wins |
| 0.80 | 4.31% | $103,496.58 | $94,923.51 | +$8,573.07 | Imputation Wins |
| 1.00 | 7.66% | $329,176.17 | $218,214.78 | +$110,961.39 | Imputation Wins |
| 1.25 | 13.86% | $773,330.33 | $593,877.87 | +$179,452.46 | Imputation Wins |

Imputation crosses into positive ROI at 0.47% prevalence and scales sharply once stockout prevalence exceeds 4%. At 0.01% prevalence, running the CLI exits with code `2` rather than recommending a harmful change.

## 3. Partial Stockout Ablation: Why More Imputation Cost $4,439.56 More

SQL on-hand reconstruction flags both full stockouts (3,870 rows where `units_sold = 0` and `closing_stock = 0`) and partial stockouts (2,565 rows where `units_sold > 0` and `closing_stock = 0`). Experiment 3 tests whether imputing those 2,565 partial stockout rows improves financial outcomes.

| Imputation Scope | Imputed Train Rows | Latent RMSE | Stockout Day Rate | Total Cost ($) | Savings vs. Naive ($) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Zero-Only Stockouts | 3,870 | 6.1966 | 1.35% | $213,775.22 | $115,400.95 |
| Full + Partial Right-Censoring | 6,435 | 6.2323 | 1.30% | $218,214.78 | $110,961.39 |

Because partial stockouts are right-censored at `units_sold > 0` without intraday stockout timestamps, applying a daily truncated-normal expectation shifts high-demand spikes upward, adding +$299.17 in holding cost and shifting tree split thresholds enough to cost $4,439.56 more overall. `include_partial_stockouts` is therefore exposed as an explicit policy toggle in `config/default_policy.yaml` and documented in [ADR-001](docs/adr/ADR-001-right-censored-stockout-semantics.md).

## 4. Concentration of ROI Across ABC Tiers and Retail Cohorts

Catalog-level averages hide SKU-level regressions. Experiment 4 joins per-SKU closed-loop cost against SQL-computed ABC revenue tiers (`sql/abc_xyz_classification.sql`).

| ABC Tier | SKUs | Naive Cost ($) | Imputed Cost ($) | Net Savings ($) | Lost Units Avoided |
| :---: | ---: | ---: | ---: | ---: | ---: |
| A | 74 | $290,763.68 | $184,465.37 | $106,298.31 | 5,790 |
| B | 51 | $23,537.63 | $20,848.59 | $2,689.04 | 298 |
| C | 75 | $14,874.85 | $12,900.75 | $1,974.10 | 240 |

The 74 A-tier SKUs account for 95.8% of total net savings ($106,298.31 of $110,961.39). Meanwhile, imputation loses money on 73 of 200 SKUs overall, including 22 of 30 SKUs in `genuine_intermittent_c_tier` and 22 of 60 in `steady_core_b_tier`. A selective rollout targeting A-tier and stockout-prone cohorts captures nearly all value while avoiding long-tail variance.

## Bugs the Measurement Found

1. **Float64 inverse Mills ratio underflow (`NaN` on extreme promo spikes):** Computing `norm.pdf(z) / norm.sf(z)` directly in IEEE 754 float64 evaluated to `0.0 / 0.0 = NaN` once `z > 8.3` during promotional surges. Switching to the asymptotic Mills expansion `z + 1/z` for `z > 6.0` eliminated the NaNs; pinned by `test_extreme_upper_tail_mills_ratio_never_underflows_to_nan` in `tests/test_imputation.py` and recorded in [ADR-001](docs/adr/ADR-001-right-censored-stockout-semantics.md).
2. **Historical cover miscalibration (69.23% unrealistic stockout rate):** The first generator build set `replenish_cover` to 4.6 days against a 12-day `review_period + lead_time` cycle, producing a 69.23% chronic stockout rate that masked normal retail dynamics. Anchoring cover around `L + R` brought baseline prevalence to a realistic 7.66% and exposed the subtle partial-censoring cost inversion.
3. **Test coverage under-reporting (77.11% vs. 97.91%):** Running `unittest.TestLoader.discover()` outside `trace.Trace.runfunc()` executed all top-level imports, dataclass definitions, and function headers before tracing began, falsely flagging 160+ executed lines as uncovered. Wrapping discovery inside `runfunc()` restored accurate line accounting.

## Architecture

<img src="docs/architecture.svg" alt="stockout-censored-demand architecture diagram" width="100%" />

```mermaid-source
flowchart LR
    A[Seeded Retail Ledger\n120,000 SKU-days] --> B[ANSI Window SQL\nsql/reconstruct_on_hand.sql]
    B --> C[Right-Censored Imputer\nTruncated-Normal E(D|D>=c)]
    C --> D[Newton-Boosted Trees\nOptional XGBoostAdapter]
    D --> E[Closed-Loop R,S Simulator\nABC-XYZ Safety Stock]
    E --> F[Receipts & CI Gate\ncollect_metrics + check_numbers]
```

## Evidence

### Measured Crossover and ABC Savings Chart

Generated directly from `docs/metrics.json` and `docs/experiments/*.json` by `tools/render_diagrams.py` (see `docs/screenshots/manifest.json`):

<img src="docs/screenshots/report_overview.png" alt="Stockout prevalence crossover and ABC tier savings chart" width="100%" />

### Terminal Replay

Captured from live CLI stdout (not hand-written) and encoded by `tools/record_demo.py`. See [docs/video/manifest.json](docs/video/manifest.json) for exact commands, exit codes (`0` and `2`), and measured wall times, or download [docs/video/demo.mp4](docs/video/demo.mp4).

<img src="docs/video/demo.gif" alt="CLI terminal replay showing exit code 0 and exit code 2" width="100%" />

## The Corpus and Awkward Cases

A benchmark of clean sine waves measures nothing. The 120,000-row ledger (`src/stockout_censored_demand/ledger.py`) includes six retail cohorts specifically designed to break naive heuristics:

- `stockout_spiral_a_tier` (40 SKUs): High-velocity A-tier items experiencing a mid-year +3 day supplier lead-time shock (days 180 to 240) that triggers a feedback loop under trailing-sales buying.
- `partial_stockout_prone` (30 SKUs): Medium-high velocity items that frequently sell out mid-day (`units_sold > 0` with `closing_stock = 0`).
- `promo_spike_stockout` (24 SKUs): Items with 1.75x promotional surges that wipe out safety stock.
- `genuine_intermittent_c_tier` (30 SKUs): Slow-moving C-tier items where > 50% of days are genuine zero-demand days while positive inventory sits on the shelf (tests zero false imputations).
- `seasonal_clearance_zero` (16 SKUs): Seasonal items whose true demand drops near zero during days 210 to 285 while stocked (breaks consecutive-zero stockout heuristics).
- `steady_core_b_tier` (60 SKUs): Stable core items measuring whether imputation introduces unnecessary holding cost on well-stocked SKUs.

## What This Cannot Measure

Per [ADR-005](docs/adr/ADR-005-measurement-boundaries-and-unobservable-substitutions.md), four real-world retail effects sit outside this offline fixture:

1. **Cross-SKU substitution during stockouts:** Shoppers substituting Brand B when Brand A is out of stock inflate Brand B's observed sales; our ledger models SKUs independently.
2. **Intraday stockout timestamps:** Without hourly POS logs, a store selling out at 9:30 AM looks identical to one selling out at 8:45 PM in a daily closing-stock snapshot.
3. **Empirical customer goodwill churn:** `stockout_penalty_multiplier: 1.35` in `config/default_policy.yaml` is a declared cost policy, not an observed churn elasticity.
4. **Physical shrink and phantom inventory:** SQL window reconstruction trusts `receipts_units` and `units_sold`; unrecorded store shrink requires cycle-count reconciliation (covered in a separate lakehouse reconciliation audit).

## Layout, Exit Codes, and Reproduction

```text
stockout-censored-demand/
├── config/default_policy.yaml        # All thresholds, service-level z-scores, and cost rates
├── sql/                              # PostgreSQL/SQLite3 compatible DDL and window SQL
│   ├── schema.sql
│   ├── reconstruct_on_hand.sql
│   └── abc_xyz_classification.sql
├── src/stockout_censored_demand/     # Core package (config, ledger, sql_store, imputation, forecaster, replenishment, cli)
├── tests/                            # 81 property tests across 7 modules (97.91% line coverage)
├── experiments/                      # 4 deterministic offline experiments -> docs/experiments/*.json
├── tools/                            # run_tests, check_lint, collect_metrics, check_numbers, check_repo_hygiene, render_diagrams, build_explorer, record_demo
├── scripts/run_audit.sh              # Shell wrapper for CLI audit execution
├── docs/                             # banner.svg, architecture.svg, index.html (GitHub Pages), ADRs, metrics.json, screenshots, video
├── assets/social-preview.png         # 1280x640 OpenGraph social preview card
├── Dockerfile & Makefile             # Reproducible container and local verification targets
└── .github/workflows/ci.yml          # Python 3.11, 3.12, 3.13 CI matrix + step summary
```

### CLI Exit Codes

- `0` (`EXIT_IMPROVED`): Audit completed and censored-demand imputation reduced total 180-day inventory cost.
- `2` (`EXIT_NO_IMPROVEMENT`): Audit completed, but naive POS tied or beat imputation (the tool answered "no" for this regime).
- `1` (`EXIT_RUNTIME_ERROR`): Invalid policy configuration, missing file, or schema violation (the tool failed to answer).

### Make Targets

- `make hygiene`: Enforces zero em dashes, zero AI trailers, zero study/defense files, valid workflow YAML, and exact badge URL casing.
- `make lint`: Checks AST syntax, module docstrings, and 100-character line limits.
- `make test`: Runs all 81 tests and enforces the 90% coverage floor via `junit.xml` and `coverage.json`.
- `make experiments`: Re-runs all four deterministic experiments into `docs/experiments/*.json`.
- `make receipts`: Collects `docs/metrics.json` and runs `tools/check_numbers.py`, which verifies short **anchor phrases** (such as `81 tests` or `73 of 200 SKUs`) rather than bare digits so stale prose fails the build even if a number appears by coincidence elsewhere.
- `make verify`: Runs `hygiene`, `lint`, `test`, and `receipts` in sequence offline.

## Tech Stack and ADRs

| Technology | Role in This Repository | Why Chosen Here |
| :--- | :--- | :--- |
| **Python 3.11 + NumPy + SciPy** | Ledger simulation, inverse Mills ratio imputation, Newton-boosted trees | Enables exact second-order boosted trees and truncated-normal math with zero network or compiled wheel variance |
| **PostgreSQL-compatible ANSI SQL + SQLite3** | On-hand inventory reconstruction (`SUM OVER`) and training-only ABC-XYZ tiers | Proves relational window semantics and schema `CHECK` constraints offline without requiring a running DB server |
| **Optional `xgboost` extra** | Drop-in `XGBoostAdapter` validated prior to import | Allows production substitution while keeping minimal CI jobs green without native C++ wheels |
| **PyYAML** | Externalized `config/default_policy.yaml` | Keeps every cost rate, z-score, and imputation cap inspectable outside code |
| **Docker + Bash + Makefile** | `Dockerfile`, `scripts/run_audit.sh`, `Makefile` | Guarantees one-command `make verify` and `make docker-verify` reproducibility |
| **GitHub Actions + GitHub Pages** | Multi-Python CI matrix and zero-CDN `docs/index.html` explorer | Re-measures every experiment on push and publishes an interactive audit browser |

### Architectural Decision Records

- [ADR-001: Right-Censored Stockout Semantics via SQL Window Reconstruction](docs/adr/ADR-001-right-censored-stockout-semantics.md)
- [ADR-002: Deterministic SQLite3 Runtime with PostgreSQL-Compatible ANSI SQL](docs/adr/ADR-002-deterministic-sqlite-with-postgres-sql-parity.md)
- [ADR-003: Closed-Loop (R, S) Replenishment Cost Evaluation Over Static Holdout RMSE](docs/adr/ADR-003-closed-loop-replenishment-evaluation.md)
- [ADR-004: Self-Contained Newton-Boosted Trees and Optional XGBoost Adapter](docs/adr/ADR-004-newton-boosted-trees-and-optional-xgboost-adapter.md)
- [ADR-005: Measurement Boundaries and What This Repository Cannot Establish](docs/adr/ADR-005-measurement-boundaries-and-unobservable-substitutions.md)

## The Pivot and Future Work

**Intentionally out of scope (The Pivot):** Intraday arrival-rate modeling and cross-SKU substitution elasticity are excluded from v1. Trigger condition for adding them: hourly POS timestamp feeds and store-level planogram adjacency tables becoming available, paired with a measured stockout prevalence above 3% on A-tier substitutes.

Next priorities for v2:
- **Selective A/B-tier gating:** Apply censoring imputation only to SKUs whose trailing 90-day stockout prevalence exceeds 1.0%, eliminating the 73 losing SKUs identified in Experiment 4.
- **Quantile loss objective:** Pair censored imputation with asymmetric pinball loss calibrated to `stockout_penalty_multiplier / (stockout_penalty_multiplier + holding_rate)` rather than squared error.
- **First metric to watch in production:** Track the divergence between observed POS RMSE and out-of-stock-adjusted unit fill rate weekly per ABC tier; if fill rate drops while observed RMSE improves, re-audit on-hand inventory feeds immediately.
