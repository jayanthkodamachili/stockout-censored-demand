# Changelog

All notable engineering milestones, measured benchmarks, and bugs discovered
during the build of `stockout-censored-demand`.

## [1.0.0] - 2026-12-01
### Added
- Committed dark-mode SVG hero banner (`docs/banner.svg`), light-background
  architecture diagram (`docs/architecture.svg`), 1280x640 OpenGraph social
  preview (`assets/social-preview.png`), report overview chart, and terminal
  replay GIF/MP4 (`docs/video/demo.gif`, `docs/video/demo.mp4`).
- Zero-CDN interactive GitHub Pages explorer (`docs/index.html`) embedding
  measured experiment outputs for in-browser inspection.
- Five Architectural Decision Records (`docs/adr/ADR-001` through `ADR-005`).

### Verified
- Full offline verification (`make verify`) passing with 81 tests, 97.91% line
  coverage, and 100% of anchored README/CHANGELOG/ADR numbers verified against
  `docs/metrics.json`.

## [0.3.0] - 2026-12-01
### Added
- Machine-checked receipts pipeline (`tools/collect_metrics.py`,
  `tools/check_numbers.py`, `tools/check_repo_hygiene.py`) wired into
  `make verify`.
- Multi-Python GitHub Actions CI workflow (`.github/workflows/ci.yml`) testing
  Python 3.11, 3.12, and 3.13 without optional extras and publishing the
  comparison table to `$GITHUB_STEP_SUMMARY`.

## [0.2.0] - 2026-12-01
### Added
- 81 property tests across 7 test modules achieving 97.91% line coverage.
- Four deterministic offline experiments (`experiments/exp1` through `exp4`):
  - Exp1: Naive POS beats censored-imputed by +0.3165 observed RMSE while
    costing $110,961.39 more over 180 days (6,328 lost units avoided).
  - Exp2: At 0.01% training stockout prevalence, imputation loses $181.71 and
    the CLI returns exit code 2 (`NO_IMPROVEMENT`).
  - Exp3: Partial stockout imputation costs $4,439.56 more than zero-only
    imputation ($218,214.78 vs. $213,775.22) despite trimming stockout days.
  - Exp4: Imputation loses money on 73 of 200 SKUs (including 22 of 30 in
    `genuine_intermittent_c_tier`), while A-tier SKUs generate $106,298.31 of
    total savings.

### Fixed
- **Float64 inverse Mills ratio underflow:** Extreme promo spikes (`z > 8.3`)
  caused `norm.pdf(z) / norm.sf(z)` to evaluate to `0.0 / 0.0 = NaN`. Added an
  asymptotic expansion (`z + 1/z` for `z > 6.0`) pinned by
  `test_extreme_upper_tail_mills_ratio_never_underflows_to_nan`.
- **Coverage measurement drift:** `tools/run_tests.py` initially traced only
  `runner.run()` after `loader.discover()` had already imported `src/`,
  under-reporting line coverage at 77.11% instead of 97.91%. Wrapped discovery
  and execution inside `trace.Trace.runfunc`.

## [0.1.0] - 2026-12-01
### Added
- Initial repository scaffold, externalized `config/default_policy.yaml`,
  multi-stage `Dockerfile`, `.gitattributes`, and `scripts/run_audit.sh`.
- ANSI SQL schema and window queries (`sql/schema.sql`,
  `sql/reconstruct_on_hand.sql`, `sql/abc_xyz_classification.sql`).
- Seeded 120,000-row multi-cohort retail ledger, right-censored imputer,
  deterministic Newton-boosted trees, optional `XGBoostAdapter`, closed-loop
  `(R, S)` replenishment simulator, and diagnostic CLI.
