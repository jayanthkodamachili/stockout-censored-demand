# ADR-004: Self-Contained Newton-Boosted Trees and Optional XGBoost Adapter

## Status
Accepted

## Context
Gradient boosted decision trees (specifically XGBoost's second-order L2-regularized squared-error objective) are the standard tabular baseline for retail demand forecasting. However, compiled C++/OpenMP wheels can vary slightly across CPU architectures or be absent in minimal offline environments.

## Decision
Implement `NewtonBoostedForecaster` in pure NumPy (`src/stockout_censored_demand/forecaster.py`) using exact histogram-binned second-order Newton-Raphson split gain (`0.5 * (G_L^2 / (H_L + lambda) + G_R^2 / (H_R + lambda) - G^2 / (H + lambda))`) and optimal leaf weights (`-G / (H + lambda)`). Alongside it, ship `XGBoostAdapter` behind the optional `[xgboost]` extra (`pip install -e ".[xgboost]"`).

Per CI Trap 1, `XGBoostAdapter.fit()` and `predict()` validate array dimensionality, row alignment, and finiteness *before* importing `xgboost`. This ordering is pinned by a unit test that makes `xgboost` unimportable via `builtins.__import__`.

## Alternatives Considered
- **Requiring `xgboost` as a mandatory core dependency:** Rejected because minimal CI jobs and restricted offline sandboxes without compiled wheel access would fail `make verify`.
- **Linear regression baseline only:** Rejected because retail demand combines nonlinear promo lifts, seasonality, and rolling lag interactions.

## Consequences
- Every published number in `docs/metrics.json` is bit-for-bit reproducible across Linux, macOS, and Windows with zero compiled wheel variance.
- Production deployments with `xgboost` installed can swap in `XGBoostAdapter` without changing the feature matrix or replenishment simulator.
