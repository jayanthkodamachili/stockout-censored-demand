# ADR-003: Closed-Loop (R, S) Replenishment Cost Evaluation Over Static Holdout RMSE

## Status
Accepted

## Context
Standard ML pipelines select retail demand models by minimizing holdout RMSE or MAPE on historical `units_sold`. When historical sales are right-censored by stockouts, the observed test target is itself downward-biased. A model that accurately recovers true latent demand will systematically predict higher values than the censored POS sales and therefore score *worse* on observed holdout RMSE.

## Decision
Evaluate every forecasting strategy through a closed-loop periodic-review `(R, S)` replenishment simulator (`src/stockout_censored_demand/replenishment.py`) over the 180-day test horizon, combining:
1. Dynamic safety stock accounting for both forecast residual variance and supplier lead-time variance: `SS = z * sqrt(L * sigma_d^2 + mu_d^2 * sigma_L^2)` with ABC-tier service levels (`A: 1.96`, `B: 1.645`, `C: 1.28`).
2. Asymmetric daily holding cost (`annual_holding_rate / 365 * unit_cost`) vs. lost-margin stockout penalty (`(unit_price - unit_cost) * stockout_penalty_multiplier`).
3. Side-by-side reporting of deceptive Observed RMSE alongside True Latent RMSE, Stockout Day Rate, Unit Fill Rate, and Total Inventory Cost (`$`).

## Alternatives Considered
- **Evaluating only on uncensored test days:** Rejected because high-velocity A-tier SKUs are disproportionately censored, so dropping censored test days removes the exact SKUs that drive 95%+ of financial risk.
- **Symmetric pinball/quantile loss without inventory simulation:** Rejected because it omits review periods, in-transit pipeline orders, and lead-time shocks.

## Consequences
- On the 120,000-row benchmark (`7.66%` training stockout prevalence), the censored-imputed model is `+0.3165` worse on observed RMSE (`7.9102` vs. `7.5937`) yet saves `$110,961.39` over 180 days by avoiding `6,328` lost units.
- The CLI exits with code `2` (`NO_IMPROVEMENT`) whenever net cost savings are non-positive, preventing blind rollout in low-stockout regimes.
