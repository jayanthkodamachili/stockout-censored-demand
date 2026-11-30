# ADR-005: Measurement Boundaries and What This Repository Cannot Establish

## Status
Accepted

## Context
An offline deterministic ledger makes every number reproducible, but synthetic data has hard structural boundaries. Overclaiming what a fixture can prove destroys engineering credibility during a design review.

## Decision
Explicitly record the boundary between claims that survive the offline fixture and claims that require live retail ERP/POS telemetry:

### Claims that survive identically on live retail data
1. **Structural observability gap:** A POS sales table alone cannot distinguish a zero-demand day from a zero-inventory stockout day; on-hand inventory state is required.
2. **Observed RMSE inversion:** Any model that recovers censored latent demand will look worse on observed holdout RMSE whenever historical test rows contain stockouts.
3. **Regime boundary behavior:** When stockout prevalence is near zero (`0.01%`), censoring imputation adds estimation variance and loses money (`-$181.71`), and even at `7.66%` prevalence it loses on `73` of `200` SKUs.

### Claims this repository deliberately cannot measure offline
1. **Cross-SKU substitution during stockouts:** When Brand A stocks out, some shoppers buy Brand B instead of walking away. Real POS data conflates substitution lift on Brand B with organic demand; our generator models SKUs independently without a cross-elasticity matrix.
2. **Intraday arrival curves:** A partial stockout where 5 units sell out at 9:30 AM has higher latent demand than one selling out at 8:45 PM. Daily closing-stock snapshots cannot observe stockout hour without hourly POS timestamps.
3. **True unobserved stockout goodwill cost:** Our `stockout_penalty_multiplier` (`1.35` in `config/default_policy.yaml`) is a declared policy assumption, not an empirically measured customer churn rate.
4. **Live ERP phantom inventory (shrink/theft):** Our SQL window reconstruction assumes `receipts_units` and `units_sold` are accurate; real stores suffer unrecorded shrink where the ERP reports `closing_stock > 0` while the physical shelf is empty.

## Consequences
- All declared assumptions live visibly in `config/default_policy.yaml`.
- Reviewers know immediately which conclusions transfer directly to production and which require hourly POS logs, cycle-count shrink audits, and substitution modeling.
