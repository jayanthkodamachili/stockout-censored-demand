# ADR-001: Right-Censored Stockout Semantics via SQL Window Reconstruction

## Status
Accepted

## Context
A POS sales table records `units_sold`, not `units_demanded`. Two distinct real-world events produce `units_sold = 0`:
1. A genuine zero-demand day where inventory sat available on the shelf (`closing_stock > 0`).
2. A full stockout day where opening stock plus receipts was zero (`closing_stock = 0`).

A third state is also common in retail: a partial stockout day where `units_sold > 0` and `closing_stock = 0`. Treating `units_sold = 0` as a heuristic for stockouts corrupts intermittent C-tier SKUs and seasonal clearance windows, while ignoring inventory state altogether leaves the stockout death spiral intact.

## Decision
Define demand observability strictly from SQL-reconstructed daily inventory balances in `sql/reconstruct_on_hand.sql` using an ANSI window running sum (`initial_stock + SUM(receipts_units - units_sold) OVER (...)`):
- `is_full_stockout = 1` when `reconstructed_closing_stock <= 0 AND units_sold = 0`
- `is_partial_stockout = 1` when `reconstructed_closing_stock <= 0 AND units_sold > 0`
- Uncensored (`is_right_censored = 0`) whenever `reconstructed_closing_stock > 0`, leaving genuine zeros at exact `0.0`.

Imputation uses the truncated-normal conditional expectation `E[D | D >= units_sold]` via an inverse Mills ratio with an asymptotic tail expansion (`z + 1/z` for `z > 6.0`) to prevent IEEE 754 float64 `0.0 / 0.0 = NaN` underflow on extreme promo spikes.

## Alternatives Considered
- **Zero-sales consecutive-run heuristic:** Rejected because `seasonal_clearance_zero` and `genuine_intermittent_c_tier` cohorts produce multi-day zero runs while fully stocked.
- **Imputing partial stockouts unconditionally:** Evaluated in Experiment 3 (`exp3_partial_censoring_ablation.json`). Surprisingly, imputing all 2,565 partial stockout training rows increased total 180-day cost by `$4,439.56` relative to zero-only imputation (`$218,214.78` vs. `$213,775.22`), even though stockout day rate improved from `1.35%` to `1.30%`. Keeping `include_partial_stockouts` configurable in `config/default_policy.yaml` lets operators choose between minimum dollar cost and minimum stockout-day frequency.

## Consequences
- Genuine zero-demand days with positive stock are never modified (`0` false imputations).
- Imputation is restricted strictly to `day_index < train_days` so test-horizon metrics never leak future inventory state.
