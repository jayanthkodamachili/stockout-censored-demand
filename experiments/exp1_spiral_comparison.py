"""Experiment 1: Naive POS vs. Censored-Imputed forecasting on 120,000 retail rows.

Demonstrates the core paradox: the naive model trained on observed POS sales
scores better on observed holdout RMSE while incurring substantially higher
true latent demand error, stockout days, and lost-margin dollar cost.
"""

from __future__ import annotations

import json
from pathlib import Path

from stockout_censored_demand.cli import run_comparison

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "experiments" / "exp1_spiral_comparison.json"


def run_experiment(policy_path: Path | None = None) -> dict[str, object]:
    policy = policy_path or (REPO_ROOT / "config" / "default_policy.yaml")
    naive, imputed, diag = run_comparison(policy, stockout_pressure=1.0)

    payload = {
        "experiment": "exp1_spiral_comparison",
        "rows_total": diag["rows_total"],
        "train_rows": diag["train_rows"],
        "stockout_prevalence_pct": diag["stockout_prevalence_pct"],
        "full_stockout_train_rows": diag["full_stockout_train_rows"],
        "partial_stockout_train_rows": diag["partial_stockout_train_rows"],
        "imputed_train_rows": diag["imputed_train_rows"],
        "naive": {
            "observed_rmse": naive.observed_rmse,
            "latent_rmse": naive.latent_rmse,
            "stockout_day_rate_pct": naive.stockout_day_rate_pct,
            "unit_fill_rate_pct": naive.unit_fill_rate_pct,
            "holding_cost_usd": naive.holding_cost_usd,
            "stockout_cost_usd": naive.stockout_cost_usd,
            "total_cost_usd": naive.total_cost_usd,
            "lost_units": naive.lost_units,
        },
        "censored_imputed": {
            "observed_rmse": imputed.observed_rmse,
            "latent_rmse": imputed.latent_rmse,
            "stockout_day_rate_pct": imputed.stockout_day_rate_pct,
            "unit_fill_rate_pct": imputed.unit_fill_rate_pct,
            "holding_cost_usd": imputed.holding_cost_usd,
            "stockout_cost_usd": imputed.stockout_cost_usd,
            "total_cost_usd": imputed.total_cost_usd,
            "lost_units": imputed.lost_units,
        },
        "deltas": {
            "observed_rmse_delta": round(imputed.observed_rmse - naive.observed_rmse, 4),
            "latent_rmse_delta": round(imputed.latent_rmse - naive.latent_rmse, 4),
            "stockout_day_rate_delta_pp": round(
                imputed.stockout_day_rate_pct - naive.stockout_day_rate_pct, 2
            ),
            "unit_fill_rate_delta_pp": round(
                imputed.unit_fill_rate_pct - naive.unit_fill_rate_pct, 2
            ),
            "holding_cost_delta_usd": round(
                imputed.holding_cost_usd - naive.holding_cost_usd, 2
            ),
            "stockout_cost_delta_usd": round(
                imputed.stockout_cost_usd - naive.stockout_cost_usd, 2
            ),
            "net_cost_savings_usd": round(naive.total_cost_usd - imputed.total_cost_usd, 2),
            "lost_units_avoided": int(naive.lost_units - imputed.lost_units),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_experiment()
    print(json.dumps(res["deltas"], indent=2))
