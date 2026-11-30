"""Experiment 3: Ablation of partial stockout right-censoring vs. zero-only imputation.

Tests whether imputing partial stockouts (closing_stock == 0 and units_sold > 0)
via truncated-normal conditional expectation improves or hurts total cost
compared to imputing only full zero-sales stockouts.
"""

from __future__ import annotations

import json
from pathlib import Path

from stockout_censored_demand.cli import run_comparison

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "experiments" / "exp3_partial_censoring_ablation.json"


def run_experiment(policy_path: Path | None = None) -> dict[str, object]:
    policy = policy_path or (REPO_ROOT / "config" / "default_policy.yaml")
    naive, full_plus_partial, diag_full = run_comparison(
        policy, stockout_pressure=1.0, include_partial=True
    )
    _, zero_only, diag_zero = run_comparison(
        policy, stockout_pressure=1.0, include_partial=False
    )

    partial_vs_zero_cost_delta = round(
        full_plus_partial.total_cost_usd - zero_only.total_cost_usd, 2
    )
    payload = {
        "experiment": "exp3_partial_censoring_ablation",
        "partial_stockout_train_rows": diag_full["partial_stockout_train_rows"],
        "full_stockout_train_rows": diag_full["full_stockout_train_rows"],
        "naive_total_cost_usd": naive.total_cost_usd,
        "zero_only": {
            "imputed_rows": diag_zero["imputed_train_rows"],
            "latent_rmse": zero_only.latent_rmse,
            "stockout_day_rate_pct": zero_only.stockout_day_rate_pct,
            "holding_cost_usd": zero_only.holding_cost_usd,
            "stockout_cost_usd": zero_only.stockout_cost_usd,
            "total_cost_usd": zero_only.total_cost_usd,
            "savings_vs_naive_usd": round(naive.total_cost_usd - zero_only.total_cost_usd, 2),
        },
        "full_plus_partial": {
            "imputed_rows": diag_full["imputed_train_rows"],
            "latent_rmse": full_plus_partial.latent_rmse,
            "stockout_day_rate_pct": full_plus_partial.stockout_day_rate_pct,
            "holding_cost_usd": full_plus_partial.holding_cost_usd,
            "stockout_cost_usd": full_plus_partial.stockout_cost_usd,
            "total_cost_usd": full_plus_partial.total_cost_usd,
            "savings_vs_naive_usd": round(
                naive.total_cost_usd - full_plus_partial.total_cost_usd, 2
            ),
        },
        "partial_vs_zero_cost_delta_usd": partial_vs_zero_cost_delta,
        "zero_only_beats_full_plus_partial": partial_vs_zero_cost_delta > 0.0,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_experiment()
    print(json.dumps(res, indent=2))
