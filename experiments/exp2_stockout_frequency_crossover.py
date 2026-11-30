"""Experiment 2: Stockout prevalence sweep to locate the regime where imputation loses.

Sweeps historical stockout pressure from 0.0 (near-zero stockouts) to 1.4
(severe stockouts) to find the exact stockout prevalence where censoring
imputation adds estimation variance and costs more than the naive POS baseline.
"""

from __future__ import annotations

import json
from pathlib import Path

from stockout_censored_demand.cli import run_comparison

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "experiments" / "exp2_stockout_frequency_crossover.json"
PRESSURE_GRID = (0.0, 0.2, 0.35, 0.6, 0.8, 1.0, 1.25)


def run_experiment(policy_path: Path | None = None) -> dict[str, object]:
    policy = policy_path or (REPO_ROOT / "config" / "default_policy.yaml")
    rows: list[dict[str, object]] = []

    for pressure in PRESSURE_GRID:
        naive, imputed, diag = run_comparison(policy, stockout_pressure=pressure)
        savings = round(naive.total_cost_usd - imputed.total_cost_usd, 2)
        rows.append(
            {
                "stockout_pressure": pressure,
                "train_stockout_prevalence_pct": diag["stockout_prevalence_pct"],
                "naive_observed_rmse": naive.observed_rmse,
                "imputed_observed_rmse": imputed.observed_rmse,
                "naive_total_cost_usd": naive.total_cost_usd,
                "imputed_total_cost_usd": imputed.total_cost_usd,
                "net_cost_savings_usd": savings,
                "imputation_wins": savings > 0.0,
            }
        )

    losing_regimes = [r for r in rows if not r["imputation_wins"]]
    winning_regimes = [r for r in rows if r["imputation_wins"]]
    worst_loss = min(rows, key=lambda r: float(r["net_cost_savings_usd"]))
    first_win = winning_regimes[0] if winning_regimes else None

    payload = {
        "experiment": "exp2_stockout_frequency_crossover",
        "points_evaluated": len(rows),
        "losing_regime_count": len(losing_regimes),
        "worst_loss_usd": round(abs(float(worst_loss["net_cost_savings_usd"])), 2),
        "worst_loss_prevalence_pct": worst_loss["train_stockout_prevalence_pct"],
        "crossover_first_win_prevalence_pct": (
            first_win["train_stockout_prevalence_pct"] if first_win else None
        ),
        "sweep": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_experiment()
    print(json.dumps(res, indent=2))
