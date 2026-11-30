"""Run all deterministic offline experiments and print a summary table."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from experiments import (  # noqa: E402
    exp1_spiral_comparison,
    exp2_stockout_frequency_crossover,
    exp3_partial_censoring_ablation,
    exp4_abc_xyz_tier_breakdown,
)


def main() -> int:
    e1 = exp1_spiral_comparison.run_experiment()
    e2 = exp2_stockout_frequency_crossover.run_experiment()
    e3 = exp3_partial_censoring_ablation.run_experiment()
    e4 = exp4_abc_xyz_tier_breakdown.run_experiment()

    print("=== Experiment Suite Summary ===")
    print(
        f"Exp1 (120k Ledger): Naive ObsRMSE={e1['naive']['observed_rmse']} vs "
        f"Imp ObsRMSE={e1['censored_imputed']['observed_rmse']} | "
        f"Net Savings=${e1['deltas']['net_cost_savings_usd']:,.2f}"
    )
    print(
        f"Exp2 (Sweep): Losing Regimes={e2['losing_regime_count']}/{e2['points_evaluated']} | "
        f"Worst Loss=${e2['worst_loss_usd']:,.2f} at {e2['worst_loss_prevalence_pct']}%"
    )
    print(
        f"Exp3 (Partial Ablation): Zero-Only=${e3['zero_only']['total_cost_usd']:,.2f} vs "
        f"Full+Partial=${e3['full_plus_partial']['total_cost_usd']:,.2f} "
        f"(Delta=${e3['partial_vs_zero_cost_delta_usd']:+,.2f})"
    )
    print(
        f"Exp4 (SKU Breakdown): Imputation lost on "
        f"{e4['skus_where_imputation_lost']}/{e4['total_skus']} SKUs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
