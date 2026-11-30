"""Experiment 4: ABC-XYZ SKU tier and cohort breakdown of imputation ROI.

Shows where censored-demand imputation generates the bulk of savings (A-tier
fast movers) and exposes which long-tail tiers or awkward cohorts experience
negative ROI or increased holding cost.
"""

from __future__ import annotations

import json
from pathlib import Path

from stockout_censored_demand.cli import run_comparison

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "experiments" / "exp4_abc_xyz_tier_breakdown.json"


def run_experiment(policy_path: Path | None = None) -> dict[str, object]:
    policy = policy_path or (REPO_ROOT / "config" / "default_policy.yaml")
    naive, imputed, _ = run_comparison(policy, stockout_pressure=1.0)

    merged = naive.per_sku.merge(
        imputed.per_sku[
            [
                "sku_id",
                "holding_cost_usd",
                "stockout_cost_usd",
                "total_cost_usd",
                "lost_units",
                "stockout_days",
            ]
        ],
        on="sku_id",
        suffixes=("_naive", "_imp"),
    )
    merged["net_savings_usd"] = merged["total_cost_usd_naive"] - merged["total_cost_usd_imp"]

    abc_rows: list[dict[str, object]] = []
    for tier, grp in merged.groupby("abc_tier", sort=True):
        abc_rows.append(
            {
                "abc_tier": str(tier),
                "sku_count": int(len(grp)),
                "naive_total_cost_usd": round(float(grp["total_cost_usd_naive"].sum()), 2),
                "imputed_total_cost_usd": round(float(grp["total_cost_usd_imp"].sum()), 2),
                "net_savings_usd": round(float(grp["net_savings_usd"].sum()), 2),
                "lost_units_avoided": int(
                    grp["lost_units_naive"].sum() - grp["lost_units_imp"].sum()
                ),
            }
        )

    cohort_rows: list[dict[str, object]] = []
    for cohort, grp in merged.groupby("cohort", sort=True):
        cohort_rows.append(
            {
                "cohort": str(cohort),
                "sku_count": int(len(grp)),
                "naive_total_cost_usd": round(float(grp["total_cost_usd_naive"].sum()), 2),
                "imputed_total_cost_usd": round(float(grp["total_cost_usd_imp"].sum()), 2),
                "net_savings_usd": round(float(grp["net_savings_usd"].sum()), 2),
                "skus_where_imputation_lost": int((grp["net_savings_usd"] < 0.0).sum()),
            }
        )

    skus_worse = int((merged["net_savings_usd"] < 0.0).sum())
    payload = {
        "experiment": "exp4_abc_xyz_tier_breakdown",
        "total_skus": int(len(merged)),
        "skus_where_imputation_lost": skus_worse,
        "skus_where_imputation_won_or_tied": int(len(merged) - skus_worse),
        "by_abc_tier": abc_rows,
        "by_cohort": cohort_rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_experiment()
    print(json.dumps(res, indent=2))
