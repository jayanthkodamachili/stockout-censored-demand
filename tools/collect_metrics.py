"""Collect machine-measured test, coverage, and experiment metrics into docs/metrics.json.

Reads junit.xml and coverage.json produced by the test step rather than parsing
console progress output, and consolidates all four experiment JSONs with their
prose anchor phrases so check_numbers.py can verify every published figure.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "docs" / "experiments"
OUT_PATH = REPO_ROOT / "docs" / "metrics.json"


def _read_junit_total(junit_path: Path) -> int:
    if not junit_path.exists():
        raise FileNotFoundError(f"Missing {junit_path}; run `make test` first.")
    root = ET.parse(junit_path).getroot()
    if root.tag == "testsuite":
        return int(root.attrib["tests"])
    return sum(int(ts.attrib.get("tests", 0)) for ts in root.findall("testsuite"))


def _read_coverage_pct(cov_path: Path) -> float:
    if not cov_path.exists():
        raise FileNotFoundError(f"Missing {cov_path}; run `make test` first.")
    data = json.loads(cov_path.read_text(encoding="utf-8"))
    return round(float(data["totals"]["percent_covered"]), 2)


def _load_json(name: str) -> dict:
    path = EXP_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing experiment output {path}; run `make experiments`.")
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect metrics into docs/metrics.json")
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Read existing junit.xml and coverage.json instead of running tests",
    )
    parser.add_argument(
        "--run-experiments",
        action="store_true",
        help="Re-run all experiments before collecting metrics",
    )
    args = parser.parse_args(argv)

    if not args.skip_tests:
        subprocess.run([sys.executable, str(REPO_ROOT / "tools" / "run_tests.py")], check=True)

    required_exps = [
        "exp1_spiral_comparison.json",
        "exp2_stockout_frequency_crossover.json",
        "exp3_partial_censoring_ablation.json",
        "exp4_abc_xyz_tier_breakdown.json",
    ]
    if args.run_experiments or any(not (EXP_DIR / f).exists() for f in required_exps):
        subprocess.run([sys.executable, str(REPO_ROOT / "experiments" / "run_all.py")], check=True)

    tests_total = _read_junit_total(REPO_ROOT / "junit.xml")
    coverage_pct = _read_coverage_pct(REPO_ROOT / "coverage.json")

    e1 = _load_json("exp1_spiral_comparison.json")
    e2 = _load_json("exp2_stockout_frequency_crossover.json")
    e3 = _load_json("exp3_partial_censoring_ablation.json")
    e4 = _load_json("exp4_abc_xyz_tier_breakdown.json")

    a_tier = next(r for r in e4["by_abc_tier"] if r["abc_tier"] == "A")
    interm_cohort = next(
        r for r in e4["by_cohort"] if r["cohort"] == "genuine_intermittent_c_tier"
    )

    metrics = {
        "tests_total": tests_total,
        "coverage_line_pct": coverage_pct,
        "rows_total": e1["rows_total"],
        "stockout_prevalence_pct": e1["stockout_prevalence_pct"],
        "full_stockout_train_rows": e1["full_stockout_train_rows"],
        "partial_stockout_train_rows": e1["partial_stockout_train_rows"],
        "naive_observed_rmse": e1["naive"]["observed_rmse"],
        "imputed_observed_rmse": e1["censored_imputed"]["observed_rmse"],
        "observed_rmse_delta": e1["deltas"]["observed_rmse_delta"],
        "naive_latent_rmse": e1["naive"]["latent_rmse"],
        "imputed_latent_rmse": e1["censored_imputed"]["latent_rmse"],
        "latent_rmse_delta": abs(e1["deltas"]["latent_rmse_delta"]),
        "naive_total_cost_usd": e1["naive"]["total_cost_usd"],
        "imputed_total_cost_usd": e1["censored_imputed"]["total_cost_usd"],
        "net_cost_savings_usd": e1["deltas"]["net_cost_savings_usd"],
        "lost_units_avoided": e1["deltas"]["lost_units_avoided"],
        "holding_cost_delta_usd": e1["deltas"]["holding_cost_delta_usd"],
        "stockout_day_rate_naive_pct": e1["naive"]["stockout_day_rate_pct"],
        "stockout_day_rate_imp_pct": e1["censored_imputed"]["stockout_day_rate_pct"],
        "unit_fill_rate_naive_pct": e1["naive"]["unit_fill_rate_pct"],
        "unit_fill_rate_imp_pct": e1["censored_imputed"]["unit_fill_rate_pct"],
        "worst_loss_usd": e2["worst_loss_usd"],
        "worst_loss_prevalence_pct": e2["worst_loss_prevalence_pct"],
        "crossover_first_win_prevalence_pct": e2["crossover_first_win_prevalence_pct"],
        "zero_only_total_cost_usd": e3["zero_only"]["total_cost_usd"],
        "partial_vs_zero_cost_delta_usd": e3["partial_vs_zero_cost_delta_usd"],
        "skus_where_imputation_lost": e4["skus_where_imputation_lost"],
        "total_skus": e4["total_skus"],
        "a_tier_savings_usd": a_tier["net_savings_usd"],
        "a_tier_sku_count": a_tier["sku_count"],
        "intermittent_lost_skus": interm_cohort["skus_where_imputation_lost"],
        "intermittent_total_skus": interm_cohort["sku_count"],
    }

    anchors = {
        "tests_total": ["{} tests", "{} property tests"],
        "coverage_line_pct": ["{}% line coverage", "{}% coverage"],
        "rows_total": ["{:,} rows", "{:,}-row"],
        "stockout_prevalence_pct": ["{}% stockout", "{}% training stockout"],
        "full_stockout_train_rows": ["{:,} full stockout"],
        "partial_stockout_train_rows": ["{:,} partial stockout"],
        "naive_observed_rmse": ["{} vs.", "| {} |"],
        "imputed_observed_rmse": ["vs. {}", "| {} |"],
        "observed_rmse_delta": ["+{} observed RMSE", "+{} worse"],
        "naive_latent_rmse": ["{} to ", "| {} |"],
        "imputed_latent_rmse": ["to {}", "| {} |"],
        "net_cost_savings_usd": ["${:,.2f} net savings", "saves ${:,.2f}", "${:,.2f}"],
        "lost_units_avoided": ["{:,} lost units"],
        "holding_cost_delta_usd": ["+${:,.2f} in holding", "${:,.2f} more in holding"],
        "worst_loss_usd": ["loses ${:,.2f}", "-${:,.2f}"],
        "worst_loss_prevalence_pct": ["{}% prevalence", "{}% training stockout"],
        "crossover_first_win_prevalence_pct": ["{}% prevalence", "at {}%"],
        "zero_only_total_cost_usd": ["${:,.2f}"],
        "partial_vs_zero_cost_delta_usd": ["${:,.2f} more", "+${:,.2f}"],
        "skus_where_imputation_lost": ["{} of 200 SKUs", "{}/200 SKUs"],
        "a_tier_savings_usd": ["${:,.2f}"],
        "intermittent_lost_skus": ["{} of 30"],
    }

    checked_docs = [
        "README.md",
        "CHANGELOG.md",
        "docs/adr/ADR-001-right-censored-stockout-semantics.md",
        "docs/adr/ADR-002-deterministic-sqlite-with-postgres-sql-parity.md",
        "docs/adr/ADR-003-closed-loop-replenishment-evaluation.md",
        "docs/adr/ADR-004-newton-boosted-trees-and-optional-xgboost-adapter.md",
        "docs/adr/ADR-005-measurement-boundaries-and-unobservable-substitutions.md",
    ]

    payload = {
        "metrics": metrics,
        "anchors": anchors,
        "checked_documents": checked_docs,
        "note": "Every value is produced by running the test suite and deterministic experiments.",
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[collect_metrics] Wrote {len(metrics)} verified metrics to {OUT_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
