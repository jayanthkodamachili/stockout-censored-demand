"""Command-line diagnostic interface for stockout-censored-demand.

Exists to give operators and reviewers a single offline command that prints a
scannable comparison table (naive vs. censored-imputed forecasting) and returns
explicit exit codes separating a negative regime verdict (2) from a runtime
failure (1).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stockout_censored_demand.config import AuditValidationError, load_policy
from stockout_censored_demand.forecaster import fit_and_predict_horizon
from stockout_censored_demand.imputation import impute_censored_demand
from stockout_censored_demand.ledger import generate_ledger
from stockout_censored_demand.replenishment import EvaluationSummary, evaluate_replenishment_policy
from stockout_censored_demand.sql_store import reconstruct_ledger_via_sql

EXIT_IMPROVED = 0
EXIT_RUNTIME_ERROR = 1
EXIT_NO_IMPROVEMENT = 2


def run_comparison(
    policy_path: str | Path,
    stockout_pressure: float = 1.0,
    include_partial: bool | None = None,
) -> tuple[EvaluationSummary, EvaluationSummary, dict[str, object]]:
    """Run full SQL reconstruction, imputation, forecasting, and replenishment comparison."""
    config = load_policy(policy_path)
    dataset = generate_ledger(config, stockout_pressure=stockout_pressure)
    reconstructed, abc_xyz = reconstruct_ledger_via_sql(dataset, config)
    imputed_df = impute_censored_demand(
        reconstructed, config, include_partial_stockouts=include_partial
    )

    naive_tr, naive_te, sorted_df = fit_and_predict_horizon(imputed_df, "units_sold", config)
    imp_tr, imp_te, _ = fit_and_predict_horizon(imputed_df, "imputed_demand", config)

    naive_eval = evaluate_replenishment_policy(
        "naive_raw_sales",
        sorted_df,
        dataset.skus,
        abc_xyz,
        naive_tr,
        naive_te,
        config,
    )
    imp_eval = evaluate_replenishment_policy(
        "censored_imputed",
        sorted_df,
        dataset.skus,
        abc_xyz,
        imp_tr,
        imp_te,
        config,
    )

    train_df = imputed_df.loc[imputed_df["day_index"] < config.ledger.train_days]
    diagnostics = {
        "rows_total": int(len(imputed_df)),
        "train_rows": int(len(train_df)),
        "full_stockout_train_rows": int(train_df["is_full_stockout"].sum()),
        "partial_stockout_train_rows": int(train_df["is_partial_stockout"].sum()),
        "stockout_prevalence_pct": round(100.0 * float(train_df["is_right_censored"].mean()), 2),
        "imputed_train_rows": int(train_df["was_imputed"].sum()),
        "net_cost_savings_usd": round(naive_eval.total_cost_usd - imp_eval.total_cost_usd, 2),
    }
    return naive_eval, imp_eval, diagnostics


def format_comparison_table(
    naive: EvaluationSummary,
    imputed: EvaluationSummary,
    diagnostics: dict[str, object],
) -> str:
    """Format a compact, scannable diagnostic table for terminal output."""
    savings = naive.total_cost_usd - imputed.total_cost_usd
    verdict = "IMPROVED" if savings > 0 else "NO_IMPROVEMENT"
    lines = [
        "=== Stockout-Censored Demand Audit ===",
        (
            f"Rows: {diagnostics['rows_total']:,} | "
            f"Train Stockout Rate: {diagnostics['stockout_prevalence_pct']:.2f}% "
            f"(Full: {diagnostics['full_stockout_train_rows']:,}, "
            f"Partial: {diagnostics['partial_stockout_train_rows']:,})"
        ),
        "",
        f"{'Metric':<26} {'Naive POS':>14} {'Censored Imputed':>18} {'Delta':>14}",
        "-" * 76,
        (
            f"{'Observed RMSE (deceptive)':<26} {naive.observed_rmse:>14.4f} "
            f"{imputed.observed_rmse:>18.4f} {imputed.observed_rmse - naive.observed_rmse:>+14.4f}"
        ),
        (
            f"{'True Latent RMSE':<26} {naive.latent_rmse:>14.4f} "
            f"{imputed.latent_rmse:>18.4f} {imputed.latent_rmse - naive.latent_rmse:>+14.4f}"
        ),
        (
            f"{'Stockout Day Rate (%)':<26} {naive.stockout_day_rate_pct:>14.2f} "
            f"{imputed.stockout_day_rate_pct:>18.2f} "
            f"{imputed.stockout_day_rate_pct - naive.stockout_day_rate_pct:>+14.2f}"
        ),
        (
            f"{'Unit Fill Rate (%)':<26} {naive.unit_fill_rate_pct:>14.2f} "
            f"{imputed.unit_fill_rate_pct:>18.2f} "
            f"{imputed.unit_fill_rate_pct - naive.unit_fill_rate_pct:>+14.2f}"
        ),
        (
            f"{'Holding Cost ($)':<26} {naive.holding_cost_usd:>14,.2f} "
            f"{imputed.holding_cost_usd:>18,.2f} "
            f"{imputed.holding_cost_usd - naive.holding_cost_usd:>+14,.2f}"
        ),
        (
            f"{'Stockout Penalty ($)':<26} {naive.stockout_cost_usd:>14,.2f} "
            f"{imputed.stockout_cost_usd:>18,.2f} "
            f"{imputed.stockout_cost_usd - naive.stockout_cost_usd:>+14,.2f}"
        ),
        (
            f"{'Total Inventory Cost ($)':<26} {naive.total_cost_usd:>14,.2f} "
            f"{imputed.total_cost_usd:>18,.2f} "
            f"{imputed.total_cost_usd - naive.total_cost_usd:>+14,.2f}"
        ),
        "-" * 76,
        f"Verdict: {verdict} (Net Savings: ${savings:,.2f})",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stockout-audit",
        description="Audit stockout-censored POS forecasting vs. closed-loop replenishment cost.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cmp_p = sub.add_parser("compare", help="Compare naive vs. censored-imputed forecasting")
    cmp_p.add_argument(
        "--policy",
        default="config/default_policy.yaml",
        help="Path to YAML policy configuration",
    )
    cmp_p.add_argument(
        "--stockout-pressure",
        type=float,
        default=1.0,
        help="Historical stockout pressure multiplier (>= 0.0)",
    )
    cmp_p.add_argument(
        "--zero-only",
        action="store_true",
        help="Impute only zero-sales stockouts (disable partial stockout detection)",
    )
    cmp_p.add_argument("--json", action="store_true", help="Emit JSON summary instead of table")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "compare":
            include_partial = False if args.zero_only else None
            naive, imputed, diag = run_comparison(
                policy_path=args.policy,
                stockout_pressure=args.stockout_pressure,
                include_partial=include_partial,
            )
            if args.json:
                payload = {
                    "diagnostics": diag,
                    "naive": {
                        "observed_rmse": naive.observed_rmse,
                        "latent_rmse": naive.latent_rmse,
                        "stockout_day_rate_pct": naive.stockout_day_rate_pct,
                        "unit_fill_rate_pct": naive.unit_fill_rate_pct,
                        "holding_cost_usd": naive.holding_cost_usd,
                        "stockout_cost_usd": naive.stockout_cost_usd,
                        "total_cost_usd": naive.total_cost_usd,
                    },
                    "imputed": {
                        "observed_rmse": imputed.observed_rmse,
                        "latent_rmse": imputed.latent_rmse,
                        "stockout_day_rate_pct": imputed.stockout_day_rate_pct,
                        "unit_fill_rate_pct": imputed.unit_fill_rate_pct,
                        "holding_cost_usd": imputed.holding_cost_usd,
                        "stockout_cost_usd": imputed.stockout_cost_usd,
                        "total_cost_usd": imputed.total_cost_usd,
                    },
                }
                print(json.dumps(payload, indent=2))
            else:
                print(format_comparison_table(naive, imputed, diag))
            return EXIT_IMPROVED if diag["net_cost_savings_usd"] > 0 else EXIT_NO_IMPROVEMENT
    except AuditValidationError as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR
    except Exception as exc:  # pragma: no cover
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR
    return EXIT_RUNTIME_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
