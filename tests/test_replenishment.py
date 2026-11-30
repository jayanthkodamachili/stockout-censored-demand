"""Property tests for dynamic safety stock and closed-loop replenishment evaluation."""

from __future__ import annotations

import unittest

import numpy as np

from stockout_censored_demand.config import AuditValidationError, parse_policy_dict
from stockout_censored_demand.forecaster import fit_and_predict_horizon
from stockout_censored_demand.imputation import impute_censored_demand
from stockout_censored_demand.ledger import generate_ledger
from stockout_censored_demand.replenishment import (
    compute_dynamic_safety_stock,
    evaluate_replenishment_policy,
)
from stockout_censored_demand.sql_store import reconstruct_ledger_via_sql
from tests.test_config import _valid_raw_policy


class TestReplenishmentSimulation(unittest.TestCase):
    def setUp(self) -> None:
        raw = _valid_raw_policy()
        raw["ledger"]["num_skus"] = 18
        raw["ledger"]["num_days"] = 90
        raw["ledger"]["train_days"] = 60
        raw["ledger"]["test_days"] = 30
        self.cfg = parse_policy_dict(raw)

    def test_safety_stock_increases_monotonically_with_lead_time_variance(self) -> None:
        ss_low = compute_dynamic_safety_stock(20.0, 4.0, 5.0, 0.5, 1.645)
        ss_high = compute_dynamic_safety_stock(20.0, 4.0, 5.0, 2.0, 1.645)
        self.assertGreater(ss_high, ss_low)

    def test_safety_stock_rejects_non_positive_lead_time_or_service_z(self) -> None:
        with self.assertRaises(AuditValidationError):
            compute_dynamic_safety_stock(10.0, 2.0, 0.0, 1.0, 1.645)
        with self.assertRaises(AuditValidationError):
            compute_dynamic_safety_stock(10.0, 2.0, 5.0, 1.0, 0.0)

    def test_total_cost_equals_holding_cost_plus_stockout_cost(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.0)
        rec, abc = reconstruct_ledger_via_sql(ds, self.cfg)
        tr_p, te_p, sorted_df = fit_and_predict_horizon(rec, "units_sold", self.cfg)
        summary = evaluate_replenishment_policy(
            "naive", sorted_df, ds.skus, abc, tr_p, te_p, self.cfg
        )
        self.assertAlmostEqual(
            summary.total_cost_usd,
            summary.holding_cost_usd + summary.stockout_cost_usd,
            places=2,
        )

    def test_unit_fill_rate_lies_within_zero_to_hundred_percent(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.0)
        rec, abc = reconstruct_ledger_via_sql(ds, self.cfg)
        tr_p, te_p, sorted_df = fit_and_predict_horizon(rec, "units_sold", self.cfg)
        summary = evaluate_replenishment_policy(
            "naive", sorted_df, ds.skus, abc, tr_p, te_p, self.cfg
        )
        self.assertGreaterEqual(summary.unit_fill_rate_pct, 0.0)
        self.assertLessEqual(summary.unit_fill_rate_pct, 100.0)

    def test_mismatched_prediction_length_raises_validation_error(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.0)
        rec, abc = reconstruct_ledger_via_sql(ds, self.cfg)
        with self.assertRaises(AuditValidationError):
            evaluate_replenishment_policy(
                "bad", rec, ds.skus, abc, np.ones(5), np.ones(5), self.cfg
            )

    def test_censored_imputation_reduces_lost_units_under_high_stockout_pressure(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.3)
        rec, abc = reconstruct_ledger_via_sql(ds, self.cfg)
        imp = impute_censored_demand(rec, self.cfg)
        n_tr, n_te, s_df = fit_and_predict_horizon(imp, "units_sold", self.cfg)
        i_tr, i_te, _ = fit_and_predict_horizon(imp, "imputed_demand", self.cfg)
        naive_eval = evaluate_replenishment_policy(
            "naive", s_df, ds.skus, abc, n_tr, n_te, self.cfg
        )
        imp_eval = evaluate_replenishment_policy(
            "imputed", s_df, ds.skus, abc, i_tr, i_te, self.cfg
        )
        self.assertLessEqual(imp_eval.lost_units, naive_eval.lost_units)

    def test_per_sku_breakdown_contains_all_skus_with_abc_xyz_labels(self) -> None:
        ds = generate_ledger(self.cfg)
        rec, abc = reconstruct_ledger_via_sql(ds, self.cfg)
        tr_p, te_p, sorted_df = fit_and_predict_horizon(rec, "units_sold", self.cfg)
        summary = evaluate_replenishment_policy(
            "naive", sorted_df, ds.skus, abc, tr_p, te_p, self.cfg
        )
        self.assertEqual(len(summary.per_sku), self.cfg.ledger.num_skus)
        self.assertTrue(summary.per_sku["abc_xyz"].str.contains("-").all())


if __name__ == "__main__":
    unittest.main()
