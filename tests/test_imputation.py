"""Property tests for right-censored truncated-normal demand imputation."""

from __future__ import annotations

import unittest

import numpy as np

from stockout_censored_demand.config import AuditValidationError, parse_policy_dict
from stockout_censored_demand.imputation import (
    impute_censored_demand,
    truncated_normal_expectation,
)
from stockout_censored_demand.ledger import generate_ledger
from stockout_censored_demand.sql_store import reconstruct_ledger_via_sql
from tests.test_config import _valid_raw_policy


class TestCensoredImputation(unittest.TestCase):
    def setUp(self) -> None:
        raw = _valid_raw_policy()
        raw["ledger"]["num_skus"] = 24
        raw["ledger"]["num_days"] = 90
        raw["ledger"]["train_days"] = 60
        raw["ledger"]["test_days"] = 30
        self.cfg = parse_policy_dict(raw)
        ds = generate_ledger(self.cfg, stockout_pressure=1.3)
        self.rec, _ = reconstruct_ledger_via_sql(ds, self.cfg)

    def test_truncated_normal_expectation_is_always_at_least_lower_bound(self) -> None:
        bounds = np.array([0.0, 5.0, 15.0, 50.0, 200.0])
        mu = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        sigma = np.array([3.0, 3.0, 3.0, 3.0, 3.0])
        est = truncated_normal_expectation(bounds, mu, sigma)
        self.assertTrue(np.all(np.isfinite(est)))
        self.assertTrue(np.all(est >= bounds))

    def test_extreme_upper_tail_mills_ratio_never_underflows_to_nan(self) -> None:
        """Pins the IEEE 754 float64 survival underflow bug when z > 8.

        Direct norm.pdf(z) / norm.sf(z) produces 0.0 / 0.0 = NaN once z exceeds
        ~8.3 in float64. The asymptotic expansion z + 1/z keeps estimates finite
        and strictly above the observed censoring threshold.
        """
        bounds = np.array([100.0, 500.0])
        mu = np.array([5.0, 5.0])
        sigma = np.array([2.0, 2.0])
        est = truncated_normal_expectation(bounds, mu, sigma)
        self.assertTrue(np.all(np.isfinite(est)))
        self.assertTrue(np.all(est >= bounds))

    def test_uncensored_days_are_never_modified_by_imputation(self) -> None:
        imp = impute_censored_demand(self.rec, self.cfg, include_partial_stockouts=True)
        unc = imp["is_right_censored"] == 0
        self.assertTrue(np.allclose(imp.loc[unc, "imputed_demand"], imp.loc[unc, "units_sold"]))
        self.assertEqual(int(imp.loc[unc, "was_imputed"].sum()), 0)

    def test_test_horizon_rows_are_never_imputed_to_prevent_leakage(self) -> None:
        imp = impute_censored_demand(self.rec, self.cfg, include_partial_stockouts=True)
        test_rows = imp["day_index"] >= self.cfg.ledger.train_days
        self.assertEqual(int(imp.loc[test_rows, "was_imputed"].sum()), 0)

    def test_imputed_demand_is_always_at_least_observed_units_sold(self) -> None:
        imp = impute_censored_demand(self.rec, self.cfg, include_partial_stockouts=True)
        self.assertTrue((imp["imputed_demand"] >= imp["units_sold"] - 1e-9).all())

    def test_zero_only_mode_skips_partial_stockout_rows(self) -> None:
        imp_zero = impute_censored_demand(self.rec, self.cfg, include_partial_stockouts=False)
        partial_train = (self.rec["is_partial_stockout"] == 1) & (
            self.rec["day_index"] < self.cfg.ledger.train_days
        )
        if partial_train.any():
            self.assertEqual(int(imp_zero.loc[partial_train, "was_imputed"].sum()), 0)

    def test_full_plus_partial_mode_imputes_at_least_as_many_rows_as_zero_only(self) -> None:
        imp_full = impute_censored_demand(self.rec, self.cfg, include_partial_stockouts=True)
        imp_zero = impute_censored_demand(self.rec, self.cfg, include_partial_stockouts=False)
        self.assertGreaterEqual(
            int(imp_full["was_imputed"].sum()), int(imp_zero["was_imputed"].sum())
        )

    def test_genuine_zero_demand_with_stock_remains_exact_zero(self) -> None:
        imp = impute_censored_demand(self.rec, self.cfg, include_partial_stockouts=True)
        genuine_zero = (imp["units_sold"] == 0) & (imp["reconstructed_closing_stock"] > 0)
        self.assertTrue(genuine_zero.any())
        self.assertTrue((imp.loc[genuine_zero, "imputed_demand"] == 0.0).all())

    def test_missing_required_column_raises_validation_error(self) -> None:
        bad = self.rec.drop(columns=["is_right_censored"])
        with self.assertRaises(AuditValidationError):
            impute_censored_demand(bad, self.cfg)

    def test_all_censored_training_horizon_raises_validation_error(self) -> None:
        all_cens = self.rec.copy()
        all_cens["is_right_censored"] = 1
        all_cens["is_full_stockout"] = 1
        with self.assertRaises(AuditValidationError):
            impute_censored_demand(all_cens, self.cfg)


if __name__ == "__main__":
    unittest.main()
