"""Property tests for Newton-boosted trees and optional XGBoost adapter."""

from __future__ import annotations

import builtins
import unittest

import numpy as np

from stockout_censored_demand.config import AuditValidationError, parse_policy_dict
from stockout_censored_demand.forecaster import (
    NewtonBoostedForecaster,
    XGBoostAdapter,
    build_feature_frame,
    fit_and_predict_horizon,
)
from stockout_censored_demand.ledger import generate_ledger
from stockout_censored_demand.sql_store import reconstruct_ledger_via_sql
from tests.test_config import _valid_raw_policy


class TestForecaster(unittest.TestCase):
    def setUp(self) -> None:
        raw = _valid_raw_policy()
        raw["ledger"]["num_skus"] = 12
        raw["ledger"]["num_days"] = 60
        raw["ledger"]["train_days"] = 40
        raw["ledger"]["test_days"] = 20
        self.cfg = parse_policy_dict(raw)

    def test_newton_forecaster_reduces_squared_error_on_nonlinear_signal(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.uniform(-2.0, 2.0, size=(300, 3))
        y = np.maximum(0.0, 10.0 + 4.0 * x[:, 0] - 2.5 * (x[:, 1] > 0.0) + 1.5 * x[:, 2])
        model = NewtonBoostedForecaster(self.cfg.forecaster).fit(x, y)
        preds = model.predict(x)
        base_rmse = float(np.sqrt(np.mean((y - np.mean(y)) ** 2)))
        model_rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
        self.assertLess(model_rmse, base_rmse * 0.55)

    def test_newton_forecaster_is_deterministic_across_repeated_fits(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.normal(size=(150, 4))
        y = np.maximum(0.0, 5.0 + 2.0 * x[:, 0])
        p1 = NewtonBoostedForecaster(self.cfg.forecaster).fit(x, y).predict(x)
        p2 = NewtonBoostedForecaster(self.cfg.forecaster).fit(x, y).predict(x)
        np.testing.assert_array_equal(p1, p2)

    def test_newton_forecaster_predictions_are_always_non_negative(self) -> None:
        x = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 3.0], [3.0, 2.0]])
        y = np.array([0.0, 0.0, 1.0, 2.0])
        model = NewtonBoostedForecaster(self.cfg.forecaster).fit(x, y)
        preds = model.predict(x)
        self.assertTrue(np.all(preds >= 0.0))

    def test_predict_before_fit_raises_validation_error(self) -> None:
        model = NewtonBoostedForecaster(self.cfg.forecaster)
        with self.assertRaises(AuditValidationError):
            model.predict(np.ones((4, 2)))

    def test_nan_in_features_raises_validation_error(self) -> None:
        model = NewtonBoostedForecaster(self.cfg.forecaster)
        x = np.ones((6, 2))
        x[2, 1] = np.nan
        with self.assertRaises(AuditValidationError):
            model.fit(x, np.ones(6))

    def test_mismatched_target_length_raises_validation_error(self) -> None:
        model = NewtonBoostedForecaster(self.cfg.forecaster)
        with self.assertRaises(AuditValidationError):
            model.fit(np.ones((6, 2)), np.ones(5))

    def test_xgboost_adapter_validates_inputs_before_importing_optional_dependency(self) -> None:
        """Pins CI Trap 1: validation must run before importing optional xgboost."""
        real_import = builtins.__import__

        def refuse_xgboost(name: str, *args, **kwargs):
            if name.startswith("xgboost"):
                raise ModuleNotFoundError("No module named 'xgboost'")
            return real_import(name, *args, **kwargs)

        adapter = XGBoostAdapter(self.cfg.forecaster, seed=42)
        builtins.__import__ = refuse_xgboost  # type: ignore[assignment]
        try:
            with self.assertRaises(AuditValidationError):
                adapter.fit(np.ones((4, 2)), np.ones(3))
            with self.assertRaises(AuditValidationError):
                adapter.predict(np.ones((4, 2)))
        finally:
            builtins.__import__ = real_import

    def test_feature_frame_rejects_unknown_target_column(self) -> None:
        ds = generate_ledger(self.cfg)
        with self.assertRaises(AuditValidationError):
            build_feature_frame(ds.events, "nonexistent_target", self.cfg.ledger.categories)

    def test_fit_and_predict_horizon_produces_finite_train_and_test_arrays(self) -> None:
        ds = generate_ledger(self.cfg)
        rec, _ = reconstruct_ledger_via_sql(ds, self.cfg)
        tr_p, te_p, _ = fit_and_predict_horizon(rec, "units_sold", self.cfg)
        self.assertEqual(len(tr_p), self.cfg.ledger.num_skus * self.cfg.ledger.train_days)
        self.assertEqual(len(te_p), self.cfg.ledger.num_skus * self.cfg.ledger.test_days)
        self.assertTrue(np.all(np.isfinite(tr_p)))
        self.assertTrue(np.all(np.isfinite(te_p)))


if __name__ == "__main__":
    unittest.main()
