"""Property tests for SQL constraints, awkward retail cohorts, and boundary regimes."""

from __future__ import annotations

import io
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import yaml

from stockout_censored_demand.cli import EXIT_NO_IMPROVEMENT, main
from stockout_censored_demand.config import AuditValidationError, parse_policy_dict
from stockout_censored_demand.forecaster import NewtonBoostedForecaster, XGBoostAdapter
from stockout_censored_demand.imputation import truncated_normal_expectation
from stockout_censored_demand.ledger import generate_ledger
from stockout_censored_demand.replenishment import compute_dynamic_safety_stock
from stockout_censored_demand.sql_store import _connect_with_math, _read_sql
from tests.test_config import _valid_raw_policy


class TestInvariantsAndEdges(unittest.TestCase):
    def setUp(self) -> None:
        raw = _valid_raw_policy()
        raw["ledger"]["num_skus"] = 30
        raw["ledger"]["num_days"] = 365
        raw["ledger"]["train_days"] = 250
        raw["ledger"]["test_days"] = 115
        self.cfg = parse_policy_dict(raw)

    def test_sql_schema_rejects_unit_price_below_unit_cost(self) -> None:
        conn = _connect_with_math(":memory:")
        try:
            conn.executescript(_read_sql("schema.sql"))
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO skus VALUES ('SKU-BAD', 'Snacks', 'steady', 10.0, 9.0, 20, 5.0)"
                )
        finally:
            conn.close()

    def test_sql_schema_enforces_foreign_key_on_pos_events(self) -> None:
        conn = _connect_with_math(":memory:")
        try:
            conn.executescript(_read_sql("schema.sql"))
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO daily_pos_events VALUES "
                    "('MISSING-SKU', 0, '2024-01-01', 0, 0, 0, 1, 10, 9, 1)"
                )
        finally:
            conn.close()

    def test_sql_schema_rejects_negative_units_sold(self) -> None:
        conn = _connect_with_math(":memory:")
        try:
            conn.executescript(_read_sql("schema.sql"))
            conn.execute(
                "INSERT INTO skus VALUES ('SKU-1', 'Snacks', 'steady', 5.0, 10.0, 20, 5.0)"
            )
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO daily_pos_events VALUES "
                    "('SKU-1', 0, '2024-01-01', 0, 0, 0, -1, 10, 11, 0)"
                )
        finally:
            conn.close()

    def test_missing_sql_file_raises_validation_error(self) -> None:
        with self.assertRaises(AuditValidationError):
            _read_sql("does_not_exist.sql")

    def test_genuine_intermittent_cohort_has_majority_zero_demand_days_in_stock(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.0)
        interm_skus = set(ds.skus.loc[ds.skus["cohort"] == "genuine_intermittent_c_tier", "sku_id"])
        sub = ds.events.loc[ds.events["sku_id"].isin(interm_skus)]
        zero_in_stock_rate = float(((sub["units_sold"] == 0) & (sub["closing_stock"] > 0)).mean())
        self.assertGreater(zero_in_stock_rate, 0.50)

    def test_seasonal_clearance_cohort_drops_demand_during_off_season_window(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.0)
        clr_skus = set(ds.skus.loc[ds.skus["cohort"] == "seasonal_clearance_zero", "sku_id"])
        sub = ds.events.loc[ds.events["sku_id"].isin(clr_skus)]
        off_season = sub.loc[(sub["day_index"] >= 210) & (sub["day_index"] <= 285)]
        in_season = sub.loc[sub["day_index"] < 180]
        self.assertLess(
            float(off_season["true_latent_demand"].mean()),
            float(in_season["true_latent_demand"].mean()) * 0.10,
        )

    def test_promo_spike_cohort_exhibits_higher_mean_latent_demand_on_promo_days(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.0)
        promo_skus = set(ds.skus.loc[ds.skus["cohort"] == "promo_spike_stockout", "sku_id"])
        sub = ds.events.loc[ds.events["sku_id"].isin(promo_skus)]
        promo_mean = float(sub.loc[sub["is_promo"] == 1, "true_latent_demand"].mean())
        non_promo_mean = float(sub.loc[sub["is_promo"] == 0, "true_latent_demand"].mean())
        self.assertGreater(promo_mean, non_promo_mean * 1.30)

    def test_forecaster_handles_constant_feature_column_without_error(self) -> None:
        x = np.column_stack([np.ones(40), np.linspace(0.0, 10.0, 40)])
        y = 2.0 * x[:, 1] + 1.0
        model = NewtonBoostedForecaster(self.cfg.forecaster).fit(x, y)
        preds = model.predict(x[:1])
        self.assertEqual(preds.shape, (1,))
        self.assertTrue(np.isfinite(preds[0]))

    def test_forecaster_rejects_empty_feature_matrix(self) -> None:
        model = NewtonBoostedForecaster(self.cfg.forecaster)
        with self.assertRaises(AuditValidationError):
            model.fit(np.empty((0, 3)), np.empty((0,)))

    def test_forecaster_rejects_infinite_target_values(self) -> None:
        model = NewtonBoostedForecaster(self.cfg.forecaster)
        with self.assertRaises(AuditValidationError):
            model.fit(np.ones((4, 2)), np.array([1.0, 2.0, np.inf, 4.0]))

    def test_forecaster_falls_back_to_leaf_when_sample_below_min_child_weight(self) -> None:
        x = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
        y = np.array([5.0, 6.0, 7.0])
        model = NewtonBoostedForecaster(self.cfg.forecaster).fit(x, y)
        self.assertTrue(model.trees_[0].is_leaf)

    def test_xgboost_adapter_rejects_nan_features_before_import(self) -> None:
        adapter = XGBoostAdapter(self.cfg.forecaster, seed=1)
        x = np.ones((5, 2))
        x[0, 0] = np.nan
        with self.assertRaises(AuditValidationError):
            adapter.fit(x, np.ones(5))

    def test_safety_stock_with_zero_lead_time_std_reduces_to_demand_variance_term(self) -> None:
        ss = compute_dynamic_safety_stock(15.0, 3.0, 4.0, 0.0, 2.0)
        self.assertAlmostEqual(ss, 2.0 * np.sqrt(4.0) * 3.0, places=6)

    def test_truncated_normal_expectation_with_zero_sigma_returns_max_of_mu_and_bound(self) -> None:
        est = truncated_normal_expectation(
            np.array([5.0, 15.0]), np.array([10.0, 10.0]), np.array([0.0, 0.0])
        )
        self.assertAlmostEqual(float(est[0]), 10.0, places=3)
        self.assertAlmostEqual(float(est[1]), 15.0, places=3)

    def test_truncated_normal_expectation_increases_monotonically_with_lower_bound(self) -> None:
        bounds = np.array([0.0, 5.0, 10.0, 15.0, 25.0])
        est = truncated_normal_expectation(bounds, np.full(5, 10.0), np.full(5, 4.0))
        self.assertTrue(np.all(np.diff(est) > 0.0))

    def test_config_rejects_negative_stockout_penalty_multiplier(self) -> None:
        raw = _valid_raw_policy()
        raw["costs"]["stockout_penalty_multiplier"] = -0.5
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_config_rejects_zero_review_period(self) -> None:
        raw = _valid_raw_policy()
        raw["replenishment"]["review_period_days"] = 0
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_config_rejects_zero_n_estimators(self) -> None:
        raw = _valid_raw_policy()
        raw["forecaster"]["n_estimators"] = 0
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_config_rejects_zero_max_depth(self) -> None:
        raw = _valid_raw_policy()
        raw["forecaster"]["max_depth"] = 0
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_cli_returns_exit_code_2_when_zero_stockouts_make_imputation_lose_or_tie(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = _valid_raw_policy()
            raw["ledger"]["num_skus"] = 18
            raw["ledger"]["num_days"] = 90
            raw["ledger"]["train_days"] = 60
            raw["ledger"]["test_days"] = 30
            policy = Path(tmp) / "zero_pressure.yaml"
            policy.write_text(yaml.safe_dump(raw), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["compare", "--policy", str(policy), "--stockout-pressure", "0.0"])
            self.assertEqual(code, EXIT_NO_IMPROVEMENT)


if __name__ == "__main__":
    unittest.main()
