"""Property tests for deterministic ledger generation and SQL reconstruction."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from stockout_censored_demand.config import AuditValidationError, parse_policy_dict
from stockout_censored_demand.ledger import COHORT_SPECS, LedgerDataset, generate_ledger
from stockout_censored_demand.sql_store import reconstruct_ledger_via_sql
from tests.test_config import _valid_raw_policy


class TestLedgerAndSqlReconstruction(unittest.TestCase):
    def setUp(self) -> None:
        raw = _valid_raw_policy()
        raw["ledger"]["num_skus"] = 24
        raw["ledger"]["num_days"] = 90
        raw["ledger"]["train_days"] = 60
        raw["ledger"]["test_days"] = 30
        self.cfg = parse_policy_dict(raw)

    def test_ledger_generation_is_bit_for_bit_deterministic(self) -> None:
        ds1 = generate_ledger(self.cfg, stockout_pressure=1.0)
        ds2 = generate_ledger(self.cfg, stockout_pressure=1.0)
        pd.testing.assert_frame_equal(ds1.skus, ds2.skus)
        pd.testing.assert_frame_equal(ds1.events, ds2.events)

    def test_negative_stockout_pressure_is_rejected(self) -> None:
        with self.assertRaises(AuditValidationError):
            generate_ledger(self.cfg, stockout_pressure=-0.1)

    def test_all_six_retail_cohorts_are_populated(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.0)
        expected = {name for name, _ in COHORT_SPECS}
        self.assertEqual(set(ds.skus["cohort"].unique()), expected)

    def test_observed_sales_never_exceed_true_latent_demand_or_available_stock(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.2)
        ev = ds.events
        available = ev["opening_stock"] + ev["receipts_units"]
        self.assertTrue((ev["units_sold"] <= ev["true_latent_demand"]).all())
        self.assertTrue((ev["units_sold"] <= available).all())

    def test_unit_price_strictly_exceeds_unit_cost_for_every_sku(self) -> None:
        ds = generate_ledger(self.cfg)
        self.assertTrue((ds.skus["unit_price"] > ds.skus["unit_cost"]).all())

    def test_sql_window_reconstruction_matches_simulated_closing_stock_exactly(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.2)
        rec, _ = reconstruct_ledger_via_sql(ds, self.cfg)
        self.assertEqual(len(rec), len(ds.events))
        self.assertTrue((rec["reconstructed_closing_stock"] == rec["closing_stock"]).all())

    def test_sql_separates_full_and_partial_stockouts_mutually_exclusively(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.4)
        rec, _ = reconstruct_ledger_via_sql(ds, self.cfg)
        overlap = (rec["is_full_stockout"] == 1) & (rec["is_partial_stockout"] == 1)
        self.assertFalse(overlap.any())
        union = rec["is_full_stockout"] + rec["is_partial_stockout"]
        self.assertTrue((union == rec["is_right_censored"]).all())

    def test_genuine_zero_demand_days_with_stock_are_never_flagged_censored(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.0)
        rec, _ = reconstruct_ledger_via_sql(ds, self.cfg)
        true_zero_in_stock = (rec["units_sold"] == 0) & (rec["reconstructed_closing_stock"] > 0)
        self.assertTrue(true_zero_in_stock.any())
        self.assertEqual(int(rec.loc[true_zero_in_stock, "is_right_censored"].sum()), 0)

    def test_sql_abc_xyz_classification_covers_every_sku_with_valid_tiers(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.0)
        _, abc_xyz = reconstruct_ledger_via_sql(ds, self.cfg)
        self.assertEqual(len(abc_xyz), self.cfg.ledger.num_skus)
        self.assertTrue(set(abc_xyz["abc_tier"]).issubset({"A", "B", "C"}))
        self.assertTrue(set(abc_xyz["xyz_tier"]).issubset({"X", "Y", "Z"}))

    def test_abc_xyz_uses_training_horizon_only_to_prevent_test_leakage(self) -> None:
        ds = generate_ledger(self.cfg, stockout_pressure=1.0)
        _, abc1 = reconstruct_ledger_via_sql(ds, self.cfg)
        mutated = ds.events.copy()
        test_mask = mutated["day_index"] >= self.cfg.ledger.train_days
        mutated.loc[test_mask, "units_sold"] = 0
        _, abc2 = reconstruct_ledger_via_sql(LedgerDataset(ds.skus, mutated), self.cfg)
        pd.testing.assert_frame_equal(abc1, abc2)

    def test_empty_dataset_raises_validation_error_in_sql_layer(self) -> None:
        empty = LedgerDataset(skus=pd.DataFrame(), events=pd.DataFrame())
        with self.assertRaises(AuditValidationError):
            reconstruct_ledger_via_sql(empty, self.cfg)

    def test_higher_stockout_pressure_monotonically_increases_censored_days(self) -> None:
        low_ds = generate_ledger(self.cfg, stockout_pressure=0.0)
        high_ds = generate_ledger(self.cfg, stockout_pressure=1.5)
        low_rec, _ = reconstruct_ledger_via_sql(low_ds, self.cfg)
        high_rec, _ = reconstruct_ledger_via_sql(high_ds, self.cfg)
        self.assertGreater(
            int(high_rec["is_right_censored"].sum()),
            int(low_rec["is_right_censored"].sum()),
        )

    def test_cumulative_revenue_share_in_abc_query_reaches_one(self) -> None:
        ds = generate_ledger(self.cfg)
        _, abc_xyz = reconstruct_ledger_via_sql(ds, self.cfg)
        self.assertTrue(np.isclose(float(abc_xyz["cumulative_rev_share"].iloc[-1]), 1.0, atol=1e-3))


if __name__ == "__main__":
    unittest.main()
