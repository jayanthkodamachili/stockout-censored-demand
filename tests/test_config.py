"""Property tests for YAML policy loading and boundary validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from stockout_censored_demand.config import (
    AuditValidationError,
    load_policy,
    parse_policy_dict,
)

DEFAULT_POLICY = Path(__file__).resolve().parents[1] / "config" / "default_policy.yaml"


def _valid_raw_policy() -> dict:
    return {
        "seed": 42,
        "ledger": {
            "num_skus": 12,
            "num_days": 60,
            "train_days": 40,
            "test_days": 20,
            "start_date": "2024-01-01",
            "categories": ["Beverages", "Snacks"],
        },
        "imputation": {
            "min_uncensored_window": 7,
            "rolling_window_days": 14,
            "include_partial_stockouts": True,
            "max_imputation_multiplier": 2.5,
        },
        "forecaster": {
            "n_estimators": 8,
            "max_depth": 2,
            "learning_rate": 0.15,
            "reg_lambda": 1.0,
            "min_child_weight": 2.0,
            "subsample_bins": 8,
        },
        "replenishment": {
            "review_period_days": 7,
            "lead_time_mean_days": 4.0,
            "lead_time_std_days": 1.0,
            "service_level_z": {"A": 1.96, "B": 1.645, "C": 1.28},
        },
        "costs": {
            "annual_holding_rate": 0.24,
            "stockout_penalty_multiplier": 1.35,
        },
        "abc_xyz": {
            "abc_a_cutoff": 0.70,
            "abc_b_cutoff": 0.90,
            "xyz_x_cv_max": 0.50,
            "xyz_y_cv_max": 1.00,
        },
    }


class TestConfigValidation(unittest.TestCase):
    def test_default_policy_loads_with_expected_dimensions(self) -> None:
        cfg = load_policy(DEFAULT_POLICY)
        self.assertEqual(cfg.ledger.num_skus, 200)
        self.assertEqual(cfg.ledger.num_days, 600)
        self.assertEqual(cfg.ledger.train_days + cfg.ledger.test_days, 600)

    def test_missing_policy_file_raises_validation_error(self) -> None:
        with self.assertRaises(AuditValidationError):
            load_policy("/nonexistent/policy.yaml")

    def test_non_mapping_root_raises_validation_error(self) -> None:
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(["not", "a", "dict"])  # type: ignore[arg-type]

    def test_missing_required_section_raises_validation_error(self) -> None:
        raw = _valid_raw_policy()
        del raw["costs"]
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_mismatched_train_plus_test_days_is_rejected(self) -> None:
        raw = _valid_raw_policy()
        raw["ledger"]["test_days"] = 25
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_empty_categories_list_is_rejected(self) -> None:
        raw = _valid_raw_policy()
        raw["ledger"]["categories"] = []
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_min_uncensored_window_larger_than_rolling_window_is_rejected(self) -> None:
        raw = _valid_raw_policy()
        raw["imputation"]["min_uncensored_window"] = 20
        raw["imputation"]["rolling_window_days"] = 14
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_imputation_multiplier_below_one_is_rejected(self) -> None:
        raw = _valid_raw_policy()
        raw["imputation"]["max_imputation_multiplier"] = 0.8
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_learning_rate_outside_unit_interval_is_rejected(self) -> None:
        raw = _valid_raw_policy()
        raw["forecaster"]["learning_rate"] = 1.5
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_negative_reg_lambda_is_rejected(self) -> None:
        raw = _valid_raw_policy()
        raw["forecaster"]["reg_lambda"] = -0.1
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_subsample_bins_below_two_is_rejected(self) -> None:
        raw = _valid_raw_policy()
        raw["forecaster"]["subsample_bins"] = 1
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_negative_lead_time_std_is_rejected(self) -> None:
        raw = _valid_raw_policy()
        raw["replenishment"]["lead_time_std_days"] = -0.5
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_missing_service_level_tier_is_rejected(self) -> None:
        raw = _valid_raw_policy()
        del raw["replenishment"]["service_level_z"]["B"]
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_non_monotonic_abc_cutoffs_are_rejected(self) -> None:
        raw = _valid_raw_policy()
        raw["abc_xyz"]["abc_a_cutoff"] = 0.92
        raw["abc_xyz"]["abc_b_cutoff"] = 0.85
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_non_monotonic_xyz_cv_thresholds_are_rejected(self) -> None:
        raw = _valid_raw_policy()
        raw["abc_xyz"]["xyz_x_cv_max"] = 1.2
        raw["abc_xyz"]["xyz_y_cv_max"] = 0.9
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_non_positive_holding_rate_is_rejected(self) -> None:
        raw = _valid_raw_policy()
        raw["costs"]["annual_holding_rate"] = 0.0
        with self.assertRaises(AuditValidationError):
            parse_policy_dict(raw)

    def test_load_policy_from_temporary_yaml_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "custom.yaml"
            import yaml

            p.write_text(yaml.safe_dump(_valid_raw_policy()), encoding="utf-8")
            cfg = load_policy(p)
            self.assertEqual(cfg.seed, 42)


if __name__ == "__main__":
    unittest.main()
