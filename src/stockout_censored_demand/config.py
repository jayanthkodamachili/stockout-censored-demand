"""Policy configuration loader and boundary validator.

Exists so every operational threshold, service-level z-score, cost rate, and
model hyperparameter is read from YAML rather than hardcoded in algorithms.
Invalid configurations fail immediately at load time with explicit messages.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class AuditValidationError(ValueError):
    """Raised when configuration, ledger data, or model inputs violate invariants."""


@dataclass(frozen=True)
class LedgerConfig:
    num_skus: int
    num_days: int
    train_days: int
    test_days: int
    start_date: str
    categories: tuple[str, ...]


@dataclass(frozen=True)
class ImputationConfig:
    min_uncensored_window: int
    rolling_window_days: int
    include_partial_stockouts: bool
    max_imputation_multiplier: float


@dataclass(frozen=True)
class ForecasterConfig:
    n_estimators: int
    max_depth: int
    learning_rate: float
    reg_lambda: float
    min_child_weight: float
    subsample_bins: int


@dataclass(frozen=True)
class ReplenishmentConfig:
    review_period_days: int
    lead_time_mean_days: float
    lead_time_std_days: float
    service_level_z: dict[str, float]


@dataclass(frozen=True)
class CostConfig:
    annual_holding_rate: float
    stockout_penalty_multiplier: float


@dataclass(frozen=True)
class AbcXyzConfig:
    abc_a_cutoff: float
    abc_b_cutoff: float
    xyz_x_cv_max: float
    xyz_y_cv_max: float


@dataclass(frozen=True)
class AuditConfig:
    seed: int
    ledger: LedgerConfig
    imputation: ImputationConfig
    forecaster: ForecasterConfig
    replenishment: ReplenishmentConfig
    costs: CostConfig
    abc_xyz: AbcXyzConfig


def _require_positive(name: str, value: float) -> None:
    if value <= 0:
        raise AuditValidationError(f"{name} must be strictly positive, got {value}")


def parse_policy_dict(raw: dict[str, Any]) -> AuditConfig:
    """Validate a raw policy dictionary and build an immutable AuditConfig."""
    if not isinstance(raw, dict):
        raise AuditValidationError("Policy root must be a YAML mapping")

    required_sections = (
        "seed",
        "ledger",
        "imputation",
        "forecaster",
        "replenishment",
        "costs",
        "abc_xyz",
    )
    for section in required_sections:
        if section not in raw:
            raise AuditValidationError(f"Missing required policy section: '{section}'")

    led = raw["ledger"]
    num_skus = int(led["num_skus"])
    num_days = int(led["num_days"])
    train_days = int(led["train_days"])
    test_days = int(led["test_days"])
    _require_positive("ledger.num_skus", num_skus)
    _require_positive("ledger.num_days", num_days)
    _require_positive("ledger.train_days", train_days)
    _require_positive("ledger.test_days", test_days)
    if train_days + test_days != num_days:
        raise AuditValidationError(
            f"ledger.train_days ({train_days}) + ledger.test_days ({test_days}) "
            f"must equal ledger.num_days ({num_days})"
        )
    categories = tuple(str(c) for c in led["categories"])
    if not categories:
        raise AuditValidationError("ledger.categories must be non-empty")

    imp = raw["imputation"]
    min_unc = int(imp["min_uncensored_window"])
    roll_win = int(imp["rolling_window_days"])
    max_mult = float(imp["max_imputation_multiplier"])
    _require_positive("imputation.min_uncensored_window", min_unc)
    _require_positive("imputation.rolling_window_days", roll_win)
    if min_unc > roll_win:
        raise AuditValidationError(
            "imputation.min_uncensored_window cannot exceed imputation.rolling_window_days"
        )
    if max_mult < 1.0:
        raise AuditValidationError("imputation.max_imputation_multiplier must be >= 1.0")

    fc = raw["forecaster"]
    n_est = int(fc["n_estimators"])
    max_d = int(fc["max_depth"])
    lr = float(fc["learning_rate"])
    reg_lam = float(fc["reg_lambda"])
    min_cw = float(fc["min_child_weight"])
    bins = int(fc["subsample_bins"])
    _require_positive("forecaster.n_estimators", n_est)
    _require_positive("forecaster.max_depth", max_d)
    if not (0.0 < lr <= 1.0):
        raise AuditValidationError(f"forecaster.learning_rate must be in (0, 1], got {lr}")
    if reg_lam < 0.0:
        raise AuditValidationError(f"forecaster.reg_lambda must be >= 0, got {reg_lam}")
    _require_positive("forecaster.min_child_weight", min_cw)
    if bins < 2:
        raise AuditValidationError(f"forecaster.subsample_bins must be >= 2, got {bins}")

    rep = raw["replenishment"]
    rev_period = int(rep["review_period_days"])
    lt_mean = float(rep["lead_time_mean_days"])
    lt_std = float(rep["lead_time_std_days"])
    _require_positive("replenishment.review_period_days", rev_period)
    _require_positive("replenishment.lead_time_mean_days", lt_mean)
    if lt_std < 0.0:
        raise AuditValidationError("replenishment.lead_time_std_days must be >= 0")
    z_map = {str(k): float(v) for k, v in rep["service_level_z"].items()}
    for tier in ("A", "B", "C"):
        if tier not in z_map or z_map[tier] <= 0.0:
            raise AuditValidationError(
            f"replenishment.service_level_z must define positive '{tier}'"
        )

    cost = raw["costs"]
    hold_rate = float(cost["annual_holding_rate"])
    pen_mult = float(cost["stockout_penalty_multiplier"])
    _require_positive("costs.annual_holding_rate", hold_rate)
    _require_positive("costs.stockout_penalty_multiplier", pen_mult)

    abc = raw["abc_xyz"]
    a_cut = float(abc["abc_a_cutoff"])
    b_cut = float(abc["abc_b_cutoff"])
    x_max = float(abc["xyz_x_cv_max"])
    y_max = float(abc["xyz_y_cv_max"])
    if not (0.0 < a_cut < b_cut < 1.0):
        raise AuditValidationError(
            "abc_xyz cutoffs must satisfy 0 < abc_a_cutoff < abc_b_cutoff < 1"
        )
    if not (0.0 < x_max < y_max):
        raise AuditValidationError(
            "abc_xyz CV thresholds must satisfy 0 < xyz_x_cv_max < xyz_y_cv_max"
        )

    return AuditConfig(
        seed=int(raw["seed"]),
        ledger=LedgerConfig(
            num_skus=num_skus,
            num_days=num_days,
            train_days=train_days,
            test_days=test_days,
            start_date=str(led["start_date"]),
            categories=categories,
        ),
        imputation=ImputationConfig(
            min_uncensored_window=min_unc,
            rolling_window_days=roll_win,
            include_partial_stockouts=bool(imp["include_partial_stockouts"]),
            max_imputation_multiplier=max_mult,
        ),
        forecaster=ForecasterConfig(
            n_estimators=n_est,
            max_depth=max_d,
            learning_rate=lr,
            reg_lambda=reg_lam,
            min_child_weight=min_cw,
            subsample_bins=bins,
        ),
        replenishment=ReplenishmentConfig(
            review_period_days=rev_period,
            lead_time_mean_days=lt_mean,
            lead_time_std_days=lt_std,
            service_level_z=z_map,
        ),
        costs=CostConfig(
            annual_holding_rate=hold_rate,
            stockout_penalty_multiplier=pen_mult,
        ),
        abc_xyz=AbcXyzConfig(
            abc_a_cutoff=a_cut,
            abc_b_cutoff=b_cut,
            xyz_x_cv_max=x_max,
            xyz_y_cv_max=y_max,
        ),
    )


def load_policy(path: str | Path) -> AuditConfig:
    """Load and validate an AuditConfig from a YAML policy file."""
    policy_path = Path(path)
    if not policy_path.exists():
        raise AuditValidationError(f"Policy file not found: {policy_path}")
    with policy_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return parse_policy_dict(raw)
