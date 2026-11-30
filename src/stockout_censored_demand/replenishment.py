"""Closed-loop periodic-review replenishment simulator and cost evaluator.

Exists because static holdout RMSE on observed POS sales hides the stockout
death spiral. This module translates daily demand forecasts into dynamic safety
stock, reorder-up-to quantities, simulated warehouse on-hand trajectories, and
asymmetric holding plus lost-margin stockout dollar totals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stockout_censored_demand.config import AuditConfig, AuditValidationError


@dataclass(frozen=True)
class EvaluationSummary:
    strategy: str
    observed_rmse: float
    latent_rmse: float
    observed_bias: float
    latent_bias: float
    stockout_day_rate_pct: float
    unit_fill_rate_pct: float
    holding_cost_usd: float
    stockout_cost_usd: float
    total_cost_usd: float
    lost_units: int
    total_latent_units: int
    per_sku: pd.DataFrame


def compute_dynamic_safety_stock(
    forecast_mean: float,
    forecast_error_std: float,
    lead_time_mean: float,
    lead_time_std: float,
    service_z: float,
) -> float:
    """Compute safety stock accounting for both demand error and lead-time variance.

    Formula: SS = z * sqrt(L * sigma_d^2 + mu_d^2 * sigma_L^2)
    """
    if lead_time_mean <= 0.0:
        raise AuditValidationError("lead_time_mean must be strictly positive")
    if service_z <= 0.0:
        raise AuditValidationError("service_z must be strictly positive")
    variance = (
        lead_time_mean * (max(forecast_error_std, 0.0) ** 2)
        + (max(forecast_mean, 0.0) ** 2) * (max(lead_time_std, 0.0) ** 2)
    )
    return float(service_z * np.sqrt(max(variance, 0.0)))


def evaluate_replenishment_policy(
    strategy_name: str,
    sorted_events: pd.DataFrame,
    skus_df: pd.DataFrame,
    abc_xyz_df: pd.DataFrame,
    train_preds: np.ndarray,
    test_preds: np.ndarray,
    config: AuditConfig,
) -> EvaluationSummary:
    """Simulate closed-loop (R, S) replenishment on the test horizon for a forecast."""
    train_days = config.ledger.train_days
    train_df = sorted_events.loc[sorted_events["day_index"] < train_days].copy()
    test_df = sorted_events.loc[sorted_events["day_index"] >= train_days].copy()
    if len(train_df) != len(train_preds) or len(test_df) != len(test_preds):
        raise AuditValidationError("Prediction array lengths do not match train/test row counts")

    train_df["pred"] = train_preds
    test_df["pred"] = test_preds

    # Forecast accuracy on deceptive observed POS sales vs. true latent demand
    obs_err = test_df["pred"].to_numpy() - test_df["units_sold"].to_numpy(dtype=np.float64)
    lat_err = (
        test_df["pred"].to_numpy() - test_df["true_latent_demand"].to_numpy(dtype=np.float64)
    )
    observed_rmse = float(np.sqrt(np.mean(obs_err * obs_err)))
    latent_rmse = float(np.sqrt(np.mean(lat_err * lat_err)))
    observed_bias = float(np.mean(obs_err))
    latent_bias = float(np.mean(lat_err))

    # Residual std per SKU on training horizon drives dynamic safety stock
    train_df["residual"] = train_df["pred"] - train_df["units_sold"]
    sku_res_std = train_df.groupby("sku_id")["residual"].std().fillna(1.0).to_dict()

    sku_meta = skus_df.merge(
        abc_xyz_df[["sku_id", "abc_tier", "xyz_tier"]], on="sku_id", how="left"
    ).set_index("sku_id")

    rng = np.random.default_rng(config.seed + 999)
    daily_hold_rate = config.costs.annual_holding_rate / 365.0
    penalty_mult = config.costs.stockout_penalty_multiplier
    review_period = config.replenishment.review_period_days
    lt_mean = config.replenishment.lead_time_mean_days
    lt_std = config.replenishment.lead_time_std_days
    z_map = config.replenishment.service_level_z

    sku_results: list[dict[str, object]] = []
    total_holding = 0.0
    total_stockout_cost = 0.0
    total_lost_units = 0
    total_latent_units = 0
    total_stockout_days = 0
    total_test_sku_days = 0

    for sku_id, grp in test_df.groupby("sku_id", sort=True):
        meta = sku_meta.loc[sku_id]
        unit_cost = float(meta["unit_cost"])
        unit_margin = float(meta["unit_price"]) - unit_cost
        abc_tier = str(meta["abc_tier"]) if pd.notna(meta["abc_tier"]) else "C"
        xyz_tier = str(meta["xyz_tier"]) if pd.notna(meta["xyz_tier"]) else "Z"
        cohort = str(meta["cohort"])
        z_val = z_map.get(abc_tier, z_map["C"])

        preds_arr = grp["pred"].to_numpy(dtype=np.float64)
        latent_arr = grp["true_latent_demand"].to_numpy(dtype=np.int64)
        err_std = float(sku_res_std.get(sku_id, 1.0))

        # Start test horizon with balanced initial stock (mean forecast * (L + R/2))
        init_mu = float(np.mean(preds_arr[: min(14, len(preds_arr))]))
        init_ss = compute_dynamic_safety_stock(init_mu, err_std, lt_mean, lt_std, z_val)
        on_hand = int(round(init_mu * (lt_mean + review_period * 0.5) + init_ss))
        pipeline: dict[int, int] = {}

        sku_hold = 0.0
        sku_so_cost = 0.0
        sku_lost = 0
        sku_latent = 0
        sku_so_days = 0

        n_t = len(latent_arr)
        for t in range(n_t):
            on_hand += pipeline.pop(t, 0)
            demand = int(latent_arr[t])
            sku_latent += demand
            if demand > on_hand:
                lost = demand - on_hand
                sku_lost += lost
                sku_so_days += 1
                sku_so_cost += lost * unit_margin * penalty_mult
                on_hand = 0
            else:
                on_hand -= demand

            sku_hold += on_hand * unit_cost * daily_hold_rate

            if t % review_period == 0:
                horizon_end = min(n_t, t + review_period + int(round(lt_mean)))
                f_window = preds_arr[t:horizon_end]
                f_mu = float(np.mean(f_window)) if len(f_window) > 0 else init_mu
                ss = compute_dynamic_safety_stock(f_mu, err_std, lt_mean, lt_std, z_val)
                order_up_to = int(round(f_mu * (lt_mean + review_period) + ss))
                in_transit = sum(pipeline.values())
                order_qty = max(0, order_up_to - (on_hand + in_transit))
                if order_qty > 0:
                    lt_draw = int(round(rng.normal(lt_mean, lt_std)))
                    lt_clamped = max(2, min(14, lt_draw))
                    arr = t + lt_clamped
                    if arr < n_t:
                        pipeline[arr] = pipeline.get(arr, 0) + order_qty

        total_holding += sku_hold
        total_stockout_cost += sku_so_cost
        total_lost_units += sku_lost
        total_latent_units += sku_latent
        total_stockout_days += sku_so_days
        total_test_sku_days += n_t

        sku_results.append(
            {
                "sku_id": sku_id,
                "cohort": cohort,
                "abc_tier": abc_tier,
                "xyz_tier": xyz_tier,
                "abc_xyz": f"{abc_tier}-{xyz_tier}",
                "holding_cost_usd": round(sku_hold, 2),
                "stockout_cost_usd": round(sku_so_cost, 2),
                "total_cost_usd": round(sku_hold + sku_so_cost, 2),
                "lost_units": sku_lost,
                "latent_units": sku_latent,
                "stockout_days": sku_so_days,
                "test_days": n_t,
            }
        )

    stockout_day_rate = (
        100.0 * total_stockout_days / total_test_sku_days if total_test_sku_days > 0 else 0.0
    )
    fill_rate = (
        100.0 * (1.0 - total_lost_units / total_latent_units) if total_latent_units > 0 else 100.0
    )

    return EvaluationSummary(
        strategy=strategy_name,
        observed_rmse=round(observed_rmse, 4),
        latent_rmse=round(latent_rmse, 4),
        observed_bias=round(observed_bias, 4),
        latent_bias=round(latent_bias, 4),
        stockout_day_rate_pct=round(stockout_day_rate, 2),
        unit_fill_rate_pct=round(fill_rate, 2),
        holding_cost_usd=round(total_holding, 2),
        stockout_cost_usd=round(total_stockout_cost, 2),
        total_cost_usd=round(total_holding + total_stockout_cost, 2),
        lost_units=total_lost_units,
        total_latent_units=total_latent_units,
        per_sku=pd.DataFrame(sku_results),
    )
