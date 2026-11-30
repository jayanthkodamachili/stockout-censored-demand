"""Right-censored demand imputation via truncated-normal conditional expectation.

Exists to recover latent demand on full and partial stockout days identified by
SQL on-hand reconstruction without corrupting genuine zero-demand days where
positive inventory sat unsold on the shelf.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from stockout_censored_demand.config import AuditConfig, AuditValidationError

REQUIRED_COLUMNS = (
    "sku_id",
    "day_index",
    "day_of_week",
    "is_promo",
    "units_sold",
    "is_full_stockout",
    "is_partial_stockout",
    "is_right_censored",
)


def truncated_normal_expectation(
    lower_bound: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Compute E[X | X >= lower_bound] for X ~ Normal(mu, sigma^2) safely.

    Uses the inverse Mills ratio phi(z) / (1 - Phi(z)) with asymptotic expansion
    for large z (> 6.0) where 1 - Phi(z) underflows in IEEE 754 float64.
    """
    safe_sigma = np.maximum(sigma, 1e-6)
    z = (lower_bound - mu) / safe_sigma
    mills = np.empty_like(z, dtype=np.float64)

    high = z > 6.0
    # Asymptotic Mills ratio for large z: phi(z) / (1 - Phi(z)) ~ z + 1/z
    mills[high] = z[high] + 1.0 / np.maximum(z[high], 1.0)

    normal_mask = ~high
    survival = np.maximum(norm.sf(z[normal_mask]), 1e-15)
    mills[normal_mask] = norm.pdf(z[normal_mask]) / survival

    expected = mu + safe_sigma * mills
    return np.maximum(expected, lower_bound)


def impute_censored_demand(
    reconstructed_events: pd.DataFrame,
    config: AuditConfig,
    include_partial_stockouts: bool | None = None,
) -> pd.DataFrame:
    """Reconstruct uncensored training demand while leaving true zeros intact.

    Only rows flagged as stockouts (full stockouts, plus partial stockouts when
    include_partial_stockouts is True) are imputed. Genuine zero-demand days
    with closing_stock > 0 remain exactly 0.0.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in reconstructed_events.columns]
    if missing:
        raise AuditValidationError(f"Missing required columns for imputation: {missing}")

    use_partial = (
        config.imputation.include_partial_stockouts
        if include_partial_stockouts is None
        else bool(include_partial_stockouts)
    )
    train_days = config.ledger.train_days
    min_unc = config.imputation.min_uncensored_window
    window = config.imputation.rolling_window_days
    max_mult = config.imputation.max_imputation_multiplier

    df = reconstructed_events.sort_values(["sku_id", "day_index"]).copy()
    if use_partial:
        censor_flag = df["is_right_censored"].to_numpy(dtype=np.int64) == 1
    else:
        censor_flag = df["is_full_stockout"].to_numpy(dtype=np.int64) == 1

    train_mask = df["day_index"].to_numpy(dtype=np.int64) < train_days
    uncensored_train = train_mask & (~censor_flag)

    # Estimate day-of-week and promo multipliers strictly from uncensored training rows
    unc_df = df.loc[uncensored_train]
    if unc_df.empty:
        raise AuditValidationError(
            "Cannot fit imputation baselines: zero uncensored rows in training horizon"
        )

    global_mean = float(unc_df["units_sold"].mean())
    safe_global = max(global_mean, 1e-3)
    dow_means = unc_df.groupby("day_of_week")["units_sold"].mean().to_dict()
    dow_factor = {d: float(dow_means.get(d, safe_global)) / safe_global for d in range(7)}

    promo_means = unc_df.groupby("is_promo")["units_sold"].mean().to_dict()
    non_promo_mean = max(float(promo_means.get(0, safe_global)), 1e-3)
    promo_lift = max(1.0, float(promo_means.get(1, non_promo_mean)) / non_promo_mean)

    imputed = df["units_sold"].to_numpy(dtype=np.float64).copy()
    was_imputed = np.zeros(len(df), dtype=np.int64)

    # Compute per-SKU causal rolling uncensored baseline
    for _, grp in df.groupby("sku_id", sort=False):
        idx = grp.index.to_numpy()
        sold = grp["units_sold"].to_numpy(dtype=np.float64)
        cens = censor_flag[idx]
        dows = grp["day_of_week"].to_numpy(dtype=np.int64)
        promos = grp["is_promo"].to_numpy(dtype=np.int64)
        days = grp["day_index"].to_numpy(dtype=np.int64)

        sku_unc_train = sold[(days < train_days) & (~cens)]
        fallback_mu = float(np.mean(sku_unc_train)) if len(sku_unc_train) > 0 else global_mean
        fallback_sigma = (
            float(np.std(sku_unc_train))
            if len(sku_unc_train) >= 2
            else max(1.0, np.sqrt(max(fallback_mu, 0.5)))
        )

        # Track uncensored observations causally within the rolling window
        unc_series = np.where(cens, np.nan, sold)
        roll_s = pd.Series(unc_series)
        roll_count = roll_s.rolling(window=window, min_periods=1).count().shift(1).to_numpy()
        roll_mean = roll_s.rolling(window=window, min_periods=1).mean().shift(1).to_numpy()
        roll_std = roll_s.rolling(window=window, min_periods=2).std().shift(1).to_numpy()

        target_mask = cens & (days < train_days)
        if not np.any(target_mask):
            continue

        use_rolling = np.nan_to_num(roll_count, nan=0.0) >= min_unc
        base_mu = np.where(use_rolling, np.nan_to_num(roll_mean, nan=fallback_mu), fallback_mu)
        base_sigma = np.where(
            use_rolling & np.isfinite(roll_std) & (roll_std > 0.25),
            np.nan_to_num(roll_std, nan=fallback_sigma),
            np.maximum(fallback_sigma, np.sqrt(np.maximum(base_mu, 0.5))),
        )

        dow_mult = np.array([dow_factor[int(d)] for d in dows], dtype=np.float64)
        promo_mult = np.where(promos == 1, promo_lift, 1.0)
        adj_mu = base_mu * dow_mult * promo_mult

        est = truncated_normal_expectation(
            lower_bound=sold[target_mask],
            mu=adj_mu[target_mask],
            sigma=base_sigma[target_mask],
        )
        cap = np.maximum(sold[target_mask], np.maximum(adj_mu[target_mask], 1.0) * max_mult)
        imputed[idx[target_mask]] = np.minimum(est, cap)
        was_imputed[idx[target_mask]] = 1

    df["imputed_demand"] = np.round(imputed, 4)
    df["was_imputed"] = was_imputed
    return df
