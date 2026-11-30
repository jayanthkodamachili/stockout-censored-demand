"""Seeded deterministic multi-category retail POS and inventory ledger generator.

Exists to create a realistic 120,000-row SKU-day supply chain ledger containing
both latent true demand and observed POS sales censored by opening inventory.
Includes six named awkward retail cohorts so imputation and forecasting models
are tested against genuine zero-demand days, partial stockouts, promo surges,
lead-time shocks, and seasonal clearance drops rather than clean toy curves.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from stockout_censored_demand.config import AuditConfig, AuditValidationError

COHORT_SPECS: tuple[tuple[str, float], ...] = (
    ("stockout_spiral_a_tier", 0.20),
    ("steady_core_b_tier", 0.30),
    ("partial_stockout_prone", 0.15),
    ("promo_spike_stockout", 0.12),
    ("genuine_intermittent_c_tier", 0.15),
    ("seasonal_clearance_zero", 0.08),
)


@dataclass(frozen=True)
class LedgerDataset:
    skus: pd.DataFrame
    events: pd.DataFrame


def _assign_cohorts(num_skus: int) -> list[str]:
    cohorts: list[str] = []
    remaining = num_skus
    for idx, (name, share) in enumerate(COHORT_SPECS):
        if idx == len(COHORT_SPECS) - 1:
            count = remaining
        else:
            count = max(1, int(round(num_skus * share)))
            count = min(count, remaining - (len(COHORT_SPECS) - 1 - idx))
        cohorts.extend([name] * count)
        remaining -= count
    return cohorts


def generate_ledger(
    config: AuditConfig,
    stockout_pressure: float = 1.0,
) -> LedgerDataset:
    """Generate deterministic SKU catalog and daily POS/inventory ledger.

    Parameters
    ----------
    config:
        Validated AuditConfig specifying SKU count, horizon, categories, and seed.
    stockout_pressure:
        Multiplier >= 0 controlling historical replenishment tightness during the
        observed history. 0.0 yields near-zero stockouts; 1.0 yields realistic
        retail stockouts (~12% to 22%); > 1.0 increases stockout prevalence.
    """
    if stockout_pressure < 0.0:
        raise AuditValidationError(
            f"stockout_pressure must be >= 0.0, got {stockout_pressure}"
        )

    rng = np.random.default_rng(config.seed)
    n_skus = config.ledger.num_skus
    n_days = config.ledger.num_days
    categories = config.ledger.categories
    start = date.fromisoformat(config.ledger.start_date)
    dates = [start + timedelta(days=d) for d in range(n_days)]
    date_strs = [d.isoformat() for d in dates]
    dow = np.array([d.weekday() for d in dates], dtype=np.int64)

    cohorts = _assign_cohorts(n_skus)
    sku_rows: list[dict[str, object]] = []
    event_frames: list[pd.DataFrame] = []

    day_idx = np.arange(n_days, dtype=np.int64)
    dow_multiplier = np.array([0.88, 0.90, 0.94, 1.00, 1.15, 1.24, 0.89])

    for i in range(n_skus):
        sku_id = f"SKU-{i + 1:04d}"
        category = categories[i % len(categories)]
        cohort = cohorts[i]

        # Historical replenishment cover is anchored near review_period + lead_time (12d)
        # so stockout_pressure=1.0 produces realistic retail stockout rates (12% to 22%).
        if cohort == "stockout_spiral_a_tier":
            base_demand = float(rng.uniform(22.0, 48.0))
            unit_cost = float(rng.uniform(12.0, 32.0))
            margin = float(rng.uniform(0.32, 0.48))
            season_amp = 0.28
            promo_prob = 0.07
            replenish_cover = max(6.5, 15.8 - 4.2 * stockout_pressure)
        elif cohort == "partial_stockout_prone":
            base_demand = float(rng.uniform(14.0, 28.0))
            unit_cost = float(rng.uniform(9.0, 24.0))
            margin = float(rng.uniform(0.30, 0.45))
            season_amp = 0.22
            promo_prob = 0.06
            replenish_cover = max(7.0, 16.0 - 3.9 * stockout_pressure)
        elif cohort == "promo_spike_stockout":
            base_demand = float(rng.uniform(12.0, 26.0))
            unit_cost = float(rng.uniform(8.0, 20.0))
            margin = float(rng.uniform(0.34, 0.50))
            season_amp = 0.18
            promo_prob = 0.12
            replenish_cover = max(7.2, 16.5 - 3.8 * stockout_pressure)
        elif cohort == "genuine_intermittent_c_tier":
            base_demand = float(rng.uniform(0.4, 1.6))
            unit_cost = float(rng.uniform(4.0, 11.0))
            margin = float(rng.uniform(0.25, 0.38))
            season_amp = 0.10
            promo_prob = 0.02
            replenish_cover = max(14.0, 22.0 - 1.5 * stockout_pressure)
        elif cohort == "seasonal_clearance_zero":
            base_demand = float(rng.uniform(8.0, 18.0))
            unit_cost = float(rng.uniform(7.0, 18.0))
            margin = float(rng.uniform(0.28, 0.42))
            season_amp = 0.35
            promo_prob = 0.04
            replenish_cover = max(9.5, 18.0 - 2.5 * stockout_pressure)
        else:
            # steady_core_b_tier
            base_demand = float(rng.uniform(7.0, 16.0))
            unit_cost = float(rng.uniform(7.0, 22.0))
            margin = float(rng.uniform(0.28, 0.42))
            season_amp = 0.18
            promo_prob = 0.05
            replenish_cover = max(8.5, 17.5 - 3.2 * stockout_pressure)

        unit_price = round(unit_cost / (1.0 - margin), 2)
        unit_cost = round(unit_cost, 2)
        phase_shift = float(rng.uniform(0.0, 2.0 * np.pi))
        is_promo = (rng.random(n_days) < promo_prob).astype(np.int64)

        lam = (
            base_demand
            * (1.0 + season_amp * np.sin(2.0 * np.pi * day_idx / 365.0 + phase_shift))
            * dow_multiplier[dow]
            * np.where(is_promo == 1, 1.75 if cohort == "promo_spike_stockout" else 1.35, 1.0)
        )

        # Seasonal clearance SKUs experience genuine zero-demand off-season blocks
        if cohort == "seasonal_clearance_zero":
            clearance_mask = (day_idx % 365 >= 210) & (day_idx % 365 <= 285)
            lam = np.where(clearance_mask, 0.03, lam)

        # Genuine intermittent SKUs have true zero-demand days even with positive inventory
        if cohort == "genuine_intermittent_c_tier":
            active_mask = rng.random(n_days) < 0.32
            lam = np.where(active_mask, lam * 2.2, 0.0)

        latent_demand = rng.poisson(np.clip(lam, 0.0, None)).astype(np.int64)

        initial_stock = int(max(5, round(base_demand * replenish_cover)))
        opening_stock = np.zeros(n_days, dtype=np.int64)
        receipts_units = np.zeros(n_days, dtype=np.int64)
        units_sold = np.zeros(n_days, dtype=np.int64)
        closing_stock = np.zeros(n_days, dtype=np.int64)

        on_hand = initial_stock
        pipeline_orders: dict[int, int] = {}
        review_every = 7
        target_cover = 28.0 if stockout_pressure == 0.0 else replenish_cover

        for d in range(n_days):
            arriving = pipeline_orders.pop(d, 0)
            receipts_units[d] = arriving
            opening_stock[d] = on_hand
            available = on_hand + arriving
            sold = int(min(available, latent_demand[d]))
            units_sold[d] = sold
            on_hand = available - sold
            closing_stock[d] = on_hand

            # Historical buyer uses a naive trailing 21-day observed sales average,
            # creating a realistic stockout death spiral on tight-cover SKUs.
            if d % review_every == 0:
                hist_start = max(0, d - 20)
                obs_mean = float(np.mean(units_sold[hist_start : d + 1]))
                in_transit = sum(pipeline_orders.values())
                order_up_to = int(round(max(1.0, obs_mean) * target_cover))
                order_qty = max(0, order_up_to - (on_hand + in_transit))
                if order_qty > 0:
                    lt_raw = int(round(rng.normal(5.0, 1.3)))
                    if cohort == "stockout_spiral_a_tier" and 180 <= d <= 240:
                        lt_raw += 3  # Mid-year supplier lead-time shock
                    lt = max(2, min(14, lt_raw))
                    arrival_day = d + lt
                    if arrival_day < n_days:
                        pipeline_orders[arrival_day] = (
                            pipeline_orders.get(arrival_day, 0) + order_qty
                        )

        sku_rows.append(
            {
                "sku_id": sku_id,
                "category": category,
                "cohort": cohort,
                "unit_cost": unit_cost,
                "unit_price": unit_price,
                "initial_stock": initial_stock,
                "base_demand": round(base_demand, 3),
            }
        )

        event_frames.append(
            pd.DataFrame(
                {
                    "sku_id": sku_id,
                    "day_index": day_idx,
                    "sale_date": date_strs,
                    "day_of_week": dow,
                    "is_promo": is_promo,
                    "receipts_units": receipts_units,
                    "units_sold": units_sold,
                    "opening_stock": opening_stock,
                    "closing_stock": closing_stock,
                    "true_latent_demand": latent_demand,
                }
            )
        )

    skus_df = pd.DataFrame(sku_rows)
    events_df = pd.concat(event_frames, ignore_index=True)
    return LedgerDataset(skus=skus_df, events=events_df)
