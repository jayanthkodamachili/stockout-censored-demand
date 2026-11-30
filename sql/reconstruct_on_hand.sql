-- Reconstruct daily on-hand inventory balances and right-censoring flags
-- using ANSI SQL window functions (PostgreSQL and SQLite3 compatible).
--
-- Distinguishes three mutually exclusive demand observability states:
--   1. full_stockout:    opening_stock = 0 AND closing_stock = 0 AND units_sold = 0
--   2. partial_stockout: opening_stock > 0 AND closing_stock = 0 AND units_sold > 0
--   3. uncensored:       closing_stock > 0 (observed POS sales equal true demand)

WITH running_ledger AS (
    SELECT
        e.sku_id,
        s.category,
        s.cohort,
        e.day_index,
        e.sale_date,
        e.day_of_week,
        e.is_promo,
        e.receipts_units,
        e.units_sold,
        e.opening_stock,
        e.closing_stock,
        e.true_latent_demand,
        s.initial_stock
            + SUM(e.receipts_units - e.units_sold) OVER (
                PARTITION BY e.sku_id
                ORDER BY e.day_index
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS reconstructed_closing_stock
    FROM daily_pos_events AS e
    INNER JOIN skus AS s
        ON s.sku_id = e.sku_id
)
SELECT
    sku_id,
    category,
    cohort,
    day_index,
    sale_date,
    day_of_week,
    is_promo,
    receipts_units,
    units_sold,
    opening_stock,
    closing_stock,
    reconstructed_closing_stock,
    true_latent_demand,
    CASE
        WHEN reconstructed_closing_stock <= 0 AND units_sold = 0 THEN 1
        ELSE 0
    END AS is_full_stockout,
    CASE
        WHEN reconstructed_closing_stock <= 0 AND units_sold > 0 THEN 1
        ELSE 0
    END AS is_partial_stockout,
    CASE
        WHEN reconstructed_closing_stock <= 0 THEN 1
        ELSE 0
    END AS is_right_censored
FROM running_ledger
ORDER BY sku_id, day_index;
