-- Compute ABC (cumulative observed revenue share) and XYZ (demand volatility CV)
-- SKU tiers strictly on the training horizon to prevent test-period leakage.
-- Parameterized with :train_days, :abc_a_cutoff, :abc_b_cutoff, :xyz_x_cv_max, :xyz_y_cv_max.

WITH sku_train_stats AS (
    SELECT
        e.sku_id,
        s.category,
        s.cohort,
        s.unit_cost,
        s.unit_price,
        SUM(e.units_sold * s.unit_price) AS train_revenue,
        AVG(CAST(e.units_sold AS REAL)) AS mean_sold,
        AVG(CAST(e.units_sold * e.units_sold AS REAL)) AS mean_sq_sold,
        COUNT(*) AS train_obs
    FROM daily_pos_events AS e
    INNER JOIN skus AS s
        ON s.sku_id = e.sku_id
    WHERE e.day_index < :train_days
    GROUP BY e.sku_id, s.category, s.cohort, s.unit_cost, s.unit_price
),
ranked_revenue AS (
    SELECT
        sku_id,
        category,
        cohort,
        unit_cost,
        unit_price,
        train_revenue,
        mean_sold,
        CASE
            WHEN mean_sq_sold - (mean_sold * mean_sold) > 0
            THEN SQRT(mean_sq_sold - (mean_sold * mean_sold))
            ELSE 0.0
        END AS std_sold,
        SUM(train_revenue) OVER (
            ORDER BY train_revenue DESC, sku_id ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) / NULLIF(SUM(train_revenue) OVER (), 0.0) AS cumulative_rev_share
    FROM sku_train_stats
)
SELECT
    sku_id,
    category,
    cohort,
    ROUND(train_revenue, 2) AS train_revenue,
    ROUND(cumulative_rev_share, 4) AS cumulative_rev_share,
    ROUND(CASE WHEN mean_sold > 0 THEN std_sold / mean_sold ELSE 9.99 END, 4) AS demand_cv,
    CASE
        WHEN cumulative_rev_share <= :abc_a_cutoff THEN 'A'
        WHEN cumulative_rev_share <= :abc_b_cutoff THEN 'B'
        ELSE 'C'
    END AS abc_tier,
    CASE
        WHEN mean_sold > 0 AND (std_sold / mean_sold) <= :xyz_x_cv_max THEN 'X'
        WHEN mean_sold > 0 AND (std_sold / mean_sold) <= :xyz_y_cv_max THEN 'Y'
        ELSE 'Z'
    END AS xyz_tier
FROM ranked_revenue
ORDER BY train_revenue DESC, sku_id ASC;
