-- PostgreSQL and SQLite3 compatible relational schema for POS sales,
-- purchase order receipts, and daily inventory state reconstruction.

CREATE TABLE IF NOT EXISTS skus (
    sku_id          TEXT PRIMARY KEY,
    category        TEXT NOT NULL,
    cohort          TEXT NOT NULL,
    unit_cost       REAL NOT NULL CHECK (unit_cost > 0),
    unit_price      REAL NOT NULL CHECK (unit_price > unit_cost),
    initial_stock   INTEGER NOT NULL CHECK (initial_stock >= 0),
    base_demand     REAL NOT NULL CHECK (base_demand >= 0)
);

CREATE TABLE IF NOT EXISTS daily_pos_events (
    sku_id              TEXT NOT NULL REFERENCES skus(sku_id),
    day_index           INTEGER NOT NULL CHECK (day_index >= 0),
    sale_date           TEXT NOT NULL,
    day_of_week         INTEGER NOT NULL CHECK (day_of_week BETWEEN 0 AND 6),
    is_promo            INTEGER NOT NULL CHECK (is_promo IN (0, 1)),
    receipts_units      INTEGER NOT NULL CHECK (receipts_units >= 0),
    units_sold          INTEGER NOT NULL CHECK (units_sold >= 0),
    opening_stock       INTEGER NOT NULL CHECK (opening_stock >= 0),
    closing_stock       INTEGER NOT NULL CHECK (closing_stock >= 0),
    true_latent_demand  INTEGER NOT NULL CHECK (true_latent_demand >= 0),
    PRIMARY KEY (sku_id, day_index)
);

CREATE INDEX IF NOT EXISTS idx_pos_sku_day
    ON daily_pos_events (sku_id, day_index);

CREATE INDEX IF NOT EXISTS idx_pos_date
    ON daily_pos_events (sale_date);
