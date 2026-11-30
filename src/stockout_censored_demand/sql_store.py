"""SQLite3 execution engine running PostgreSQL-compatible ANSI window SQL.

Exists to execute the committed SQL files under sql/ against an in-memory or
file-backed relational database, proving that on-hand inventory reconstruction,
full vs. partial stockout flagging, and ABC-XYZ classification match relational
window semantics rather than ad-hoc DataFrame mutations.
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import pandas as pd

from stockout_censored_demand.config import AuditConfig, AuditValidationError
from stockout_censored_demand.ledger import LedgerDataset

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def _connect_with_math(db_path: str | Path = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.create_function("SQRT", 1, lambda x: math.sqrt(x) if x is not None and x >= 0 else 0.0)
    return conn


def _read_sql(filename: str) -> str:
    path = SQL_DIR / filename
    if not path.exists():
        raise AuditValidationError(f"Required SQL file missing: {path}")
    return path.read_text(encoding="utf-8")


def reconstruct_ledger_via_sql(
    dataset: LedgerDataset,
    config: AuditConfig,
    db_path: str | Path = ":memory:",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load dataset into SQL, reconstruct on-hand stockouts, and compute ABC-XYZ tiers.

    Returns
    -------
    reconstructed_events:
        DataFrame returned by sql/reconstruct_on_hand.sql with full and partial
        stockout flags and SQL-reconstructed closing stock.
    abc_xyz_tiers:
        DataFrame returned by sql/abc_xyz_classification.sql computed strictly
        on the training horizon (day_index < config.ledger.train_days).
    """
    if dataset.skus.empty or dataset.events.empty:
        raise AuditValidationError("LedgerDataset must contain non-empty skus and events")

    conn = _connect_with_math(db_path)
    try:
        conn.executescript(_read_sql("schema.sql"))
        dataset.skus.to_sql("skus", conn, if_exists="append", index=False)
        dataset.events.to_sql("daily_pos_events", conn, if_exists="append", index=False)

        reconstructed = pd.read_sql_query(_read_sql("reconstruct_on_hand.sql"), conn)
        abc_xyz = pd.read_sql_query(
            _read_sql("abc_xyz_classification.sql"),
            conn,
            params={
                "train_days": config.ledger.train_days,
                "abc_a_cutoff": config.abc_xyz.abc_a_cutoff,
                "abc_b_cutoff": config.abc_xyz.abc_b_cutoff,
                "xyz_x_cv_max": config.abc_xyz.xyz_x_cv_max,
                "xyz_y_cv_max": config.abc_xyz.xyz_y_cv_max,
            },
        )
    finally:
        conn.close()

    return reconstructed, abc_xyz
