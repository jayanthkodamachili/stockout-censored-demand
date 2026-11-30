# ADR-002: Deterministic SQLite3 Runtime with PostgreSQL-Compatible ANSI SQL

## Status
Accepted

## Context
Supply chain analytics pipelines in production typically run on PostgreSQL, Azure Databricks SQL, or Amazon Redshift. Requiring a live PostgreSQL server or Docker daemon just to run unit tests and verify published figures breaks zero-setup offline reproducibility and slows down CI matrix jobs.

## Decision
This is a deliberate boring choice: write all relational DDL and analytical queries (`sql/schema.sql`, `sql/reconstruct_on_hand.sql`, `sql/abc_xyz_classification.sql`) in standard ANSI SQL window-function syntax (`SUM(...) OVER (PARTITION BY ... ORDER BY ... ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)`, `CHECK` constraints, foreign keys) and execute them via Python's built-in `sqlite3` engine in `src/stockout_censored_demand/sql_store.py`.

## Alternatives Considered
- **Requiring a live PostgreSQL container in CI:** Rejected as the default path because reviewers cloning the repo locally without Docker could not run `make verify` in one command.
- **Pure Pandas DataFrame groupby/cumsum logic:** Rejected because it hides the relational schema constraints (`unit_price > unit_cost`, `units_sold >= 0`, foreign keys) and fails to demonstrate production SQL window semantics.

## Consequences
- Every reviewer runs the exact relational SQL queries offline with zero external database setup.
- One SQLite compatibility shim is registered in Python (`SQRT` user-defined function) so `sql/abc_xyz_classification.sql` runs identically on SQLite3 and PostgreSQL without dialect branching.
