"""Public package surface for stockout-censored-demand.

Exposes configuration loading, deterministic ledger generation, SQL on-hand
reconstruction, right-censored demand imputation, Newton-boosted forecasting,
and closed-loop replenishment evaluation under a single cohesive API.
"""

from stockout_censored_demand.config import AuditConfig, AuditValidationError, load_policy

__all__ = ["AuditConfig", "AuditValidationError", "load_policy"]
__version__ = "1.0.0"
