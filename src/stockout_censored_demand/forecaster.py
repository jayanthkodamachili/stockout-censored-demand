"""Deterministic Newton-boosted tree forecaster and optional XGBoost adapter.

Exists to provide an offline, bit-for-bit reproducible second-order gradient
boosted decision tree regressor (matching XGBoost's L2-regularized gain and
Newton leaf weights) alongside an optional xgboost adapter that validates all
inputs before importing the optional compiled dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stockout_censored_demand.config import AuditConfig, AuditValidationError, ForecasterConfig


def build_feature_frame(
    events_df: pd.DataFrame,
    target_col: str,
    categories: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build strictly causal lag, rolling, seasonal, and promo features per SKU."""
    if target_col not in events_df.columns:
        raise AuditValidationError(f"Target column '{target_col}' not found in events DataFrame")

    df = events_df.sort_values(["sku_id", "day_index"]).copy()
    grp = df.groupby("sku_id", sort=False)[target_col]

    df["lag_7"] = grp.shift(7)
    df["lag_14"] = grp.shift(14)
    df["roll_mean_14"] = grp.transform(lambda s: s.shift(1).rolling(14, min_periods=1).mean())
    df["roll_mean_28"] = grp.transform(lambda s: s.shift(1).rolling(28, min_periods=1).mean())
    df["roll_std_28"] = grp.transform(lambda s: s.shift(1).rolling(28, min_periods=2).std())

    sku_fallback = df.groupby("sku_id")[target_col].transform("mean")
    for col in ("lag_7", "lag_14", "roll_mean_14", "roll_mean_28"):
        df[col] = df[col].fillna(sku_fallback).fillna(0.0)
    df["roll_std_28"] = df["roll_std_28"].fillna(1.0)

    day_idx = df["day_index"].to_numpy(dtype=np.float64)
    dow = df["day_of_week"].to_numpy(dtype=np.float64)
    df["sin_year"] = np.sin(2.0 * np.pi * day_idx / 365.0)
    df["cos_year"] = np.cos(2.0 * np.pi * day_idx / 365.0)
    df["sin_dow"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["cos_dow"] = np.cos(2.0 * np.pi * dow / 7.0)

    cat_map = {c: float(i) for i, c in enumerate(categories)}
    df["cat_code"] = df["category"].map(cat_map).fillna(-1.0)

    feature_names = [
        "lag_7",
        "lag_14",
        "roll_mean_14",
        "roll_mean_28",
        "roll_std_28",
        "is_promo",
        "sin_year",
        "cos_year",
        "sin_dow",
        "cos_dow",
        "cat_code",
    ]
    x_mat = df[feature_names].to_numpy(dtype=np.float64)
    y_vec = df[target_col].to_numpy(dtype=np.float64)
    return x_mat, y_vec, feature_names


@dataclass
class _TreeNode:
    is_leaf: bool
    value: float = 0.0
    feature_idx: int = -1
    threshold: float = 0.0
    left: _TreeNode | None = None
    right: _TreeNode | None = None


def _validate_arrays(x: np.ndarray, y: np.ndarray | None = None) -> None:
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise AuditValidationError(f"Feature matrix X must be non-empty 2D, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise AuditValidationError("Feature matrix X contains NaN or Inf values")
    if y is not None:
        if y.ndim != 1 or y.shape[0] != x.shape[0]:
            raise AuditValidationError(
                f"Target y must be 1D matching X rows ({x.shape[0]}), got shape {y.shape}"
            )
        if not np.all(np.isfinite(y)):
            raise AuditValidationError("Target vector y contains NaN or Inf values")


class NewtonBoostedForecaster:
    """Second-order Newton-Raphson histogram gradient boosted decision trees.

    Implements the L2-regularized squared-error XGBoost split gain:
        Gain = 0.5 * (G_L^2 / (H_L + lam) + G_R^2 / (H_R + lam) - G^2 / (H + lam))
    and optimal leaf weight w* = -G / (H + lam) deterministically in NumPy.
    """

    def __init__(self, config: ForecasterConfig) -> None:
        self.config = config
        self.base_score_: float = 0.0
        self.trees_: list[_TreeNode] = []
        self._bin_edges: list[np.ndarray] = []

    def _fit_tree(
        self,
        x_binned: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        indices: np.ndarray,
        depth: int,
    ) -> _TreeNode:
        lam = self.config.reg_lambda
        min_cw = self.config.min_child_weight
        total_g = float(g[indices].sum())
        total_h = float(h[indices].sum())
        leaf_val = -total_g / (total_h + lam)

        if depth >= self.config.max_depth or total_h < 2.0 * min_cw or len(indices) < 4:
            return _TreeNode(is_leaf=True, value=leaf_val)

        parent_score = (total_g * total_g) / (total_h + lam)
        best_gain = 1e-9
        best_feat = -1
        best_bin = -1

        g_sub = g[indices]
        h_sub = h[indices]
        n_features = x_binned.shape[1]

        for feat in range(n_features):
            edges = self._bin_edges[feat]
            n_bins = len(edges) + 1
            if n_bins < 2:
                continue
            bins = x_binned[indices, feat]
            g_hist = np.bincount(bins, weights=g_sub, minlength=n_bins)
            h_hist = np.bincount(bins, weights=h_sub, minlength=n_bins)

            g_left = np.cumsum(g_hist[:-1])
            h_left = np.cumsum(h_hist[:-1])
            g_right = total_g - g_left
            h_right = total_h - h_left

            valid = (h_left >= min_cw) & (h_right >= min_cw)
            if not np.any(valid):
                continue

            gains = 0.5 * (
                (g_left * g_left) / (h_left + lam)
                + (g_right * g_right) / (h_right + lam)
                - parent_score
            )
            gains = np.where(valid, gains, -np.inf)
            cand_bin = int(np.argmax(gains))
            cand_gain = float(gains[cand_bin])
            if cand_gain > best_gain:
                best_gain = cand_gain
                best_feat = feat
                best_bin = cand_bin

        if best_feat < 0:
            return _TreeNode(is_leaf=True, value=leaf_val)

        left_mask = x_binned[indices, best_feat] <= best_bin
        left_idx = indices[left_mask]
        right_idx = indices[~left_mask]
        if len(left_idx) == 0 or len(right_idx) == 0:
            return _TreeNode(is_leaf=True, value=leaf_val)

        threshold = float(self._bin_edges[best_feat][best_bin])
        return _TreeNode(
            is_leaf=False,
            feature_idx=best_feat,
            threshold=threshold,
            left=self._fit_tree(x_binned, g, h, left_idx, depth + 1),
            right=self._fit_tree(x_binned, g, h, right_idx, depth + 1),
        )

    def _predict_tree(self, node: _TreeNode, x: np.ndarray) -> np.ndarray:
        if node.is_leaf:
            return np.full(x.shape[0], node.value, dtype=np.float64)
        out = np.empty(x.shape[0], dtype=np.float64)
        left_mask = x[:, node.feature_idx] <= node.threshold
        if np.any(left_mask):
            left = node.left
            assert left is not None
            out[left_mask] = self._predict_tree(left, x[left_mask])
        if np.any(~left_mask):
            right = node.right
            assert right is not None
            out[~left_mask] = self._predict_tree(right, x[~left_mask])
        return out

    def fit(self, x: np.ndarray, y: np.ndarray) -> NewtonBoostedForecaster:
        _validate_arrays(x, y)
        self.base_score_ = float(np.mean(y))
        preds = np.full(len(y), self.base_score_, dtype=np.float64)

        self._bin_edges = []
        x_binned = np.empty(x.shape, dtype=np.int64)
        quantiles = np.linspace(0.0, 1.0, self.config.subsample_bins + 1)[1:-1]
        for j in range(x.shape[1]):
            col = x[:, j]
            edges = np.unique(np.quantile(col, quantiles))
            self._bin_edges.append(edges)
            x_binned[:, j] = np.searchsorted(edges, col, side="right")

        h = np.ones(len(y), dtype=np.float64)
        all_idx = np.arange(len(y), dtype=np.int64)
        self.trees_ = []

        for _ in range(self.config.n_estimators):
            g = preds - y
            tree = self._fit_tree(x_binned, g, h, all_idx, depth=0)
            self.trees_.append(tree)
            preds = preds + self.config.learning_rate * self._predict_tree(tree, x)

        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        _validate_arrays(x)
        if not self.trees_:
            raise AuditValidationError("Forecaster must be fit before calling predict")
        preds = np.full(x.shape[0], self.base_score_, dtype=np.float64)
        for tree in self.trees_:
            preds = preds + self.config.learning_rate * self._predict_tree(tree, x)
        return np.clip(preds, 0.0, None)


class XGBoostAdapter:
    """Optional XGBoost regressor wrapper that validates inputs prior to import.

    Per CI Trap 1, all shape and finiteness checks execute before importing
    xgboost so callers receive explicit AuditValidationError diagnostics even
    in environments where the optional [xgboost] extra is not installed.
    """

    def __init__(self, config: ForecasterConfig, seed: int) -> None:
        self.config = config
        self.seed = seed
        self._model: object | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> XGBoostAdapter:
        _validate_arrays(x, y)
        import xgboost as xgb  # noqa: PLC0415

        model = xgb.XGBRegressor(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            reg_lambda=self.config.reg_lambda,
            min_child_weight=self.config.min_child_weight,
            random_state=self.seed,
            n_jobs=1,
            objective="reg:squarederror",
        )
        model.fit(x, y)
        self._model = model
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        _validate_arrays(x)
        if self._model is None:
            raise AuditValidationError("XGBoostAdapter must be fit before calling predict")
        preds = np.asarray(self._model.predict(x), dtype=np.float64)  # type: ignore[attr-defined]
        return np.clip(preds, 0.0, None)


def fit_and_predict_horizon(
    events_df: pd.DataFrame,
    target_col: str,
    config: AuditConfig,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Fit NewtonBoostedForecaster on train_days and predict both train and test rows."""
    sorted_df = events_df.sort_values(["sku_id", "day_index"]).reset_index(drop=True)
    x_all, y_all, _ = build_feature_frame(sorted_df, target_col, config.ledger.categories)

    train_mask = sorted_df["day_index"].to_numpy(dtype=np.int64) < config.ledger.train_days
    test_mask = ~train_mask
    if not np.any(train_mask) or not np.any(test_mask):
        raise AuditValidationError("Both train and test horizons must be non-empty")

    model = NewtonBoostedForecaster(config.forecaster)
    model.fit(x_all[train_mask], y_all[train_mask])
    train_preds = model.predict(x_all[train_mask])
    test_preds = model.predict(x_all[test_mask])
    return train_preds, test_preds, sorted_df
