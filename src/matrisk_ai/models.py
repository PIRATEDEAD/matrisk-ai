"""Explainable material property models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RidgeModel:
    """Ridge regressor with closed-form training."""

    features: list[str]
    target: str
    coef_: np.ndarray
    intercept_: float
    mean_: pd.Series
    scale_: pd.Series

    @classmethod
    def fit(
        cls, frame: pd.DataFrame, features: list[str], target: str, alpha: float = 1.0
    ) -> "RidgeModel":
        clean = frame[features + [target]].replace([np.inf, -np.inf], np.nan).dropna()
        x = clean[features]
        y = clean[target].astype(float).to_numpy()
        mean = x.mean()
        scale = x.std().replace(0, 1)
        xs = ((x - mean) / scale).to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(xs)), xs])
        penalty = alpha * np.eye(design.shape[1])
        penalty[0, 0] = 0
        beta = np.linalg.pinv(design.T @ design + penalty) @ design.T @ y
        return cls(features, target, beta[1:], float(beta[0]), mean, scale)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predict target values for a new frame."""

        x = frame[self.features].replace([np.inf, -np.inf], np.nan).fillna(self.mean_)
        xs = ((x - self.mean_) / self.scale_).to_numpy(dtype=float)
        return self.intercept_ + xs @ self.coef_

    def feature_importance(self) -> pd.DataFrame:
        """Return absolute standardised coefficients."""

        return (
            pd.DataFrame({"feature": self.features, "importance": np.abs(self.coef_)})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R2."""

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residual = y_true - y_pred
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual**2)))
    denom = np.sum((y_true - y_true.mean()) ** 2)
    r2 = float(1 - np.sum(residual**2) / denom) if denom else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


def temporal_train_test(frame: pd.DataFrame, date_col: str, test_frac: float = 0.2):
    """Split a time-series frame without look-ahead leakage."""

    ordered = frame.sort_values(date_col).reset_index(drop=True)
    split = int(len(ordered) * (1 - test_frac))
    return ordered.iloc[:split].copy(), ordered.iloc[split:].copy()
