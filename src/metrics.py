"""Metric helpers shared by training, evaluation and the ablation study.

Kept in its own module so Member 4's ``evaluate.py`` can import exactly the same
implementations instead of re-deriving them, which keeps the ablation table
internally consistent.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def trend_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Classification metrics for the next-day direction head."""
    y_true = np.asarray(y_true).astype(int).ravel()
    prob = np.asarray(prob, dtype=float).ravel()
    pred = (prob >= threshold).astype(int)

    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }
    # ROC-AUC is undefined when only one class is present (e.g. a tiny split).
    out["roc_auc"] = (
        float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) > 1 else float("nan")
    )
    return out


def volatility_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Regression metrics for the forward-volatility head, in original units."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2}


def summarise(
    y_true_trend: np.ndarray,
    prob: np.ndarray,
    y_true_vol: np.ndarray,
    vol_pred: np.ndarray,
) -> Dict[str, float]:
    """Merge both metric families into one flat dict for JSON/CSV output."""
    merged = trend_metrics(y_true_trend, prob)
    merged.update(volatility_metrics(y_true_vol, vol_pred))
    return merged
