"""Image- and pixel-level metrics. Values are computed, never hardcoded."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, scores))


def _safe_auprc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if y_true.sum() == 0:
        return None
    return float(average_precision_score(y_true, scores))


def image_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    preds = (scores >= threshold).astype(int)
    return {
        "auroc": _safe_auroc(y_true, scores),
        "auprc": _safe_auprc(y_true, scores),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "n_anomalous": int(y_true.sum()),
        "n_good": int((1 - y_true).sum()),
    }


def pixel_metrics(masks: np.ndarray, heatmaps: np.ndarray, threshold: float) -> dict[str, Any]:
    y = masks.reshape(-1).astype(np.uint8)
    s = heatmaps.reshape(-1).astype(np.float64)
    preds = (s >= threshold).astype(int)
    return {
        "pixel_auroc": _safe_auroc(y, s),
        "pixel_auprc": _safe_auprc(y, s),
        "pixel_f1": float(f1_score(y, preds, zero_division=0)),
        "pixel_precision": float(precision_score(y, preds, zero_division=0)),
        "pixel_recall": float(recall_score(y, preds, zero_division=0)),
        "pixel_threshold": float(threshold),
        "n_pixels": int(y.size),
        "n_positive_pixels": int(y.sum()),
    }
