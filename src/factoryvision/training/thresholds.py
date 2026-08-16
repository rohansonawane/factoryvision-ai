"""Thresholds are selected on the VALIDATION split only."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve


def choose_image_threshold(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Maximize F1 on validation scores. Never peek at test labels."""
    if y_true.min() == y_true.max():
        threshold = float(np.quantile(scores, 0.95))
        return {
            "threshold": threshold,
            "procedure": "quantile_0.95_single_class_val",
            "val_f1": float("nan"),
        }
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = (2 * precision * recall) / np.clip(precision + recall, 1e-12, None)
    # precision_recall_curve thresholds has length n-1 relative to precision/recall
    if thresholds.size == 0:
        threshold = float(np.median(scores))
        val_f1 = float("nan")
    else:
        idx = int(np.nanargmax(f1[:-1])) if f1[:-1].size else 0
        threshold = float(thresholds[min(idx, thresholds.size - 1)])
        val_f1 = float(f1[idx])
    preds = (scores >= threshold).astype(int)
    return {
        "threshold": threshold,
        "procedure": "max_f1_on_validation_precision_recall_curve",
        "val_f1": float(f1_score(y_true, preds, zero_division=0)),
        "val_f1_from_curve": val_f1,
    }


def choose_pixel_threshold(masks: np.ndarray, heatmaps: np.ndarray) -> dict[str, float]:
    """Maximize pixel F1 on validation heatmaps vs masks."""
    y = masks.reshape(-1).astype(np.uint8)
    s = heatmaps.reshape(-1).astype(np.float32)
    if y.sum() == 0:
        return {
            "threshold": float(np.quantile(s, 0.99)),
            "procedure": "quantile_0.99_no_positive_pixels_on_val",
            "val_pixel_f1": float("nan"),
        }
    # Subsample for speed on tiny images this is still small
    precision, recall, thresholds = precision_recall_curve(y, s)
    f1 = (2 * precision * recall) / np.clip(precision + recall, 1e-12, None)
    if thresholds.size == 0:
        threshold = float(np.median(s))
        val_f1 = float("nan")
    else:
        idx = int(np.nanargmax(f1[:-1])) if f1[:-1].size else 0
        threshold = float(thresholds[min(idx, thresholds.size - 1)])
        preds = (s >= threshold).astype(int)
        val_f1 = float(f1_score(y, preds, zero_division=0))
    return {
        "threshold": threshold,
        "procedure": "max_pixel_f1_on_validation",
        "val_pixel_f1": val_f1,
    }
