"""Connected-component defect candidate regions from a binary mask."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage


def extract_regions(
    binary_mask: np.ndarray,
    heatmap: np.ndarray,
    min_area: int = 4,
) -> list[dict[str, Any]]:
    """Return axis-aligned anomaly regions (not object-detector boxes)."""
    labeled, n_labels = ndimage.label(binary_mask.astype(np.uint8))
    regions: list[dict[str, Any]] = []
    for label_id in range(1, n_labels + 1):
        ys, xs = np.where(labeled == label_id)
        if ys.size < min_area:
            continue
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        region_score = float(heatmap[ys, xs].mean())
        regions.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "region_score": region_score,
                "area_px": int(ys.size),
            }
        )
    regions.sort(key=lambda r: r["region_score"], reverse=True)
    return regions


def binarize_heatmap(heatmap: np.ndarray, threshold: float) -> np.ndarray:
    return (heatmap >= threshold).astype(np.uint8)
