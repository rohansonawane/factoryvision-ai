"""Small PCA via SVD. Avoids sklearn/Accelerate float32 matmul false-overflows."""

from __future__ import annotations

import numpy as np


class TinyPCA:
    def __init__(self, n_components: int) -> None:
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        self.mean_ = x64.mean(axis=0)
        centered = x64 - self.mean_
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(self.n_components, vt.shape[0], centered.shape[0], centered.shape[1])
        self.n_components = int(k)
        self.components_ = vt[:k]
        return self.transform(x)

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCA is not fitted.")
        centered = np.asarray(x, dtype=np.float64) - np.asarray(self.mean_, dtype=np.float64)
        comps = np.asarray(self.components_, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            out = centered @ comps.T
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
