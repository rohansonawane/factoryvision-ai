"""PaDiM-style per-patch Gaussian with diagonal covariance + shrinkage."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from factoryvision.models.base import AnomalyDetector
from factoryvision.models.patchcore import _upsample_grid, extract_patches
from factoryvision.models.pca import TinyPCA


class PaDiMDetector(AnomalyDetector):
    name = "padim"
    version = "0.1.0"

    def __init__(
        self,
        patch_size: int = 8,
        stride: int = 4,
        pca_dim: int = 16,
        shrinkage: float = 0.05,
        eps: float = 1e-4,
    ) -> None:
        self.patch_size = patch_size
        self.stride = stride
        self.pca_dim = pca_dim
        self.shrinkage = shrinkage
        self.eps = eps
        self.pca: TinyPCA | None = None
        self.mean: np.ndarray | None = None
        self.inv_var: np.ndarray | None = None
        self.grid_hw: tuple[int, int] = (1, 1)
        self.image_hw: tuple[int, int] = (64, 64)

    def fit(self, images: np.ndarray) -> None:
        self.image_hw = (int(images.shape[1]), int(images.shape[2]))
        patches, self.grid_hw = extract_patches(images, self.patch_size, self.stride)
        n, gh, gw, dim = patches.shape
        flat = patches.reshape(-1, dim)
        n_comp = min(self.pca_dim, max(1, flat.shape[0] - 1), flat.shape[1])
        self.pca = TinyPCA(n_components=n_comp)
        reduced = self.pca.fit_transform(flat)
        feats = reduced.reshape(n, gh * gw, reduced.shape[-1])
        mean = feats.mean(axis=0)
        var = feats.var(axis=0) + self.eps
        # Ledoit-style diagonal shrinkage toward mean variance
        target = var.mean(axis=0, keepdims=True)
        var = (1.0 - self.shrinkage) * var + self.shrinkage * target
        self.mean = mean.astype(np.float32)
        self.inv_var = (1.0 / var).astype(np.float32)

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.pca is None or self.mean is None or self.inv_var is None:
            raise RuntimeError("Model is not fitted.")
        n, height, width, _ = images.shape
        patches, self.grid_hw = extract_patches(images, self.patch_size, self.stride)
        gh, gw = self.grid_hw
        flat = patches.reshape(-1, patches.shape[-1])
        reduced = self.pca.transform(flat).astype(np.float32).reshape(n, gh * gw, -1)
        delta = reduced - self.mean[None, :, :]
        mahal = (delta * delta * self.inv_var[None, :, :]).sum(axis=-1)
        patch_scores = np.sqrt(np.maximum(mahal, 0.0)).reshape(n, gh, gw)
        heatmaps = np.zeros((n, height, width), dtype=np.float32)
        for i in range(n):
            heatmaps[i] = _upsample_grid(patch_scores[i], height, width)
        image_scores = patch_scores.reshape(n, -1).max(axis=1).astype(np.float32)
        return image_scores, heatmaps

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            mean=self.mean,
            inv_var=self.inv_var,
            pca_mean=self.pca.mean_ if self.pca is not None else np.zeros(1),
            pca_components=self.pca.components_ if self.pca is not None else np.zeros((1, 1)),
            patch_size=np.array(self.patch_size),
            stride=np.array(self.stride),
            pca_dim=np.array(self.pca.n_components if self.pca is not None else 1),
            image_threshold=np.array(self.image_threshold),
            pixel_threshold=np.array(self.pixel_threshold),
            image_hw=np.array(self.image_hw),
            grid_hw=np.array(self.grid_hw),
        )

    @classmethod
    def load(cls, path: Path) -> PaDiMDetector:
        data = np.load(path, allow_pickle=False)
        model = cls(
            patch_size=int(data["patch_size"]),
            stride=int(data["stride"]),
            pca_dim=int(data["pca_dim"]),
        )
        model.mean = data["mean"]
        model.inv_var = data["inv_var"]
        model.pca = TinyPCA(n_components=int(data["pca_dim"]))
        model.pca.mean_ = data["pca_mean"]
        model.pca.components_ = data["pca_components"]
        model.image_threshold = float(data["image_threshold"])
        model.pixel_threshold = float(data["pixel_threshold"])
        model.image_hw = tuple(int(x) for x in data["image_hw"])
        model.grid_hw = tuple(int(x) for x in data["grid_hw"])
        return model
