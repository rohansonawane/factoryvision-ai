"""PaDiM-style per-location Gaussian: RGB patches (smoke) or CNN embeddings (CUDA)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from factoryvision.models.base import AnomalyDetector
from factoryvision.models.patchcore import _upsample_grid, extract_patches
from factoryvision.models.pca import TinyPCA


class PaDiMDetector(AnomalyDetector):
    name = "padim"
    version = "0.2.0"

    def __init__(
        self,
        patch_size: int = 8,
        stride: int = 4,
        pca_dim: int = 16,
        shrinkage: float = 0.05,
        eps: float = 1e-4,
        backbone: str | None = None,
        layers: Sequence[str] | None = None,
        batch_size: int = 8,
    ) -> None:
        self.patch_size = patch_size
        self.stride = stride
        self.pca_dim = pca_dim
        self.shrinkage = shrinkage
        self.eps = eps
        self.backbone = backbone or None
        self.layers = tuple(layers) if layers else ("layer1", "layer2", "layer3")
        self.batch_size = batch_size
        self.pca: TinyPCA | None = None
        self.mean: np.ndarray | None = None
        self.inv_var: np.ndarray | None = None
        self.grid_hw: tuple[int, int] = (1, 1)
        self.image_hw: tuple[int, int] = (64, 64)
        self._extractor = None

    def _get_extractor(self):
        if not self.backbone:
            return None
        if self._extractor is None:
            from factoryvision.models.backbone import FrozenBackbone

            self._extractor = FrozenBackbone(self.backbone, self.layers, batch_size=self.batch_size)
        return self._extractor

    def _embed_maps(self, images: np.ndarray) -> np.ndarray:
        if self.backbone:
            extractor = self._get_extractor()
            assert extractor is not None
            feats = extractor.embed(images)
            n, _c, gh, gw = feats.shape
            self.grid_hw = (gh, gw)
            return np.transpose(feats, (0, 2, 3, 1)).astype(np.float32)
        patches, self.grid_hw = extract_patches(images, self.patch_size, self.stride)
        return patches

    def fit(self, images: np.ndarray) -> None:
        self.image_hw = (int(images.shape[1]), int(images.shape[2]))
        maps = self._embed_maps(images)
        n, gh, gw, dim = maps.shape
        flat = maps.reshape(-1, dim)
        n_comp = (
            min(self.pca_dim, max(1, flat.shape[0] - 1), flat.shape[1]) if self.pca_dim > 0 else 0
        )
        if n_comp > 0:
            self.pca = TinyPCA(n_components=n_comp)
            reduced = self.pca.fit_transform(flat)
        else:
            self.pca = None
            reduced = flat
        feats = reduced.reshape(n, gh * gw, reduced.shape[-1])
        mean = feats.mean(axis=0)
        var = feats.var(axis=0) + self.eps
        target = var.mean(axis=0, keepdims=True)
        var = (1.0 - self.shrinkage) * var + self.shrinkage * target
        self.mean = mean.astype(np.float32)
        self.inv_var = (1.0 / var).astype(np.float32)

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.mean is None or self.inv_var is None:
            raise RuntimeError("Model is not fitted.")
        n, height, width, _ = images.shape
        maps = self._embed_maps(images)
        gh, gw = self.grid_hw
        flat = maps.reshape(-1, maps.shape[-1])
        if self.pca is not None:
            reduced = self.pca.transform(flat).astype(np.float32)
        else:
            reduced = flat.astype(np.float32)
        reduced = reduced.reshape(n, gh * gw, -1)
        delta = reduced - self.mean[None, :, :]
        mahal = (delta * delta * self.inv_var[None, :, :]).sum(axis=-1)
        patch_scores = np.sqrt(np.maximum(mahal, 0.0)).reshape(n, gh, gw)
        heatmaps = np.zeros((n, height, width), dtype=np.float32)
        for i in range(n):
            heatmaps[i] = _upsample_grid(patch_scores[i], height, width)
        from factoryvision.inference.postprocess import smooth_heatmaps

        heatmaps = smooth_heatmaps(heatmaps, sigma=1.0)
        image_scores = patch_scores.reshape(n, -1).max(axis=1).astype(np.float32)
        return image_scores, heatmaps

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            mean=self.mean,
            inv_var=self.inv_var,
            pca_mean=self.pca.mean_ if self.pca is not None else np.zeros(1, dtype=np.float32),
            pca_components=self.pca.components_
            if self.pca is not None
            else np.zeros((1, 1), dtype=np.float32),
            patch_size=np.array(self.patch_size),
            stride=np.array(self.stride),
            pca_dim=np.array(self.pca.n_components if self.pca is not None else self.pca_dim),
            shrinkage=np.array(self.shrinkage),
            backbone=np.array(self.backbone or ""),
            layers=np.array(self.layers),
            batch_size=np.array(self.batch_size),
            image_threshold=np.array(self.image_threshold),
            pixel_threshold=np.array(self.pixel_threshold),
            image_hw=np.array(self.image_hw),
            grid_hw=np.array(self.grid_hw),
        )

    @classmethod
    def load(cls, path: Path) -> PaDiMDetector:
        data = np.load(path, allow_pickle=False)
        backbone = str(data["backbone"]) if "backbone" in data.files else ""
        layers = tuple(str(x) for x in data["layers"].tolist()) if "layers" in data.files else None
        model = cls(
            patch_size=int(data["patch_size"]),
            stride=int(data["stride"]),
            pca_dim=int(data["pca_dim"]),
            shrinkage=float(data["shrinkage"]) if "shrinkage" in data.files else 0.05,
            backbone=backbone or None,
            layers=layers,
            batch_size=int(data["batch_size"]) if "batch_size" in data.files else 8,
        )
        model.mean = data["mean"]
        model.inv_var = data["inv_var"]
        pca_dim = int(data["pca_dim"])
        if pca_dim > 0 and data["pca_components"].size > 1:
            model.pca = TinyPCA(n_components=pca_dim)
            model.pca.mean_ = data["pca_mean"]
            model.pca.components_ = data["pca_components"]
        model.image_threshold = float(data["image_threshold"])
        model.pixel_threshold = float(data["pixel_threshold"])
        model.image_hw = tuple(int(x) for x in data["image_hw"])
        model.grid_hw = tuple(int(x) for x in data["grid_hw"])
        return model
