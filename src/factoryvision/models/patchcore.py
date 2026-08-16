"""PatchCore-style memory bank: RGB patches (smoke) or frozen CNN embeddings (CUDA)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

from factoryvision.models.base import AnomalyDetector
from factoryvision.models.pca import TinyPCA


def extract_patches(
    images: np.ndarray, patch_size: int, stride: int
) -> tuple[np.ndarray, tuple[int, int]]:
    """images: (N,H,W,C) -> patches (N, Gh, Gw, patch_size*patch_size*C) and grid size."""
    n, height, width, channels = images.shape
    grid_h = (height - patch_size) // stride + 1
    grid_w = (width - patch_size) // stride + 1
    patches = np.zeros((n, grid_h, grid_w, patch_size * patch_size * channels), dtype=np.float32)
    for gy, y in enumerate(range(0, height - patch_size + 1, stride)):
        for gx, x in enumerate(range(0, width - patch_size + 1, stride)):
            patch = images[:, y : y + patch_size, x : x + patch_size, :]
            patches[:, gy, gx, :] = patch.reshape(n, -1)
    return patches, (grid_h, grid_w)


class PatchCoreDetector(AnomalyDetector):
    name = "patchcore"
    version = "0.2.0"

    def __init__(
        self,
        patch_size: int = 8,
        stride: int = 4,
        pca_dim: int = 32,
        max_memory: int = 4000,
        n_neighbors: int = 1,
        backbone: str | None = None,
        layers: Sequence[str] | None = None,
        batch_size: int = 8,
        coreset_sampling_ratio: float | None = None,
    ) -> None:
        self.patch_size = patch_size
        self.stride = stride
        self.pca_dim = pca_dim
        self.max_memory = max_memory
        self.n_neighbors = n_neighbors
        self.backbone = backbone or None
        self.layers = tuple(layers) if layers else ("layer2", "layer3")
        self.batch_size = batch_size
        self.coreset_sampling_ratio = coreset_sampling_ratio
        self.pca: TinyPCA | None = None
        self.nn: NearestNeighbors | None = None
        self.memory_bank: np.ndarray | None = None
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
        """Return (N, Gh, Gw, D) embeddings."""
        if self.backbone:
            extractor = self._get_extractor()
            assert extractor is not None
            feats = extractor.embed(images)
            n, _c, gh, gw = feats.shape
            self.grid_hw = (gh, gw)
            return np.transpose(feats, (0, 2, 3, 1)).astype(np.float32)
        patches, self.grid_hw = extract_patches(images, self.patch_size, self.stride)
        return patches

    def _reduce(self, flat: np.ndarray, fit: bool) -> np.ndarray:
        if self.pca_dim <= 0:
            self.pca = None
            return flat.astype(np.float32)
        if fit:
            dim = min(self.pca_dim, max(1, flat.shape[0] - 1), flat.shape[1])
            self.pca = TinyPCA(n_components=dim)
            return self.pca.fit_transform(flat).astype(np.float32)
        if self.pca is None:
            raise RuntimeError("Model is not fitted.")
        return self.pca.transform(flat).astype(np.float32)

    def fit(self, images: np.ndarray) -> None:
        self.image_hw = (int(images.shape[1]), int(images.shape[2]))
        maps = self._embed_maps(images)
        flat = maps.reshape(-1, maps.shape[-1])
        reduced = self._reduce(flat, fit=True)
        cap = self.max_memory
        if self.coreset_sampling_ratio is not None:
            cap = max(1, int(len(reduced) * float(self.coreset_sampling_ratio)))
        if reduced.shape[0] > cap:
            rng = np.random.default_rng(42)
            idx = rng.choice(reduced.shape[0], size=cap, replace=False)
            reduced = reduced[idx]
        self.memory_bank = reduced
        self.nn = NearestNeighbors(n_neighbors=self.n_neighbors, algorithm="brute")
        self.nn.fit(self.memory_bank)

    def _embed(self, images: np.ndarray) -> np.ndarray:
        maps = self._embed_maps(images)
        flat = maps.reshape(-1, maps.shape[-1])
        return self._reduce(flat, fit=False)

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.nn is None:
            raise RuntimeError("Model is not fitted.")
        n, height, width, _ = images.shape
        embedded = self._embed(images)
        distances, _ = self.nn.kneighbors(embedded)
        patch_scores = distances.mean(axis=1).reshape(n, *self.grid_hw)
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
            memory_bank=self.memory_bank,
            pca_mean=self.pca.mean_ if self.pca is not None else np.zeros(1, dtype=np.float32),
            pca_components=self.pca.components_
            if self.pca is not None
            else np.zeros((1, 1), dtype=np.float32),
            patch_size=np.array(self.patch_size),
            stride=np.array(self.stride),
            pca_dim=np.array(self.pca.n_components if self.pca is not None else self.pca_dim),
            n_neighbors=np.array(self.n_neighbors),
            max_memory=np.array(self.max_memory),
            backbone=np.array(self.backbone or ""),
            layers=np.array(self.layers),
            batch_size=np.array(self.batch_size),
            coreset_sampling_ratio=np.array(
                -1.0 if self.coreset_sampling_ratio is None else self.coreset_sampling_ratio
            ),
            image_threshold=np.array(self.image_threshold),
            pixel_threshold=np.array(self.pixel_threshold),
            image_hw=np.array(self.image_hw),
            grid_hw=np.array(self.grid_hw),
        )

    @classmethod
    def load(cls, path: Path) -> PatchCoreDetector:
        data = np.load(path, allow_pickle=False)
        backbone = str(data["backbone"]) if "backbone" in data.files else ""
        layers = tuple(str(x) for x in data["layers"].tolist()) if "layers" in data.files else None
        ratio = (
            float(data["coreset_sampling_ratio"])
            if "coreset_sampling_ratio" in data.files
            else -1.0
        )
        model = cls(
            patch_size=int(data["patch_size"]),
            stride=int(data["stride"]),
            pca_dim=int(data["pca_dim"]),
            max_memory=int(data["max_memory"]) if "max_memory" in data.files else 4000,
            n_neighbors=int(data["n_neighbors"]) if "n_neighbors" in data.files else 1,
            backbone=backbone or None,
            layers=layers,
            batch_size=int(data["batch_size"]) if "batch_size" in data.files else 8,
            coreset_sampling_ratio=None if ratio < 0 else ratio,
        )
        model.memory_bank = data["memory_bank"]
        pca_dim = int(data["pca_dim"])
        if pca_dim > 0 and data["pca_components"].shape[0] > 0 and data["pca_components"].size > 1:
            model.pca = TinyPCA(n_components=pca_dim)
            model.pca.mean_ = data["pca_mean"]
            model.pca.components_ = data["pca_components"]
        model.nn = NearestNeighbors(n_neighbors=model.n_neighbors, algorithm="brute")
        model.nn.fit(model.memory_bank)
        model.image_threshold = float(data["image_threshold"])
        model.pixel_threshold = float(data["pixel_threshold"])
        model.image_hw = tuple(int(x) for x in data["image_hw"])
        model.grid_hw = tuple(int(x) for x in data["grid_hw"])
        return model


def _upsample_grid(grid: np.ndarray, height: int, width: int) -> np.ndarray:
    grid_h, grid_w = grid.shape
    ys = (np.arange(height) / max(height - 1, 1) * (grid_h - 1)).astype(np.float32)
    xs = (np.arange(width) / max(width - 1, 1) * (grid_w - 1)).astype(np.float32)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.clip(y0 + 1, 0, grid_h - 1)
    x1 = np.clip(x0 + 1, 0, grid_w - 1)
    wy = ys - y0
    wx = xs - x0
    out = np.zeros((height, width), dtype=np.float32)
    for i, (a, b, wa) in enumerate(zip(y0, y1, wy, strict=True)):
        top = grid[a, x0] * (1 - wx) + grid[a, x1] * wx
        bot = grid[b, x0] * (1 - wx) + grid[b, x1] * wx
        out[i] = top * (1 - wa) + bot * wa
    return out
