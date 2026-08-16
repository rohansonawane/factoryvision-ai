"""Shared detector interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class AnomalyDetector(ABC):
    name: str = "base"
    version: str = "0.1.0"
    image_threshold: float = 0.5
    pixel_threshold: float = 0.5

    @abstractmethod
    def fit(self, images: np.ndarray) -> None:
        """Train on good (normal) images only. images: (N,H,W,3) float32 [0,1]."""

    @abstractmethod
    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (image_scores [N], heatmaps [N,H,W])."""

    @abstractmethod
    def save(self, path: Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> AnomalyDetector: ...

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "image_threshold": float(self.image_threshold),
            "pixel_threshold": float(self.pixel_threshold),
        }
