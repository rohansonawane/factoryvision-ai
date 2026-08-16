from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from factoryvision.models.patchcore import PatchCoreDetector


@pytest.fixture
def rgb_image() -> Image.Image:
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:, :] = (120, 118, 110)
    arr[8:12, 4:28] = (20, 20, 20)
    return Image.fromarray(arr)


@pytest.fixture
def png_bytes(rgb_image: Image.Image) -> bytes:
    buf = io.BytesIO()
    rgb_image.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def tiny_detector(tmp_path: Path) -> PatchCoreDetector:
    rng = np.random.default_rng(0)
    good = rng.normal(0.5, 0.02, size=(12, 32, 32, 3)).clip(0, 1).astype(np.float32)
    model = PatchCoreDetector(patch_size=8, stride=8, pca_dim=8, max_memory=200)
    model.fit(good)
    model.image_threshold = 0.1
    model.pixel_threshold = 0.05
    path = tmp_path / "patchcore.npz"
    model.save(path)
    return PatchCoreDetector.load(path)
