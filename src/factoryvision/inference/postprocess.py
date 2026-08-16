"""Heatmaps, overlays, and encoded PNG payloads."""

from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def smooth_heatmaps(heatmaps: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Blur anomaly maps so pixel thresholds align better with defect masks."""
    if sigma <= 0:
        return heatmaps
    out = np.empty_like(heatmaps, dtype=np.float32)
    for i in range(heatmaps.shape[0]):
        out[i] = gaussian_filter(heatmaps[i].astype(np.float32), sigma=sigma)
    return out


def to_uint8_image(image: np.ndarray) -> Image.Image:
    arr = np.clip(image * 255.0 if image.max() <= 1.0 + 1e-6 else image, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def colormap(heatmap: np.ndarray) -> np.ndarray:
    """Simple turbo-like 1D colormap without matplotlib."""
    x = heatmap.astype(np.float32)
    x = x - x.min()
    denom = x.max() - x.min()
    if denom < 1e-8:
        x = np.zeros_like(x)
    else:
        x = x / denom
    r = np.clip(1.5 * x, 0, 1)
    g = np.clip(1.5 * x - 0.3, 0, 1)
    b = np.clip(1.0 - 1.2 * x, 0, 1)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255).astype(np.uint8)


def overlay(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    base = np.asarray(to_uint8_image(image).convert("RGB"), dtype=np.float32)
    heat = colormap(heatmap).astype(np.float32)
    mixed = (1.0 - alpha) * base + alpha * heat
    return np.clip(mixed, 0, 255).astype(np.uint8)


def encode_png_b64(image: Image.Image | np.ndarray) -> str:
    if isinstance(image, np.ndarray):
        image = (
            to_uint8_image(image)
            if image.ndim == 2 or image.shape[-1] == 3
            else Image.fromarray(image)
        )
    buf = BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
