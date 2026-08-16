"""Image → model → score + heatmap + mask + regions. Core pass/fail from the detector only."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from factoryvision.evaluation.localization import binarize_heatmap, extract_regions
from factoryvision.inference.postprocess import encode_png_b64, overlay, to_uint8_image
from factoryvision.inference.schema import InspectionResult, ModelInfo, Region
from factoryvision.models.base import AnomalyDetector
from factoryvision.utils.logging import new_request_id


def preprocess(image: Image.Image, size: int) -> np.ndarray:
    resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


class InspectionPipeline:
    def __init__(self, detector: AnomalyDetector, category: str, image_size: int = 64) -> None:
        self.detector = detector
        self.category = category
        self.image_size = image_size

    def inspect_array(
        self,
        image: np.ndarray,
        include_images: bool = True,
        original: Image.Image | None = None,
    ) -> InspectionResult:
        t0 = time.perf_counter()
        batch = image[None, ...] if image.ndim == 3 else image
        scores, heatmaps = self.detector.predict(batch.astype(np.float32))
        score = float(scores[0])
        heatmap = heatmaps[0]
        threshold = float(self.detector.image_threshold)
        is_anomalous = score >= threshold
        mask = binarize_heatmap(heatmap, float(self.detector.pixel_threshold))
        regions = [Region.model_validate(r) for r in extract_regions(mask, heatmap)]
        # Ambiguous band around the image threshold always needs a person.
        band = 0.05 * max(abs(threshold), 1e-6)
        requires_review = bool(is_anomalous or abs(score - threshold) <= band)
        decision = "REVIEW" if requires_review else "PASS"
        latency_ms = (time.perf_counter() - t0) * 1000.0
        result = InspectionResult(
            inspection_id=new_request_id(),
            category=self.category,
            is_anomalous=is_anomalous,
            anomaly_score=score,
            threshold=threshold,
            regions=regions,
            model=ModelInfo(name=self.detector.name, version=self.detector.version),
            possible_contributors=[],
            requires_human_review=requires_review,
            latency_ms=round(latency_ms, 3),
            decision=decision,
        )
        if include_images:
            vis = batch[0]
            orig_img = (
                original.convert("RGB").resize((self.image_size, self.image_size))
                if original
                else to_uint8_image(vis)
            )
            result.original_png_b64 = encode_png_b64(orig_img)
            result.heatmap_png_b64 = encode_png_b64(Image.fromarray(_heat_gray(heatmap)))
            result.overlay_png_b64 = encode_png_b64(overlay(vis, heatmap))
            result.mask_png_b64 = encode_png_b64(Image.fromarray(mask * 255))
        return result

    def inspect_pil(self, image: Image.Image, include_images: bool = True) -> InspectionResult:
        arr = preprocess(image, self.image_size)
        return self.inspect_array(arr, include_images=include_images, original=image)


def _heat_gray(heatmap: np.ndarray) -> np.ndarray:
    x = heatmap.astype(np.float32)
    x = x - x.min()
    denom = x.max() + 1e-8
    return np.clip(x / denom * 255.0, 0, 255).astype(np.uint8)


def model_file_size_bytes(path: Path) -> int:
    return int(path.stat().st_size) if path.exists() else 0
