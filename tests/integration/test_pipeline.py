from __future__ import annotations

import numpy as np
from PIL import Image

from factoryvision.inference.pipeline import InspectionPipeline, preprocess
from factoryvision.models.patchcore import PatchCoreDetector


def test_pipeline_end_to_end_in_process(
    tiny_detector: PatchCoreDetector, rgb_image: Image.Image
) -> None:
    arr = preprocess(rgb_image, 32)
    assert arr.shape == (32, 32, 3)
    pipeline = InspectionPipeline(tiny_detector, category="metal_nut", image_size=32)
    result = pipeline.inspect_array(arr, include_images=True)
    assert result.category == "metal_nut"
    assert result.model.name == "patchcore"
    assert result.latency_ms >= 0
    assert result.heatmap_png_b64
    assert result.overlay_png_b64
    assert result.mask_png_b64
    assert result.original_png_b64
    assert isinstance(result.is_anomalous, bool)


def test_detector_scores_defect_higher() -> None:
    rng = np.random.default_rng(1)
    good = rng.normal(0.5, 0.02, size=(16, 32, 32, 3)).clip(0, 1).astype(np.float32)
    model = PatchCoreDetector(patch_size=8, stride=8, pca_dim=8, max_memory=400)
    model.fit(good)
    probe_good = rng.normal(0.5, 0.02, size=(4, 32, 32, 3)).clip(0, 1).astype(np.float32)
    probe_bad = probe_good.copy()
    probe_bad[:, 10:18, 10:22] = 0.0
    s_good, _ = model.predict(probe_good)
    s_bad, _ = model.predict(probe_bad)
    assert float(s_bad.mean()) > float(s_good.mean())
