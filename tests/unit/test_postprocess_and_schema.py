from __future__ import annotations

import numpy as np

from factoryvision.evaluation.localization import binarize_heatmap, extract_regions
from factoryvision.inference.postprocess import colormap, overlay
from factoryvision.inference.schema import InspectionResult, ModelInfo, Region


def test_extract_regions_from_blob() -> None:
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[5:12, 8:20] = 1
    heat = np.zeros((32, 32), dtype=np.float32)
    heat[5:12, 8:20] = 0.9
    regions = extract_regions(mask, heat, min_area=4)
    assert len(regions) == 1
    r = regions[0]
    assert r["x1"] == 8 and r["y1"] == 5
    assert r["x2"] == 19 and r["y2"] == 11
    assert abs(r["region_score"] - 0.9) < 1e-5


def test_tiny_components_filtered() -> None:
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[0, 0] = 1
    heat = np.ones((16, 16), dtype=np.float32)
    assert extract_regions(mask, heat, min_area=4) == []


def test_binarize() -> None:
    heat = np.array([[0.1, 0.8], [0.4, 0.9]], dtype=np.float32)
    out = binarize_heatmap(heat, 0.5)
    assert out.tolist() == [[0, 1], [0, 1]]


def test_colormap_and_overlay_shapes() -> None:
    image = np.ones((16, 16, 3), dtype=np.float32) * 0.4
    heat = np.linspace(0, 1, 16 * 16, dtype=np.float32).reshape(16, 16)
    cm = colormap(heat)
    ov = overlay(image, heat)
    assert cm.shape == (16, 16, 3)
    assert ov.shape == (16, 16, 3)


def test_output_schema_roundtrip() -> None:
    result = InspectionResult(
        inspection_id="abc",
        category="metal_nut",
        is_anomalous=True,
        anomaly_score=0.91,
        threshold=0.63,
        regions=[Region(x1=1, y1=2, x2=3, y2=4, region_score=0.94, area_px=9)],
        model=ModelInfo(name="patchcore", version="0.1.0"),
        possible_contributors=[],
        requires_human_review=True,
        latency_ms=12.5,
        decision="REVIEW",
    )
    data = result.to_public_dict(include_images=False)
    assert data["inspection_id"] == "abc"
    assert data["regions"][0]["x1"] == 1
    assert "heatmap_png_b64" not in data or data["heatmap_png_b64"] is None
    InspectionResult.model_validate(result.model_dump())
