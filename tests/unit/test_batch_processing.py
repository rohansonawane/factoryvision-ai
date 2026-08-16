from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from factoryvision.inference.batch import CSV_FIELDS, inspect_directory
from factoryvision.inference.pipeline import InspectionPipeline
from factoryvision.models.patchcore import PatchCoreDetector


def test_batch_csv(tmp_path: Path, tiny_detector: PatchCoreDetector) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    for i in range(3):
        Image.fromarray(np.full((32, 32, 3), 80 + i, dtype=np.uint8)).save(inp / f"img_{i}.png")
    pipeline = InspectionPipeline(tiny_detector, category="metal_nut", image_size=32)
    out = tmp_path / "inspection_results.csv"
    results = inspect_directory(pipeline, inp, out)
    assert len(results) == 3
    text = out.read_text(encoding="utf-8")
    header = text.splitlines()[0].split(",")
    assert header == CSV_FIELDS
    for result in results:
        assert result.latency_ms >= 0
        assert result.model.name == "patchcore"
