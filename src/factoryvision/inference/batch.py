"""Directory batch inspection → CSV."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image

from factoryvision.inference.pipeline import InspectionPipeline
from factoryvision.inference.schema import InspectionResult

CSV_FIELDS = [
    "filename",
    "category",
    "anomaly_score",
    "decision",
    "is_anomalous",
    "model",
    "latency_ms",
    "inspection_id",
]


def inspect_directory(
    pipeline: InspectionPipeline,
    input_dir: Path,
    output_csv: Path,
) -> list[InspectionResult]:
    results: list[InspectionResult] = []
    paths = sorted(p for p in input_dir.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    for path in paths:
        with Image.open(path) as img:
            result = pipeline.inspect_pil(img, include_images=False)
        results.append(result)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for path, result in zip(paths, results, strict=True):
            writer.writerow(
                {
                    "filename": path.name,
                    "category": result.category,
                    "anomaly_score": f"{result.anomaly_score:.6f}",
                    "decision": result.decision,
                    "is_anomalous": result.is_anomalous,
                    "model": result.model.name,
                    "latency_ms": f"{result.latency_ms:.3f}",
                    "inspection_id": result.inspection_id,
                }
            )
    return results
