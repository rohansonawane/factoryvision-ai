"""Inspection output schema. latency_ms is filled by the pipeline from a real timer."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Region(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    region_score: float
    area_px: int | None = None


class ModelInfo(BaseModel):
    name: str
    version: str


class InspectionResult(BaseModel):
    inspection_id: str
    category: str
    is_anomalous: bool
    anomaly_score: float
    threshold: float
    regions: list[Region] = Field(default_factory=list)
    model: ModelInfo
    possible_contributors: list[str] = Field(default_factory=list)
    requires_human_review: bool = True
    latency_ms: float
    decision: str = "REVIEW"
    explanation: str | None = None
    telemetry_source: str | None = None
    heatmap_png_b64: str | None = None
    overlay_png_b64: str | None = None
    mask_png_b64: str | None = None
    original_png_b64: str | None = None

    def to_public_dict(self, include_images: bool = True) -> dict[str, Any]:
        data = self.model_dump()
        if not include_images:
            for key in ("heatmap_png_b64", "overlay_png_b64", "mask_png_b64", "original_png_b64"):
                data.pop(key, None)
        return data
