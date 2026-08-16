"""Resolve detector files from models/index.json (combined or per-category)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def category_meta(model_meta: dict[str, Any], category: str | None = None) -> dict[str, Any]:
    by_cat = model_meta.get("by_category") or {}
    if category and category in by_cat:
        return by_cat[category]
    return model_meta


def detector_path(model_meta: dict[str, Any], category: str | None = None) -> Path:
    return Path(category_meta(model_meta, category)["path"])
