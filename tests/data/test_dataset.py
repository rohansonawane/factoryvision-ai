from __future__ import annotations

from pathlib import Path

from factoryvision.data.analysis import analyze_dataset
from factoryvision.data.dataset import list_categories, load_split


def test_toy_layout_if_present() -> None:
    root = Path("data/toy")
    if not root.exists():
        return
    cats = list_categories(root)
    assert "metal_nut" in cats
    split = load_split(root, "metal_nut", "test", image_size=64)
    assert split.images.ndim == 4
    assert split.masks.shape[:3] == split.images.shape[:3]
    assert set(split.labels.tolist()) <= {0, 1}
    report = analyze_dataset(root)
    assert report["generated"] is True
    assert report["overall"]["pixel_masks"] > 0
