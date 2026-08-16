from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from factoryvision.data.prepare import prepare_mvtec


def _write_rgb(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((16, 16, 3), color, dtype=np.uint8)).save(path)


def _write_mask(path: Path, on: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((16, 16), 255 if on else 0, dtype=np.uint8)).save(path)


def test_prepare_mvtec_holds_out_val(tmp_path: Path) -> None:
    src = tmp_path / "mvtec" / "metal_nut"
    for i in range(4):
        _write_rgb(src / "train" / "good" / f"{i:03d}.png", (120, 120, 120))
    for i in range(6):
        _write_rgb(src / "test" / "good" / f"{i:03d}.png", (118, 118, 118))
    for i in range(6):
        _write_rgb(src / "test" / "scratch" / f"{i:03d}.png", (20, 20, 20))
        _write_mask(src / "ground_truth" / "scratch" / f"{i:03d}_mask.png", True)

    dst = tmp_path / "prepared"
    report = prepare_mvtec(src.parent, dst, val_fraction=0.2, seed=42, categories=["metal_nut"])
    assert report["categories"][0]["train_good"] == 4
    assert (dst / "metal_nut" / "val" / "good").exists()
    assert (dst / "metal_nut" / "test" / "scratch").exists()
    val_n = len(list((dst / "metal_nut" / "val").rglob("*.png")))
    test_n = len(list((dst / "metal_nut" / "test").rglob("*.png")))
    assert val_n >= 1
    assert test_n >= 1
    assert val_n + test_n == 12
    masks = list((dst / "metal_nut" / "ground_truth").rglob("*_mask.png"))
    assert masks
