"""Turn official MVTec AD (train/good + test) into train/val/test with masks.

MVTec has no validation split. We hold out `val_fraction` of the official test
set (good + defects, stratified by folder, seed 42) so F1 thresholds are not
fit on the locked test images. AUROC is still reported on the remaining test
split only.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from factoryvision.data.dataset import list_categories

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _image_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    return sorted(files)


def _mask_for(src_cat: Path, defect: str, image: Path) -> Path | None:
    gt = src_cat / "ground_truth" / defect
    if not gt.is_dir():
        return None
    for name in (f"{image.stem}_mask.png", f"{image.stem}_mask{image.suffix}", image.name):
        candidate = gt / name
        if candidate.exists():
            return candidate
    matches = list(gt.glob(f"{image.stem}*"))
    return matches[0] if matches else None


def _copy_file(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def prepare_category(
    src_cat: Path,
    dst_cat: Path,
    val_fraction: float,
    rng: np.random.Generator,
) -> dict:
    train_good = _image_files(src_cat / "train" / "good")
    if not train_good:
        raise FileNotFoundError(f"No train/good images in {src_cat}")
    if not (src_cat / "test").is_dir():
        raise FileNotFoundError(f"No test/ directory in {src_cat}")

    if dst_cat.exists():
        shutil.rmtree(dst_cat)
    counts = {"train_good": 0, "val": 0, "test": 0, "masks": 0}

    for image in train_good:
        _copy_file(image, dst_cat / "train" / "good" / image.name)
        counts["train_good"] += 1

    test_root = src_cat / "test"
    for sub in sorted(p for p in test_root.iterdir() if p.is_dir()):
        files = _image_files(sub)
        if not files:
            continue
        n_val = int(round(len(files) * val_fraction))
        if len(files) >= 2:
            n_val = min(max(n_val, 1), len(files) - 1)
        else:
            n_val = 0
        order = rng.permutation(len(files))
        val_idx = set(order[:n_val].tolist())
        defect = sub.name
        for i, image in enumerate(files):
            split = "val" if i in val_idx else "test"
            _copy_file(image, dst_cat / split / defect / image.name)
            counts[split] += 1
            if defect != "good":
                mask = _mask_for(src_cat, defect, image)
                if mask is not None:
                    dest_mask = dst_cat / "ground_truth" / defect / f"{image.stem}_mask.png"
                    _copy_file(mask, dest_mask)
                    counts["masks"] += 1
    return {"category": src_cat.name, **counts}


def prepare_mvtec(
    src: Path,
    dst: Path,
    val_fraction: float = 0.2,
    seed: int = 42,
    categories: list[str] | None = None,
) -> dict:
    if not 0.0 < val_fraction < 0.5:
        raise ValueError("val_fraction must be in (0, 0.5) so a test split remains")
    src = src.resolve()
    dst = dst.resolve()
    available = list_categories(src)
    if not available:
        raise FileNotFoundError(f"No MVTec categories under {src}")
    selected = categories or available
    missing = [c for c in selected if c not in available]
    if missing:
        raise FileNotFoundError(f"Categories not found in {src}: {missing}")
    rng = np.random.default_rng(seed)
    dst.mkdir(parents=True, exist_ok=True)
    reports = []
    for name in selected:
        reports.append(prepare_category(src / name, dst / name, val_fraction, rng))
    return {
        "source": str(src),
        "destination": str(dst),
        "val_fraction": val_fraction,
        "seed": seed,
        "note": (
            "Validation is a seeded hold-out of the official MVTec test set. "
            "Do not compare F1 to papers that threshold on the full test split. "
            "Image AUROC on the remaining test images is the primary quality number."
        ),
        "categories": reports,
    }
