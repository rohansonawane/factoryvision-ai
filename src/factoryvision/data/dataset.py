"""Load the generated toy MVTec-like layout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Sample:
    path: Path
    category: str
    split: str
    is_anomalous: bool
    defect_type: str
    mask_path: Path | None


@dataclass
class ToySplit:
    category: str
    split: str
    images: np.ndarray
    masks: np.ndarray
    labels: np.ndarray
    paths: list[str]
    defect_types: list[str]


def list_categories(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def _iter_samples(root: Path, category: str, split: str) -> list[Sample]:
    cat_dir = root / category / split
    samples: list[Sample] = []
    if not cat_dir.exists():
        return samples
    for sub in sorted(cat_dir.iterdir()):
        if not sub.is_dir():
            continue
        defect = sub.name
        is_anomalous = defect != "good"
        mask_root = root / category / "ground_truth" / defect if is_anomalous else None
        images = sorted(
            p
            for p in sub.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        )
        for img_path in images:
            mask_path = None
            if is_anomalous and mask_root is not None:
                for name in (
                    f"{img_path.stem}_mask.png",
                    f"{img_path.stem}_mask{img_path.suffix}",
                    img_path.name,
                ):
                    candidate = mask_root / name
                    if candidate.exists():
                        mask_path = candidate
                        break
                if mask_path is None:
                    matches = sorted(mask_root.glob(f"{img_path.stem}*"))
                    mask_path = matches[0] if matches else None
            samples.append(
                Sample(
                    path=img_path,
                    category=category,
                    split=split,
                    is_anomalous=is_anomalous,
                    defect_type=defect,
                    mask_path=mask_path,
                )
            )
    return samples


def load_split(root: Path, category: str, split: str, image_size: int = 64) -> ToySplit:
    samples = _iter_samples(root, category, split)
    if not samples:
        raise FileNotFoundError(f"No samples in {root / category / split}")
    images = []
    masks = []
    labels = []
    paths = []
    defects = []
    for sample in samples:
        img = (
            Image.open(sample.path)
            .convert("RGB")
            .resize((image_size, image_size), Image.Resampling.BILINEAR)
        )
        arr = np.asarray(img, dtype=np.float32) / 255.0
        images.append(arr)
        if sample.mask_path is not None:
            mask = (
                Image.open(sample.mask_path)
                .convert("L")
                .resize((image_size, image_size), Image.Resampling.NEAREST)
            )
            masks.append((np.asarray(mask) > 127).astype(np.uint8))
        else:
            masks.append(np.zeros((image_size, image_size), dtype=np.uint8))
        labels.append(1 if sample.is_anomalous else 0)
        paths.append(str(sample.path))
        defects.append(sample.defect_type)
    return ToySplit(
        category=category,
        split=split,
        images=np.stack(images, axis=0),
        masks=np.stack(masks, axis=0),
        labels=np.asarray(labels, dtype=np.int32),
        paths=paths,
        defect_types=defects,
    )
