#!/usr/bin/env python3
"""Generate a tiny synthetic MVTec-like dataset. Not MVTec AD.

Categories: metal_nut, cable. Images are 64x64 RGB with pixel masks for defects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from factoryvision.data.analysis import analyze_dataset
from factoryvision.utils.io import save_json

IMAGE_SIZE = 64


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _save_rgb(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask * 255).astype(np.uint8)).save(path)


def metal_nut_good(rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
    cy = IMAGE_SIZE / 2 + rng.normal(0, 0.4)
    cx = IMAGE_SIZE / 2 + rng.normal(0, 0.4)
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    metal = 118 + 18 * np.sin(r / 2.4) + rng.normal(0, 3.5, r.shape)
    ring = (r > 18) & (r < 26)
    hole = r < 8
    metal = np.clip(metal, 0, 255)
    img = np.stack([metal, metal * 0.96, metal * 0.88], axis=-1)
    img[ring] = img[ring] * 0.72 + np.array([40, 40, 48])
    img[hole] = np.array([28, 28, 32]) + rng.normal(0, 2, size=(int(hole.sum()), 3))
    noise = rng.normal(0, 4.0, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def plant_scratch(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    out = Image.fromarray(img)
    mask = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    draw = ImageDraw.Draw(out)
    mdraw = ImageDraw.Draw(mask)
    x1 = int(rng.integers(8, 20))
    y1 = int(rng.integers(10, 50))
    x2 = int(rng.integers(44, 58))
    y2 = int(rng.integers(10, 50))
    color = (20, 18, 16) if rng.random() < 0.5 else (230, 220, 180)
    width = int(rng.integers(2, 4))
    draw.line((x1, y1, x2, y2), fill=color, width=width)
    mdraw.line((x1, y1, x2, y2), fill=255, width=width + 1)
    return np.asarray(out), (np.asarray(mask) > 0).astype(np.uint8)


def plant_hole(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    out = Image.fromarray(img)
    mask = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    draw = ImageDraw.Draw(out)
    mdraw = ImageDraw.Draw(mask)
    r = int(rng.integers(3, 6))
    cx = int(rng.integers(16, 48))
    cy = int(rng.integers(16, 48))
    bbox = (cx - r, cy - r, cx + r, cy + r)
    draw.ellipse(bbox, fill=(12, 12, 14))
    mdraw.ellipse(bbox, fill=255)
    return np.asarray(out), (np.asarray(mask) > 0).astype(np.uint8)


def cable_good(rng: np.random.Generator) -> np.ndarray:
    img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    img[:] = 36 + rng.normal(0, 2, size=img.shape)
    for i, color in enumerate([(180, 50, 40), (40, 90, 170), (40, 140, 70)]):
        y0 = 14 + i * 14 + int(rng.integers(-1, 2))
        img[y0 : y0 + 8, 4:60] = np.array(color) + rng.normal(0, 6, size=(8, 56, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def plant_break(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    out = img.copy()
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    y0 = int(rng.choice([14, 28, 42]))
    x0 = int(rng.integers(16, 40))
    w = int(rng.integers(6, 12))
    out[y0 : y0 + 8, x0 : x0 + w] = 28
    mask[y0 : y0 + 8, x0 : x0 + w] = 1
    return out, mask


def _write_split(
    root: Path,
    category: str,
    split: str,
    goods: list[np.ndarray],
    anoms: list[tuple[str, np.ndarray, np.ndarray]],
) -> None:
    for i, img in enumerate(goods):
        _save_rgb(root / category / split / "good" / f"{split}_good_{i:03d}.png", img)
    for i, (defect, img, mask) in enumerate(anoms):
        stem = f"{split}_{defect}_{i:03d}"
        _save_rgb(root / category / split / defect / f"{stem}.png", img)
        _save_mask(root / category / "ground_truth" / defect / f"{stem}_mask.png", mask)


def generate(root: Path, seed: int = 42) -> dict:
    rng = _rng(seed)
    counts = {
        "metal_nut": {
            "train_good": 96,
            "val_good": 16,
            "val_anom": 16,
            "test_good": 20,
            "test_anom": 20,
        },
        "cable": {
            "train_good": 72,
            "val_good": 12,
            "val_anom": 12,
            "test_good": 16,
            "test_anom": 16,
        },
    }

    def make_goods(fn, n):
        return [fn(rng) for _ in range(n)]

    def make_anoms_nut(n):
        out = []
        for i in range(n):
            base = metal_nut_good(rng)
            if i % 2 == 0:
                img, mask = plant_scratch(base, rng)
                out.append(("scratch", img, mask))
            else:
                img, mask = plant_hole(base, rng)
                out.append(("hole", img, mask))
        return out

    def make_anoms_cable(n):
        return [("break", *plant_break(cable_good(rng), rng)) for _ in range(n)]

    nut = counts["metal_nut"]
    _write_split(
        root,
        "metal_nut",
        "train",
        make_goods(metal_nut_good, nut["train_good"]),
        [],
    )
    _write_split(
        root,
        "metal_nut",
        "val",
        make_goods(metal_nut_good, nut["val_good"]),
        make_anoms_nut(nut["val_anom"]),
    )
    _write_split(
        root,
        "metal_nut",
        "test",
        make_goods(metal_nut_good, nut["test_good"]),
        make_anoms_nut(nut["test_anom"]),
    )

    cab = counts["cable"]
    _write_split(root, "cable", "train", make_goods(cable_good, cab["train_good"]), [])
    _write_split(
        root,
        "cable",
        "val",
        make_goods(cable_good, cab["val_good"]),
        make_anoms_cable(cab["val_anom"]),
    )
    _write_split(
        root,
        "cable",
        "test",
        make_goods(cable_good, cab["test_good"]),
        make_anoms_cable(cab["test_anom"]),
    )

    meta = {
        "generated": True,
        "seed": seed,
        "image_size": IMAGE_SIZE,
        "layout": "MVTec-like (train/good, val/test good+defects, ground_truth masks)",
        "not_mvtec": True,
        "counts_requested": counts,
    }
    save_json(root / "generator_meta.json", meta)
    return meta


def copy_docs_samples(root: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    picks = [
        root / "metal_nut" / "train" / "good" / "train_good_000.png",
        root / "metal_nut" / "test" / "scratch" / "test_scratch_000.png",
        root / "metal_nut" / "ground_truth" / "scratch" / "test_scratch_000_mask.png",
        root / "cable" / "train" / "good" / "train_good_000.png",
        root / "cable" / "test" / "break" / "test_break_000.png",
    ]
    for src in picks:
        if src.exists():
            Image.open(src).save(dest / f"{src.parent.parent.parent.name}_{src.name}")


def write_fixtures(fixture_dir: Path, root: Path) -> None:
    fixture_dir.mkdir(parents=True, exist_ok=True)
    for name, src in [
        ("good_metal_nut.png", root / "metal_nut" / "train" / "good" / "train_good_000.png"),
        ("scratch_metal_nut.png", root / "metal_nut" / "test" / "scratch" / "test_scratch_000.png"),
        ("break_cable.png", root / "cable" / "test" / "break" / "test_break_000.png"),
    ]:
        if src.exists():
            Image.open(src).save(fixture_dir / name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate tiny synthetic inspection images.")
    parser.add_argument("--output", type=Path, default=Path("data/toy"))
    parser.add_argument("--docs-samples", type=Path, default=Path("docs/assets/data_samples"))
    parser.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    generate(args.output, seed=args.seed)
    report = analyze_dataset(args.output, output_json=Path("artifacts/dataset_analysis.json"))
    copy_docs_samples(args.output, args.docs_samples)
    write_fixtures(args.fixtures, args.output)
    print(json.dumps({"ok": True, "overall": report["overall"]}, indent=2))


if __name__ == "__main__":
    main()
