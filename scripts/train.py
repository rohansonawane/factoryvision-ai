#!/usr/bin/env python3
"""Train PatchCore, PaDiM, and the conv autoencoder on the toy set (good images only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from factoryvision.data.dataset import list_categories, load_split
from factoryvision.models.registry import build_detector
from factoryvision.training.thresholds import choose_image_threshold, choose_pixel_threshold
from factoryvision.utils.device import device_name
from factoryvision.utils.io import load_yaml, save_json
from factoryvision.utils.logging import get_logger

logger = get_logger("factoryvision.train")


def train(config_path: Path) -> dict:
    cfg = load_yaml(config_path)
    data_root = Path(cfg["data_root"])
    models_dir = Path(cfg["models_dir"])
    artifacts = Path(cfg["artifacts_dir"])
    image_size = int(cfg["image_size"])
    categories = cfg.get("categories") or list_categories(data_root)
    primary = categories[0]
    train_split = load_split(data_root, primary, "train", image_size=image_size)
    val_split = load_split(data_root, primary, "val", image_size=image_size)

    # Concatenate all categories' train-good for a single smoke model per method.
    import numpy as np

    train_images = [train_split.images]
    val_images = [val_split.images]
    val_labels = [val_split.labels]
    val_masks = [val_split.masks]
    for category in categories[1:]:
        tr = load_split(data_root, category, "train", image_size=image_size)
        va = load_split(data_root, category, "val", image_size=image_size)
        train_images.append(tr.images)
        val_images.append(va.images)
        val_labels.append(va.labels)
        val_masks.append(va.masks)
    x_train = np.concatenate(train_images, axis=0)
    x_val = np.concatenate(val_images, axis=0)
    y_val = np.concatenate(val_labels, axis=0)
    m_val = np.concatenate(val_masks, axis=0)

    thresholds: dict = {
        "procedure": {
            "split": "val",
            "image": cfg["threshold"]["image"],
            "pixel": cfg["threshold"]["pixel"],
            "note": "Thresholds are chosen on validation only. Test is untouched until evaluate.py.",
        },
        "device": device_name(),
        "models": {},
    }
    index = {
        "image_size": image_size,
        "default_category": primary,
        "categories": categories,
        "device": device_name(),
        "models": {},
    }

    for name, params in cfg["methods"].items():
        logger.info("Training %s on %s good images", name, len(x_train))
        detector = build_detector(name, **params)
        detector.fit(x_train)
        scores, heatmaps = detector.predict(x_val)
        img_th = choose_image_threshold(y_val, scores)
        pix_th = choose_pixel_threshold(m_val, heatmaps)
        detector.image_threshold = float(img_th["threshold"])
        detector.pixel_threshold = float(pix_th["threshold"])
        suffix = ".pt" if name == "autoencoder" else ".npz"
        path = models_dir / f"{name}{suffix}"
        detector.save(path)
        thresholds["models"][name] = {
            "image": img_th,
            "pixel": pix_th,
            "path": str(path),
            "bytes": path.stat().st_size,
        }
        index["models"][name] = {
            "path": str(path),
            "image_threshold": detector.image_threshold,
            "pixel_threshold": detector.pixel_threshold,
            "bytes": path.stat().st_size,
        }
        extra = {}
        if name == "autoencoder" and getattr(detector, "train_loss_history", None):
            extra["final_train_mse"] = detector.train_loss_history[-1]
        logger.info("Saved %s (%s bytes) extra=%s", path, path.stat().st_size, extra)

    save_json(artifacts / "thresholds.json", thresholds)
    save_json(models_dir / "index.json", index)
    return index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/local/smoke.yaml"))
    args = parser.parse_args()
    index = train(args.config)
    print(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
