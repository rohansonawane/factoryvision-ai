#!/usr/bin/env python3
"""Train PatchCore, PaDiM, and the conv autoencoder on good images only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from factoryvision.data.dataset import list_categories, load_split
from factoryvision.models.registry import build_detector
from factoryvision.training.thresholds import choose_image_threshold, choose_pixel_threshold
from factoryvision.utils.device import apply_device_config, device_name
from factoryvision.utils.io import load_yaml, save_json
from factoryvision.utils.logging import get_logger

logger = get_logger("factoryvision.train")


def _stack_splits(data_root: Path, categories: list[str], split: str, image_size: int):
    parts = [
        load_split(data_root, category, split, image_size=image_size) for category in categories
    ]
    return (
        np.concatenate([p.images for p in parts], axis=0),
        np.concatenate([p.labels for p in parts], axis=0),
        np.concatenate([p.masks for p in parts], axis=0),
    )


def _fit_one(
    name: str,
    params: dict,
    x_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    m_val: np.ndarray,
    dest: Path,
) -> dict:
    logger.info("Training %s on %s good images -> %s", name, len(x_train), dest)
    detector = build_detector(name, **params)
    detector.fit(x_train)
    scores, heatmaps = detector.predict(x_val)
    img_th = choose_image_threshold(y_val, scores)
    pix_th = choose_pixel_threshold(m_val, heatmaps)
    detector.image_threshold = float(img_th["threshold"])
    detector.pixel_threshold = float(pix_th["threshold"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    detector.save(dest)
    extra = {}
    if name == "autoencoder" and getattr(detector, "train_loss_history", None):
        extra["final_train_mse"] = detector.train_loss_history[-1]
    logger.info("Saved %s (%s bytes) extra=%s", dest, dest.stat().st_size, extra)
    return {
        "path": str(dest),
        "bytes": dest.stat().st_size,
        "image_threshold": detector.image_threshold,
        "pixel_threshold": detector.pixel_threshold,
        "image": img_th,
        "pixel": pix_th,
        "extra": extra,
    }


def _suffix(name: str) -> str:
    return ".pt" if name == "autoencoder" else ".npz"


def train(config_path: Path) -> dict:
    cfg = load_yaml(config_path)
    apply_device_config(cfg)
    data_root = Path(cfg["data_root"])
    models_dir = Path(cfg["models_dir"])
    artifacts = Path(cfg["artifacts_dir"])
    image_size = int(cfg["image_size"])
    categories = cfg.get("categories") or list_categories(data_root)
    if not categories:
        raise FileNotFoundError(f"No categories under {data_root}")
    train_mode = str(cfg.get("train_mode", "combined"))
    primary = categories[0]
    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)

    thresholds: dict = {
        "procedure": {
            "split": "val",
            "image": cfg["threshold"]["image"],
            "pixel": cfg["threshold"]["pixel"],
            "note": "Thresholds are chosen on validation only. Test is untouched until evaluate.py.",
            "train_mode": train_mode,
        },
        "device": device_name(),
        "dataset": str(data_root),
        "models": {},
    }
    index = {
        "image_size": image_size,
        "default_category": primary,
        "categories": categories,
        "device": device_name(),
        "train_mode": train_mode,
        "data_root": str(data_root),
        "dataset_kind": cfg.get("dataset_kind", "toy"),
        "models": {},
    }

    for name, params in cfg["methods"].items():
        if train_mode == "per_category":
            by_category = {}
            for category in categories:
                train_split = load_split(data_root, category, "train", image_size=image_size)
                val_split = load_split(data_root, category, "val", image_size=image_size)
                dest = models_dir / f"{name}_{category}{_suffix(name)}"
                fitted = _fit_one(
                    name,
                    params,
                    train_split.images,
                    val_split.images,
                    val_split.labels,
                    val_split.masks,
                    dest,
                )
                by_category[category] = fitted
                thresholds["models"].setdefault(name, {})[category] = {
                    "image": fitted["image"],
                    "pixel": fitted["pixel"],
                    "path": fitted["path"],
                    "bytes": fitted["bytes"],
                }
            default_meta = by_category[primary]
            index["models"][name] = {
                "path": default_meta["path"],
                "image_threshold": default_meta["image_threshold"],
                "pixel_threshold": default_meta["pixel_threshold"],
                "bytes": default_meta["bytes"],
                "by_category": {
                    cat: {
                        "path": meta["path"],
                        "image_threshold": meta["image_threshold"],
                        "pixel_threshold": meta["pixel_threshold"],
                        "bytes": meta["bytes"],
                    }
                    for cat, meta in by_category.items()
                },
            }
        else:
            x_train, _, _ = _stack_splits(data_root, categories, "train", image_size)
            x_val, y_val, m_val = _stack_splits(data_root, categories, "val", image_size)
            dest = models_dir / f"{name}{_suffix(name)}"
            fitted = _fit_one(name, params, x_train, x_val, y_val, m_val, dest)
            thresholds["models"][name] = {
                "image": fitted["image"],
                "pixel": fitted["pixel"],
                "path": fitted["path"],
                "bytes": fitted["bytes"],
            }
            index["models"][name] = {
                "path": fitted["path"],
                "image_threshold": fitted["image_threshold"],
                "pixel_threshold": fitted["pixel_threshold"],
                "bytes": fitted["bytes"],
            }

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
