#!/usr/bin/env python3
"""Evaluate trained detectors on the held-out test split. Writes artifacts, never invents metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from factoryvision.data.dataset import load_split
from factoryvision.evaluation.metrics import image_metrics, pixel_metrics
from factoryvision.models.paths import detector_path
from factoryvision.models.registry import load_detector
from factoryvision.utils.device import apply_device_config
from factoryvision.utils.io import load_json, load_yaml, save_json


def _mean_metric(cat_reports: dict, group: str, key: str) -> float | None:
    vals = []
    for blob in cat_reports.values():
        value = blob[group][key]
        if value is not None:
            vals.append(float(value))
    return float(np.mean(vals)) if vals else None


def evaluate(config_path: Path) -> dict:
    cfg = load_yaml(config_path)
    apply_device_config(cfg)
    data_root = Path(cfg["data_root"])
    models_dir = Path(cfg["models_dir"])
    artifacts = Path(cfg["artifacts_dir"])
    image_size = int(cfg["image_size"])
    index = load_json(models_dir / "index.json")
    categories = index.get("categories") or cfg["categories"]
    dataset_kind = cfg.get("dataset_kind", index.get("dataset_kind", "toy"))

    rows: list[dict] = []
    per_model: dict = {}

    for name, meta in index["models"].items():
        cat_reports = {}
        all_scores = []
        all_labels = []
        all_heat = []
        all_masks = []
        total_bytes = 0
        for category in categories:
            detector = load_detector(name, detector_path(meta, category))
            split = load_split(data_root, category, "test", image_size=image_size)
            scores, heatmaps = detector.predict(split.images)
            img = image_metrics(split.labels, scores, detector.image_threshold)
            pix = pixel_metrics(split.masks, heatmaps, detector.pixel_threshold)
            cat_reports[category] = {"image": img, "pixel": pix}
            all_scores.append(scores)
            all_labels.append(split.labels)
            all_heat.append(heatmaps)
            all_masks.append(split.masks)
            model_bytes = int(detector_path(meta, category).stat().st_size)
            total_bytes += model_bytes
            rows.append(
                {
                    "model": name,
                    "category": category,
                    "split": "test",
                    "image_auroc": img["auroc"],
                    "image_auprc": img["auprc"],
                    "image_f1": img["f1"],
                    "image_precision": img["precision"],
                    "image_recall": img["recall"],
                    "image_threshold": img["threshold"],
                    "pixel_auroc": pix["pixel_auroc"],
                    "pixel_f1": pix["pixel_f1"],
                    "n_test": img["n"],
                    "model_bytes": model_bytes,
                }
            )
        if meta.get("by_category"):
            overall_img = {
                "auroc": _mean_metric(cat_reports, "image", "auroc"),
                "auprc": _mean_metric(cat_reports, "image", "auprc"),
                "f1": _mean_metric(cat_reports, "image", "f1"),
                "precision": _mean_metric(cat_reports, "image", "precision"),
                "recall": _mean_metric(cat_reports, "image", "recall"),
                "threshold": None,
                "n": int(sum(blob["image"]["n"] for blob in cat_reports.values())),
                "aggregation": "unweighted_mean_over_categories",
            }
            overall_pix = {
                "pixel_auroc": _mean_metric(cat_reports, "pixel", "pixel_auroc"),
                "pixel_f1": _mean_metric(cat_reports, "pixel", "pixel_f1"),
                "aggregation": "unweighted_mean_over_categories",
            }
            first_th = next(iter(meta["by_category"].values()))
            image_th = first_th.get("image_threshold")
            pixel_th = first_th.get("pixel_threshold")
        else:
            y = np.concatenate(all_labels)
            s = np.concatenate(all_scores)
            h = np.concatenate(all_heat)
            m = np.concatenate(all_masks)
            detector = load_detector(name, detector_path(meta, categories[0]))
            overall_img = image_metrics(y, s, detector.image_threshold)
            overall_pix = pixel_metrics(m, h, detector.pixel_threshold)
            image_th = detector.image_threshold
            pixel_th = detector.pixel_threshold
        per_model[name] = {
            "categories": cat_reports,
            "overall": {"image": overall_img, "pixel": overall_pix},
            "model_bytes": int(meta.get("bytes", total_bytes)),
            "image_threshold": image_th,
            "pixel_threshold": pixel_th,
        }
        rows.append(
            {
                "model": name,
                "category": "overall",
                "split": "test",
                "image_auroc": overall_img["auroc"],
                "image_auprc": overall_img["auprc"],
                "image_f1": overall_img["f1"],
                "image_precision": overall_img["precision"],
                "image_recall": overall_img["recall"],
                "image_threshold": overall_img.get("threshold"),
                "pixel_auroc": overall_pix.get("pixel_auroc"),
                "pixel_f1": overall_pix.get("pixel_f1"),
                "n_test": overall_img.get("n"),
                "model_bytes": int(meta.get("bytes", total_bytes)),
            }
        )

    csv_path = artifacts / "model_comparison.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    comparison_md = Path(cfg.get("comparison_md", "docs/MODEL_COMPARISON.md"))
    payload = {
        "split": "test",
        "dataset_kind": dataset_kind,
        "threshold_source": "validation only (see artifacts/thresholds.json)",
        "models": per_model,
        "csv": str(csv_path),
    }
    save_json(artifacts / "metrics.json", payload)
    _write_comparison_md(comparison_md, payload, rows, dataset_kind)
    return payload


def _fmt(value) -> str:
    if value is None:
        return "n/a (undefined on this split)"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_comparison_md(path: Path, payload: dict, rows: list[dict], dataset_kind: str) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if dataset_kind == "mvtec":
        heading = "# Model comparison (MVTec AD, this machine)"
        disclaimer = (
            "Numbers below are copied from the GPU run's `metrics.json` after `scripts/evaluate.py`. "
            "They are MVTec AD results for **this clone / this GPU only**. "
            "Validation is a seeded hold-out of the official test set (see `prepare_mvtec.py`). "
            "Do not mix these with the Mac toy-set table in README.md."
        )
    else:
        heading = "# Model comparison (toy generated set)"
        disclaimer = (
            "Numbers below are copied from `artifacts/metrics.json` after `scripts/evaluate.py`. "
            "They are **not** MVTec AD results. Thresholds were frozen on validation before test scoring."
        )
    lines = [
        heading,
        "",
        disclaimer,
        "",
        "| model | category | image AUROC | image AUPRC | F1 | P | R | pixel AUROC | pixel F1 | n |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {model} | {category} | {image_auroc} | {image_auprc} | {image_f1} | {image_precision} | {image_recall} | {pixel_auroc} | {pixel_f1} | {n_test} |".format(
                model=row["model"],
                category=row["category"],
                image_auroc=_fmt(row["image_auroc"]),
                image_auprc=_fmt(row["image_auprc"]),
                image_f1=_fmt(row["image_f1"]),
                image_precision=_fmt(row["image_precision"]),
                image_recall=_fmt(row["image_recall"]),
                pixel_auroc=_fmt(row["pixel_auroc"]),
                pixel_f1=_fmt(row["pixel_f1"]),
                n_test=row["n_test"],
            )
        )
    lines.extend(
        [
            "",
            "## How the final model is chosen",
            "",
            "After latency is measured by `scripts/benchmark.py`, `scripts/sync_docs_from_artifacts.py` selects",
            "a **final** detector using test image AUROC (quality) and p50 latency. If the autoencoder loses",
            "to PatchCore/PaDiM, that is expected: reconstruction is a weak industrial baseline.",
            "",
            f"Threshold source: {payload['threshold_source']}",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/local/smoke.yaml"))
    args = parser.parse_args()
    payload = evaluate(args.config)
    print(json.dumps({"models": list(payload["models"].keys())}, indent=2))


if __name__ == "__main__":
    main()
