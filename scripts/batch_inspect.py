#!/usr/bin/env python3
"""Batch-inspect a directory of images → inspection_results.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

from factoryvision.inference.batch import inspect_directory
from factoryvision.inference.pipeline import InspectionPipeline
from factoryvision.models.registry import load_detector
from factoryvision.utils.io import load_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/inspection_results.csv"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--category", default=None)
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/models"))
    args = parser.parse_args()
    index = load_json(args.models_dir / "index.json")
    name = args.model or index.get("final_model") or index.get("default_model") or "patchcore"
    suffix = ".pt" if name == "autoencoder" else ".npz"
    detector = load_detector(name, args.models_dir / f"{name}{suffix}")
    category = args.category or index.get("default_category", "metal_nut")
    pipeline = InspectionPipeline(
        detector, category=category, image_size=int(index.get("image_size", 64))
    )
    results = inspect_directory(pipeline, args.input, args.output)
    print(f"Wrote {len(results)} rows to {args.output}")


if __name__ == "__main__":
    main()
