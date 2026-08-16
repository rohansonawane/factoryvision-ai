#!/usr/bin/env python3
"""Create train/val/test from an official MVTec AD tree. Does not download data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from factoryvision.data.prepare import prepare_mvtec
from factoryvision.utils.io import save_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("data/mvtec"))
    parser.add_argument("--dst", type=Path, default=Path("data/mvtec_prepared"))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--categories",
        default="",
        help="Comma-separated subset (default: every category found under --src).",
    )
    args = parser.parse_args()
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] or None
    report = prepare_mvtec(
        args.src,
        args.dst,
        val_fraction=args.val_fraction,
        seed=args.seed,
        categories=cats,
    )
    save_json(args.dst / "prepare_manifest.json", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
