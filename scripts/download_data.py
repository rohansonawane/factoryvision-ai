#!/usr/bin/env python3
"""MVTec AD / MVTec AD 2 download helper.

This repository does NOT redistribute MVTec images. The academic dataset is
hosted by MVTec Software GmbH.

Default behaviour: print license + source information and exit without
downloading. A fetch is refused when free disk is under 8 GiB.
Smoke tests use the generated toy set from scripts/generate_toy_data.py.

Pass --download --i-understand-license --extract on a licensed NVIDIA
workstation (see GPU_SETUP.md). Do not run --download on the 16 GB Mac.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

MVTEC_AD_PAGE = "https://www.mvtec.com/company/research/datasets/mvtec-ad"
MVTEC_AD2_PAGE = "https://www.mvtec.com/company/research/datasets/mvtec-ad-2"
# Public research tarball linked from the MVTec AD page (not redistributed here).
MVTEC_AD_TARBALL = (
    "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669432f01d13/"
    "download/420938113-1629952094/mvtec_anomaly_detection.tar.xz"
)

NOTICE = f"""
FactoryVision AI — MVTec data policy
====================================

MVTec AD and MVTec AD 2 are third-party research datasets. They are NOT
included in this repository and must not be redistributed with it.

Sources:
  MVTec AD : {MVTEC_AD_PAGE}
  MVTec AD 2: {MVTEC_AD2_PAGE}
  Tarball (AD 1, if still hosted): {MVTEC_AD_TARBALL}

License: academic / research use as published by MVTec Software GmbH.
Read the license on the dataset pages before any download. This script
will not accept the license on your behalf.

Local development uses a tiny GENERATED toy category (see
scripts/generate_toy_data.py). Do not treat toy metrics as MVTec numbers.

Disk gate: download is refused if free space on the target filesystem is
below 8 GiB.
""".strip()


def free_gib(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def _extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(path=dest)


def _keep_categories(dest: Path, categories: list[str]) -> None:
    wanted = set(categories)
    for child in dest.iterdir():
        if child.is_dir() and child.name not in wanted and not child.name.startswith("."):
            shutil.rmtree(child)


def main() -> int:
    parser = argparse.ArgumentParser(description="Document (and optionally fetch) MVTec AD.")
    parser.add_argument("--dest", type=Path, default=Path("data/mvtec"))
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch the official tarball. Refused if disk < 8 GiB or license flag missing.",
    )
    parser.add_argument(
        "--i-understand-license",
        action="store_true",
        help="Required together with --download. You must have read MVTec's license.",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract the tarball into --dest after download (or if it already exists).",
    )
    parser.add_argument(
        "--categories",
        default="",
        help="After extract, keep only these comma-separated categories (saves disk).",
    )
    args = parser.parse_args()
    print(NOTICE)
    dest_parent = args.dest if args.dest.exists() else Path(".")
    free = free_gib(dest_parent)
    print(f"\nFree disk: {free:.2f} GiB")
    archive = args.dest / "mvtec_anomaly_detection.tar.xz"
    if not args.download and not args.extract:
        print("No download requested. Use generate_toy_data.py for local smoke.")
        print(
            "On a licensed GPU workstation with >= 8 GiB free: "
            "--download --i-understand-license --extract"
        )
        return 0
    if args.download:
        if not args.i_understand_license:
            print(
                "Refusing download: pass --i-understand-license after reading MVTec's terms.",
                file=sys.stderr,
            )
            return 2
        if free < 8.0:
            print(
                f"Refusing download: {free:.2f} GiB free < 8 GiB threshold.",
                file=sys.stderr,
            )
            return 3
        args.dest.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {MVTEC_AD_TARBALL} -> {archive}", file=sys.stderr)
        try:
            urlretrieve(MVTEC_AD_TARBALL, archive)
        except OSError as exc:
            print(f"Download failed: {exc}. Fetch manually from {MVTEC_AD_PAGE}", file=sys.stderr)
            return 4
        print(f"Wrote {archive} ({archive.stat().st_size} bytes).")
    if args.extract:
        if not archive.exists():
            print(f"Nothing to extract: {archive} is missing.", file=sys.stderr)
            return 5
        print(f"Extracting {archive} -> {args.dest}")
        _extract(archive, args.dest)
        cats = [c.strip() for c in args.categories.split(",") if c.strip()]
        if cats:
            _keep_categories(args.dest, cats)
            print(f"Kept categories: {cats}")
        print("Extract complete. Next: python scripts/prepare_mvtec.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
