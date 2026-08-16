"""Dataset statistics for the generated toy set. Never invent counts."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from factoryvision.data.dataset import list_categories
from factoryvision.utils.io import save_json, sha256_file


def analyze_dataset(root: Path, output_json: Path | None = None) -> dict[str, Any]:
    categories: dict[str, Any] = {}
    overall_good = 0
    overall_anom = 0
    sizes: Counter[str] = Counter()
    masks_available = 0
    files = 0
    checksums: dict[str, str] = {}
    for category in list_categories(root):
        cat_info: dict[str, Any] = {"splits": {}, "defect_types": []}
        defects: set[str] = set()
        for split in ("train", "val", "test"):
            split_dir = root / category / split
            good = 0
            anom = 0
            split_defects: Counter[str] = Counter()
            if split_dir.exists():
                for sub in sorted(split_dir.iterdir()):
                    if not sub.is_dir():
                        continue
                    n = 0
                    for png in sub.glob("*.png"):
                        n += 1
                        files += 1
                        with Image.open(png) as img:
                            sizes[f"{img.size[0]}x{img.size[1]}"] += 1
                        rel = str(png.relative_to(root))
                        checksums[rel] = sha256_file(png)
                    if sub.name == "good":
                        good += n
                    else:
                        anom += n
                        split_defects[sub.name] += n
                        defects.add(sub.name)
            cat_info["splits"][split] = {
                "good": good,
                "anomalous": anom,
                "defect_counts": dict(split_defects),
            }
            overall_good += good
            overall_anom += anom
        gt = root / category / "ground_truth"
        if gt.exists():
            masks_available += sum(1 for _ in gt.rglob("*_mask.png"))
        cat_info["defect_types"] = sorted(defects)
        cat_info["mask_availability"] = "pixel masks for anomalous samples only"
        categories[category] = cat_info
    report = {
        "root": str(root),
        "generated": True,
        "note": "Synthetic toy data for local smoke tests. Not MVTec AD.",
        "n_categories": len(categories),
        "categories": categories,
        "overall": {
            "good_images": overall_good,
            "anomalous_images": overall_anom,
            "total_images": overall_good + overall_anom,
            "files_hashed": files,
            "pixel_masks": masks_available,
            "image_sizes": dict(sizes),
        },
        "checksums_sha256": checksums,
    }
    if output_json is not None:
        save_json(output_json, report)
        manifest = {
            "generated": True,
            "n_files": files,
            "checksums_sha256": checksums,
        }
        save_json(root / "split_manifest.json", manifest)
    return report
