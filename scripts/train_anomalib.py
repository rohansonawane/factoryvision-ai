#!/usr/bin/env python3
"""Optional Anomalib trainer (Wide-ResNet PatchCore / PaDiM / EfficientAD).

Requires a CUDA PyTorch env and `uv sync --extra gpu`. Native
`scripts/train.py --config configs/cuda/mvtec.yaml` is the supported path;
this script is for operators who already use Anomalib.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cuda/anomalib_patchcore.yaml"))
    parser.add_argument("--category", default="metal_nut")
    args = parser.parse_args()
    try:
        from anomalib.engine import Engine
        from omegaconf import OmegaConf
    except ImportError:
        print(
            "anomalib is not installed. Native GPU training:\n"
            "  make gpu-train\n"
            "Or: uv sync --extra gpu && anomalib train --config "
            f"{args.config}",
            file=sys.stderr,
        )
        return 2
    if not Path(args.config).exists():
        print(f"Missing {args.config}", file=sys.stderr)
        return 1
    cfg = OmegaConf.load(args.config)
    if "data" in cfg and "init_args" in cfg.data:
        cfg.data.init_args.category = args.category
        cfg.data.init_args.root = str(Path(cfg.data.init_args.get("root", "data/mvtec")))
    print(json.dumps({"config": str(args.config), "category": args.category}, indent=2))
    engine = Engine()
    # Lightning CLI-style YAML is also valid: `anomalib train --config ...`
    print(
        "Use the Anomalib CLI for these YAML files:\n"
        f"  anomalib train --config {args.config}\n"
        "Engine.train() APIs change across Anomalib versions; the CLI is the stable entrypoint."
    )
    _ = engine
    _ = cfg
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
