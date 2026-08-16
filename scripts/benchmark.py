#!/usr/bin/env python3
"""Measure p50/p95 latency, model size, and optional peak RSS. Writes artifacts/benchmark.json."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from factoryvision.data.dataset import load_split
from factoryvision.inference.export_onnx import benchmark_onnx_vs_torch, export_autoencoder_onnx
from factoryvision.models.autoencoder import ConvAutoencoderDetector
from factoryvision.models.paths import detector_path
from factoryvision.models.registry import load_detector
from factoryvision.utils.device import apply_device_config, device_name
from factoryvision.utils.io import load_json, load_yaml, save_json


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # macOS ru_maxrss is bytes; Linux is kilobytes. Darwin reports bytes.
    rss = float(usage.ru_maxrss)
    if rss > 1e7:  # bytes
        return rss / (1024 * 1024)
    return rss / 1024.0


def benchmark(config_path: Path) -> dict:
    cfg = load_yaml(config_path)
    apply_device_config(cfg)
    data_root = Path(cfg["data_root"])
    models_dir = Path(cfg["models_dir"])
    artifacts = Path(cfg["artifacts_dir"])
    image_size = int(cfg["image_size"])
    index = load_json(models_dir / "index.json")
    primary = index.get("default_category", "metal_nut")
    split = load_split(data_root, primary, "test", image_size=image_size)
    sample = split.images[:1]
    repeats = int(cfg.get("benchmark", {}).get("repeats", 30))
    warmup = int(cfg.get("benchmark", {}).get("warmup", 3))

    models = {}
    for name, meta in index["models"].items():
        detector = load_detector(name, detector_path(meta, primary))
        for _ in range(warmup):
            detector.predict(sample)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            detector.predict(sample)
            times.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times, dtype=np.float64)
        path = detector_path(meta, primary)
        models[name] = {
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "mean_ms": float(arr.mean()),
            "repeats": repeats,
            "image_size": image_size,
            "batch": 1,
            "model_bytes": int(path.stat().st_size),
            "device": device_name(),
            "category": primary,
        }

    onnx_info: dict = {"attempted": bool(cfg.get("onnx", {}).get("export_autoencoder", False))}
    ae_meta = index["models"].get("autoencoder", {})
    ae_path = detector_path(ae_meta, primary) if ae_meta else Path("")
    if onnx_info["attempted"] and ae_path.exists():
        ae = load_detector("autoencoder", ae_path)
        assert isinstance(ae, ConvAutoencoderDetector)
        onnx_path = models_dir / "autoencoder.onnx"
        exported = export_autoencoder_onnx(ae, onnx_path, image_size=image_size)
        onnx_info["export"] = exported
        if exported.get("ok"):
            onnx_info["latency"] = benchmark_onnx_vs_torch(
                ae, onnx_path, sample, repeats=max(10, repeats // 2)
            )
        else:
            onnx_info["latency"] = None
            onnx_info["note"] = "ONNX export failed; no speedup is claimed."

    payload = {
        "device": device_name(),
        "peak_rss_mb_process": round(_peak_rss_mb(), 2),
        "peak_rss_note": "Process RSS after benchmark loop (not isolated per model).",
        "models": models,
        "onnx": onnx_info,
    }
    save_json(artifacts / "benchmark.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/local/smoke.yaml"))
    args = parser.parse_args()
    payload = benchmark(args.config)
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
