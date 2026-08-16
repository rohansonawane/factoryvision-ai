"""Optional ONNX export of the convolutional autoencoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from factoryvision.models.autoencoder import ConvAutoencoderDetector
from factoryvision.utils.logging import get_logger

logger = get_logger("factoryvision.onnx")


def export_autoencoder_onnx(
    detector: ConvAutoencoderDetector, path: Path, image_size: int = 64
) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    net = detector.net.cpu().eval()
    dummy = torch.randn(1, 3, image_size, image_size)
    try:
        torch.onnx.export(
            net,
            dummy,
            str(path),
            input_names=["image"],
            output_names=["reconstruction"],
            opset_version=17,
        )
        return {"ok": True, "path": str(path), "bytes": path.stat().st_size}
    except Exception as exc:  # noqa: BLE001 — export is best-effort on this hardware
        logger.info("ONNX export failed: %s", exc)
        return {"ok": False, "error": str(exc)}


def benchmark_onnx_vs_torch(
    detector: ConvAutoencoderDetector,
    onnx_path: Path,
    images: np.ndarray,
    repeats: int = 20,
) -> dict[str, Any]:
    import time

    import onnxruntime as ort

    result: dict[str, Any] = {"onnx_available": True}
    tensor = torch.from_numpy(np.transpose(images[:1].astype(np.float32), (0, 3, 1, 2)))
    net = detector.net.cpu().eval()
    # warmup
    with torch.no_grad():
        _ = net(tensor)
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = net(tensor)
        torch_ms = (time.perf_counter() - t0) * 1000.0 / repeats
    result["torch_cpu_ms"] = round(torch_ms, 4)
    try:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        feed = {sess.get_inputs()[0].name: tensor.numpy()}
        _ = sess.run(None, feed)
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = sess.run(None, feed)
        onnx_ms = (time.perf_counter() - t0) * 1000.0 / repeats
        result["onnxruntime_cpu_ms"] = round(onnx_ms, 4)
        result["speedup_onnx_over_torch"] = round(torch_ms / onnx_ms, 4) if onnx_ms > 0 else None
        result["faster"] = "onnx" if onnx_ms < torch_ms else "torch"
    except Exception as exc:  # noqa: BLE001
        result["onnx_error"] = str(exc)
    return result
