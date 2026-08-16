#!/usr/bin/env python3
"""Fill README / MODEL_CARD / RESUME snippets from artifacts. Never invent numbers."""

from __future__ import annotations

import json
from pathlib import Path

from factoryvision.utils.io import load_json, save_json


def _fmt(value) -> str:
    if value is None:
        return "Not benchmarked on this hardware."
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _ms(value) -> str:
    if value is None:
        return "Not benchmarked on this hardware."
    return f"{value:.2f} ms"


def select_final(metrics: dict, bench: dict) -> str:
    """Quality first (overall test image AUROC), then prefer lower p50 among near-ties."""
    models = metrics.get("models", {})
    ranked = []
    for name, blob in models.items():
        auroc = blob.get("overall", {}).get("image", {}).get("auroc")
        p50 = bench.get("models", {}).get(name, {}).get("p50_ms")
        if auroc is None:
            continue
        ranked.append((float(auroc), -float(p50 or 1e9), name))
    ranked.sort(reverse=True)
    return ranked[0][2] if ranked else "patchcore"


def main() -> None:
    root = Path(".")
    artifacts = root / "artifacts"
    metrics_path = artifacts / "metrics.json"
    bench_path = artifacts / "benchmark.json"
    if not metrics_path.exists():
        print("No artifacts/metrics.json — run evaluate first.")
        return
    metrics = load_json(metrics_path)
    bench = load_json(bench_path) if bench_path.exists() else {"models": {}}
    final = select_final(metrics, bench)
    index_path = artifacts / "models" / "index.json"
    if index_path.exists():
        index = load_json(index_path)
        index["final_model"] = final
        save_json(index_path, index)

    lines = [
        "# Model comparison (generated from artifacts)",
        "",
        f"**Final selected model:** `{final}` (test image AUROC, then p50 latency).",
        "",
        "Thresholds were fit on **validation only**. Test numbers below are from `artifacts/metrics.json`.",
        "",
        "| model | overall image AUROC | AUPRC | F1 | pixel AUROC | pixel F1 | p50 | p95 | size |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, blob in metrics["models"].items():
        img = blob["overall"]["image"]
        pix = blob["overall"]["pixel"]
        lat = bench.get("models", {}).get(name, {})
        size = blob.get("model_bytes")
        size_s = f"{size} B" if size is not None else "Not benchmarked on this hardware."
        lines.append(
            f"| {name} | {_fmt(img.get('auroc'))} | {_fmt(img.get('auprc'))} | {_fmt(img.get('f1'))} | "
            f"{_fmt(pix.get('pixel_auroc'))} | {_fmt(pix.get('pixel_f1'))} | "
            f"{_ms(lat.get('p50_ms'))} | {_ms(lat.get('p95_ms'))} | {size_s} |"
        )
    onnx = bench.get("onnx", {})
    lines += ["", "## ONNX", ""]
    if onnx.get("export", {}).get("ok"):
        lat = onnx.get("latency") or {}
        lines.append(
            f"Autoencoder ONNX export succeeded ({onnx['export'].get('bytes')} bytes). "
            f"Torch CPU {lat.get('torch_cpu_ms', 'n/a')} ms vs ORT {lat.get('onnxruntime_cpu_ms', 'n/a')} ms "
            f"(repeats measured in benchmark.py). Faster path: {lat.get('faster', 'unknown')}."
        )
        if lat.get("speedup_onnx_over_torch") is not None:
            lines.append(f"Measured ratio torch/onnx: {lat['speedup_onnx_over_torch']}.")
    elif onnx.get("attempted"):
        lines.append(
            "ONNX export was attempted and did not succeed. "
            f"Reason: {onnx.get('export', {}).get('error', 'unknown')}. No speedup is claimed."
        )
    else:
        lines.append("ONNX was not attempted. Not benchmarked on this hardware.")
    lines += [
        "",
        "## VLM",
        "",
        "A vision-language model was **not** downloaded (16 GB RAM). "
        "Explanations use `TemplateExplainer`. Pass/fail remains the anomaly detector.",
        "",
    ]
    (root / "docs" / "MODEL_COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    results_md = root / "docs" / "MEASURED_RESULTS.md"
    results_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Patch README results block between markers
    readme = root / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        start = "<!-- MEASURED_RESULTS_START -->"
        end = "<!-- MEASURED_RESULTS_END -->"
        if start in text and end in text:
            block = "\n".join(lines)
            pre, rest = text.split(start, 1)
            _, post = rest.split(end, 1)
            readme.write_text(pre + start + "\n" + block + "\n" + end + post, encoding="utf-8")

    summary = {
        "final_model": final,
        "metrics_source": str(metrics_path),
        "benchmark_source": str(bench_path) if bench_path.exists() else None,
    }
    save_json(artifacts / "docs_sync.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
