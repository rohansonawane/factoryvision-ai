# Model comparison (generated from artifacts)

**Final selected model:** `padim` (test image AUROC, then p50 latency).

Thresholds were fit on **validation only**. Test numbers below are from `artifacts/metrics.json`.

| model | overall image AUROC | AUPRC | F1 | pixel AUROC | pixel F1 | p50 | p95 | size |
|---|---|---|---|---|---|---|---|---|
| autoencoder | 0.7225 | 0.7151 | 0.8085 | 0.8505 | 0.4579 | 0.34 ms | 0.49 ms | 164231 B |
| padim | 0.9850 | 0.9875 | 0.9474 | 0.9571 | 0.4178 | 0.55 ms | 0.67 ms | 53976 B |
| patchcore | 0.9825 | 0.9870 | 0.9474 | 0.9872 | 0.4005 | 1.44 ms | 1.83 ms | 535070 B |

## ONNX

Autoencoder ONNX export succeeded (161454 bytes). Torch CPU 0.3162 ms vs ORT 0.1804 ms (repeats measured in benchmark.py). Faster path: onnx.
Measured ratio torch/onnx: 1.7525.

## VLM

A vision-language model was **not** downloaded (16 GB RAM). Explanations use `TemplateExplainer`. Pass/fail remains the anomaly detector.

