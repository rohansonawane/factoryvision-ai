# Model comparison (generated from artifacts)

**Final selected model:** `autoencoder` (test image AUROC, then p50 latency).

Thresholds were fit on **validation only**. Test numbers below are from `artifacts/metrics.json`.

| model | overall image AUROC | AUPRC | F1 | pixel AUROC | pixel F1 | p50 | p95 | size |
|---|---|---|---|---|---|---|---|---|
| autoencoder | 1.0000 | 1.0000 | 0.9863 | 0.9845 | 0.6769 | 0.47 ms | 0.56 ms | 630919 B |
| padim | 1.0000 | 1.0000 | 1.0000 | 0.9780 | 0.3622 | 0.58 ms | 0.67 ms | 104351 B |
| patchcore | 0.9977 | 0.9978 | 0.9091 | 0.9874 | 0.3981 | 8.53 ms | 8.66 ms | 3698880 B |

## ONNX

Autoencoder ONNX export succeeded (627570 bytes). Torch CPU 0.3475 ms vs ORT 0.3541 ms (repeats measured in benchmark.py). Faster path: torch.
Measured ratio torch/onnx: 0.9814.

## VLM

A vision-language model was **not** downloaded (16 GB RAM). Explanations use `TemplateExplainer`. Pass/fail remains the anomaly detector.

