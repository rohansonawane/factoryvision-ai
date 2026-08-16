# Model card — FactoryVision AI smoke detectors

## Intended use

Unsupervised visual anomaly detection for **industrial still images** of a single category at a time. Output: image score, anomaly heatmap, binary mask, connected-component **defect candidate regions**, and a validation-derived threshold.

Out of scope: proving machine root cause, real-time robot control without a human, medical imaging, and any claim that toy-set AUROC transfers to a plant.

## Methods (implemented and trained locally)

1. **PatchCore-style** — smoke: RGB patches → PCA → memory bank. GPU: frozen Wide-ResNet-50 (`layer2`+`layer3`) → coreset memory bank → k-NN. Image score = max patch distance.
2. **PaDiM-style** — smoke: RGB patches + diagonal Gaussians. GPU: frozen ResNet-18 multi-layer embeddings + per-location Gaussian.
3. **Conv autoencoder** — reconstruction baseline (weaker on real industrial photos).

Train **one detector per object category**. Anomalib YAML under `configs/cuda/anomalib_*.yaml` is optional. Native `make gpu-train` is the supported NVIDIA path.

Mac toy metrics: `artifacts/metrics.json`. GPU MVTec metrics (after you run them): `artifacts/gpu/metrics.json`.

## Metrics

Populate from `artifacts/metrics.json` and `docs/MODEL_COMPARISON.md`. If those files are missing: **Not benchmarked on this hardware.**

Threshold procedure: maximize F1 on the **validation** split only (`artifacts/thresholds.json`). Test is evaluated once with frozen thresholds.

## Hardware for the smoke run

Apple M4, 16 GB RAM, PyTorch CPU wheels (MPS optional via `FACTORYVISION_DEVICE=mps`). No NVIDIA GPU.

## Risks

False negatives miss defects; false positives stop a line. Scores near threshold set `requires_human_review`. Multimodal text can over-attribute process telemetry — it is labeled synthetic and is not a verdict.
