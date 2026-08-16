# Model card — FactoryVision AI smoke detectors

## Intended use

Unsupervised visual anomaly detection for **industrial still images** of a single category at a time. Output: image score, anomaly heatmap, binary mask, connected-component **defect candidate regions**, and a validation-derived threshold.

Out of scope: proving machine root cause, real-time robot control without a human, medical imaging, and any claim that toy-set AUROC transfers to a plant.

## Methods (implemented and trained locally)

1. **PatchCore-style** — RGB patches → PCA → memory bank of normal patches → nearest-neighbour distance. Image score = max patch distance.
2. **PaDiM-style** — same patches → per-location Gaussian with diagonal shrinkage covariance → Mahalanobis-like score.
3. **Conv autoencoder** — tiny stride-2 CNN, MSE reconstruction, mean pixel error as score. Included to show a naive baseline.

Anomalib PatchCore / PaDiM / EfficientAD YAML files in `configs/cuda/` target NVIDIA machines and were **not** trained here.

## Metrics

Populate from `artifacts/metrics.json` and `docs/MODEL_COMPARISON.md`. If those files are missing: **Not benchmarked on this hardware.**

Threshold procedure: maximize F1 on the **validation** split only (`artifacts/thresholds.json`). Test is evaluated once with frozen thresholds.

## Hardware for the smoke run

Apple M4, 16 GB RAM, PyTorch CPU wheels (MPS optional via `FACTORYVISION_DEVICE=mps`). No NVIDIA GPU.

## Risks

False negatives miss defects; false positives stop a line. Scores near threshold set `requires_human_review`. Multimodal text can over-attribute process telemetry — it is labeled synthetic and is not a verdict.
