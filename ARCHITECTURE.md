# Architecture

FactoryVision AI is an unsupervised visual anomaly stack for industrial inspection: models see **good** parts at train time, then flag deviations at inference.

## Components

- `src/factoryvision/data` — toy MVTec-like layout, upload validation
- `src/factoryvision/models` — PatchCore, PaDiM, conv autoencoder
- `src/factoryvision/training` — validation-only thresholds
- `src/factoryvision/evaluation` — image/pixel metrics, connected components
- `src/factoryvision/inference` — pipeline, batch CSV, optional ONNX
- `src/factoryvision/multimodal` — `VisionLanguageExplainer` protocol + template
- `src/factoryvision/api` — FastAPI
- `dashboard` — Next.js operator UI
- `configs/cuda` — Anomalib recipes for a GPU host (not executed locally)

## Training flow

```mermaid
sequenceDiagram
  participant G as Toy generator
  participant T as Train (good only)
  participant V as Validation
  participant A as artifacts/
  G->>T: train/*/good PNG
  T->>T: PatchCore memory / PaDiM Gaussian / AE recon
  G->>V: val good + defects + masks
  T->>V: scores + heatmaps
  V->>A: image_threshold, pixel_threshold (VAL only)
  Note over V,A: Test split is not used to pick thresholds
```

## Inference flow

```mermaid
flowchart LR
  U[Upload PNG/JPEG] --> Val[MIME size decode checks]
  Val --> M[Loaded detector]
  M --> H[Score + heatmap]
  H --> Th[Frozen VAL threshold]
  Th --> D{score >= thr?}
  D -->|yes| R[REVIEW / detected visual anomaly]
  D -->|no, far from thr| P[PASS]
  D -->|near thr| R
  H --> CC[Connected components]
  CC --> Box[Anomaly region x1 y1 x2 y2]
  R --> JSON[InspectionResult + latency_ms]
  P --> JSON
  JSON --> X[Optional template explainer]
```

## Why three methods

PatchCore and PaDiM model **normal appearance in embedding space**. A convolutional autoencoder is included as a naive reconstruction baseline so that a weaker F1/AUROC is an honest result, not a missing experiment.

## Ports

8103 API, 3103 dashboard, 5103 MLflow.
