# FactoryVision AI

**Industrial Visual Anomaly Detection, Defect Localization, Edge Inference and Multimodal Inspection Intelligence Platform**

Surface defects on parts still escape a tired inspector at 2 a.m. FactoryVision AI scores an image against a memory of *good* product, localizes defect candidate regions on an anomaly map, and only then (optionally) drafts a hypothesis using **synthetic demonstration metadata**. The detector decides pass/review. A captioning model never does.

This repository is independently publishable. Local numbers come from a **tiny generated** `metal_nut` / `cable` set (64×64). They are not MVTec AD results and they are not a production line benchmark.

## Measured toy-set results

<!-- MEASURED_RESULTS_START -->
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

<!-- MEASURED_RESULTS_END -->

Full table: [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md). Dataset facts: [`DATASET_CARD.md`](DATASET_CARD.md).

## Pipeline

```mermaid
flowchart LR
  img[Image] --> prep[Preprocess]
  prep --> model[Anomaly model]
  model --> score[Score + heatmap]
  score --> thr[VAL-only threshold]
  thr --> decision[PASS / REVIEW]
  score --> cc[Connected components]
  cc --> regions[Anomaly regions]
  decision --> report[Inspection JSON]
  regions --> report
  report --> vlm[Optional template / VLM explanation]
  vlm --> human[Human review]
```

VLM text is **not** pass/fail. CV cannot prove a spindle or a tool was the root cause from a picture.

## Train vs inference

```mermaid
flowchart TB
  subgraph train [Train]
    good[Train good images only]
    fit[Fit PatchCore / PaDiM / AE]
    val[Validation good + anomalous]
    th[Choose image + pixel thresholds]
    good --> fit --> val --> th
  end
  subgraph infer [Inference]
    x[New image]
    p[Predict score + map]
    t[Apply frozen thresholds]
    o[Regions, latency_ms, report]
    x --> p --> t --> o
  end
  th --> t
```

## Stack

| Layer | Choice |
|---|---|
| Detectors | PatchCore-style NN memory bank, PaDiM-style Gaussians, conv autoencoder baseline |
| Train/eval | Python 3.11, PyTorch CPU (MPS optional), scikit-learn |
| API | FastAPI `:8103` |
| Dashboard | Next.js App Router `:3103` |
| Tracking | MLflow compose service `:5103` (optional) |
| Edge | ONNX export of the autoencoder when `torch.onnx` succeeds |
| CUDA | `make gpu-train` on an NVIDIA box — see [GPU_SETUP.md](GPU_SETUP.md). Not run on this Mac. |

## Quickstart (this Mac, toy data)

```bash
make setup
make smoke    # toy data, 3 models, metrics, tests, environment.json
make serve    # API 8103
make ui       # dashboard 3103
```

## NVIDIA GPU (real MVTec AD)

On a Linux machine with an NVIDIA GPU:

```bash
git clone https://github.com/rohansonawane/factoryvision-ai.git
cd factoryvision-ai
make gpu-setup && make gpu-check
make gpu-data CATEGORIES=metal_nut          # you must have read MVTec's license
make gpu-train GPU_CONFIG=configs/cuda/mvtec_single.yaml
make gpu-eval  GPU_CONFIG=configs/cuda/mvtec_single.yaml
make gpu-serve
```

Full 15-category training: `make gpu-data && make gpu-train` (hours). Details: [GPU_SETUP.md](GPU_SETUP.md).

Do **not** download MVTec AD on a 16 GB laptop. `scripts/download_data.py` documents the official source and **refuses** a fetch if free disk is under 8 GiB.

## Limitations

- Toy metrics ≠ production line, lighting, optics, or MVTec AD.
- Synthetic telemetry is labeled `synthetic demonstration metadata`.
- Explanation is a hypothesis: **Detected visual anomaly** vs **Possible operational contributors**. Never “root cause definitely was spindle vibration.”
- Anomalib EfficientAD / Wide-ResNet PatchCore on MVTec were **not trained on this Mac**. Run them on the NVIDIA box (`GPU_SETUP.md`). GPU metrics go in `docs/GPU_MODEL_COMPARISON.md`, never mixed with the toy table above.
- Docker daemon may be down; images are still in the repo.

## License

MIT. MVTec images are **not** redistributed.
