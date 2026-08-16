# Reproducibility

## Environment

Python **3.11** via `uv` (`requires-python = ">=3.11,<3.12"`). `make setup` uses `uv sync --python 3.11` so Linux GPU boxes do not need Homebrew.

Recorded after Mac smoke: `artifacts/environment.json`. After GPU training: `artifacts/gpu/` (gitignored weights).

## Commands

```bash
make setup
make data
make train
make evaluate
make benchmark
make test
make docs
# or
make smoke
```

Seeds: `42` in `configs/local/smoke.yaml` and the toy generator.

## GPU workstation (NVIDIA)

See [GPU_SETUP.md](GPU_SETUP.md). Seeds stay `42`. MVTec is downloaded on that machine only.

```bash
make gpu-setup && make gpu-check
make gpu-data CATEGORIES=metal_nut
make gpu-train GPU_CONFIG=configs/cuda/mvtec_single.yaml
make gpu-eval  GPU_CONFIG=configs/cuda/mvtec_single.yaml
```

## What is not reproduced on the Mac

- Full MVTec AD training
- CUDA Wide-ResNet PatchCore / PaDiM numbers
- A downloaded VLM
- Docker compose, if the daemon is down

## Artifacts that must exist before quoting a number

- `artifacts/metrics.json`
- `artifacts/benchmark.json`
- `artifacts/model_comparison.csv`
- `artifacts/thresholds.json`
- `artifacts/dataset_analysis.json`

README numbers are injected by `scripts/sync_docs_from_artifacts.py`. If a cell was not measured, the text is **Not benchmarked on this hardware.**
