# Reproducibility

## Environment

Python **3.11** via `uv` (`requires-python = ">=3.11,<3.12"`). Interpreter path used in the Makefile: `/opt/homebrew/bin/python3.11`.

Recorded after smoke: `artifacts/environment.json`.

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

## What is not reproduced here

- Full MVTec AD training
- Anomalib on CUDA
- A downloaded VLM
- Docker compose, if the daemon is down

## Artifacts that must exist before quoting a number

- `artifacts/metrics.json`
- `artifacts/benchmark.json`
- `artifacts/model_comparison.csv`
- `artifacts/thresholds.json`
- `artifacts/dataset_analysis.json`

README numbers are injected by `scripts/sync_docs_from_artifacts.py`. If a cell was not measured, the text is **Not benchmarked on this hardware.**
