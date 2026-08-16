# Contributing

This is a standalone repository. Do not import `resolve-lm` or `sentinel-ml`.

## Layout

Python package under `src/factoryvision`. Tests under `tests/`. Dashboard under `dashboard/`.

## Checks

```bash
make setup
make lint
make test
make smoke    # toy data + 3 models + artifacts + tests (required before quoting metrics)
```

## Metrics

Do not type AUROC, latency, or dataset counts into docs by hand. Run the scripts and sync from `artifacts/`.

## Data

Do not commit raw inspection photos or MVTec. Tiny fixtures under `tests/fixtures/` and `docs/assets/data_samples/` only.

## PRs

Keep changes reviewable. New detectors must implement `AnomalyDetector` and a save/load pair.
