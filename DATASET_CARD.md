# Dataset card

## Generated toy set (what this repo actually trains on)

| Field | Value |
|---|---|
| Name | FactoryVision toy inspection set |
| Generated | Yes (`scripts/generate_toy_data.py`) |
| Purpose | Local smoke tests on Apple Silicon |
| Categories | `metal_nut`, `cable` |
| Image size | 64×64 RGB PNG |
| Masks | Binary masks for anomalous samples only |
| Defect types | metal_nut: scratch, hole; cable: break |
| License | MIT (synthetic images produced by this repo) |
| Counts | See `artifacts/dataset_analysis.json` after `make data` — do not guess |

Checksums and split listings are written to `data/toy/split_manifest.json` (gitignored data directory) and summarized in `artifacts/dataset_analysis.json`.

Sample PNGs committed for documentation only live under `docs/assets/data_samples/` (tiny).

## MVTec AD / MVTec AD 2 (download on the GPU machine only)

| Field | Value |
|---|---|
| Source | https://www.mvtec.com/company/research/datasets/mvtec-ad |
| MVTec AD 2 | https://www.mvtec.com/company/research/datasets/mvtec-ad-2 |
| License | MVTec research/academic terms — read on their site |
| Redistribution | **Forbidden in this git repo** |
| Download | `make gpu-data` on a licensed NVIDIA workstation (`GPU_SETUP.md`) |
| This Mac | Full MVTec was **not** downloaded |

GPU metrics belong in `artifacts/gpu/` and `docs/GPU_MODEL_COMPARISON.md`. Do not mix them with toy-set numbers.
