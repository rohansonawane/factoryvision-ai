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

## MVTec AD / MVTec AD 2 (not redistributed)

| Field | Value |
|---|---|
| Source | https://www.mvtec.com/company/research/datasets/mvtec-ad |
| MVTec AD 2 | https://www.mvtec.com/company/research/datasets/mvtec-ad-2 |
| License | MVTec research/academic terms — read on their site |
| Redistribution | **Forbidden in this git repo** |
| Download script | `scripts/download_data.py` documents URLs, requires `--i-understand-license`, **refuses** if free disk &lt; 8 GiB |
| This machine | Full MVTec was **not** downloaded (size + disk policy) |

Do not mix toy-set metrics with published MVTec leaderboard numbers.
