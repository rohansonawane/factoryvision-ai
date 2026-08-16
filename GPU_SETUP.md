# GPU setup — train FactoryVision on a real NVIDIA box

This MacBook trained **toy 64×64 drawings**. The NVIDIA machine trains **official MVTec AD** at 256×256 with ImageNet backbones (PatchCore Wide-ResNet-50, PaDiM ResNet-18). Those runs write `artifacts/gpu/` and `docs/GPU_MODEL_COMPARISON.md`. They must **not** be pasted into the Mac toy table in README.md.

MVTec images are **not** in git. You download them on the GPU box after you have read [MVTec’s license](https://www.mvtec.com/company/research/datasets/mvtec-ad).

## 1. Clone

```bash
git clone https://github.com/rohansonawane/factoryvision-ai.git
cd factoryvision-ai
```

Need: Ubuntu (or similar), NVIDIA driver, CUDA toolkit matching the PyTorch wheel, Python 3.11, [uv](https://docs.astral.sh/uv/), ~12 GiB free disk (tarball + extract + weights).

## 2. Python env + CUDA PyTorch

```bash
make gpu-setup
make gpu-check
```

If `gpu-check` says `torch.cuda.is_available() is False`, the env has a CPU wheel. Install a CUDA build (example, CUDA 12.4):

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
make gpu-check
```

Use the index that matches **your** CUDA (`cu118`, `cu121`, `cu124`, `cu126`). See https://pytorch.org/get-started/locally/

## 3. Download MVTec AD (you accept the license)

Read the license first. Then:

```bash
# First run: one category (~minutes to an hour)
make gpu-data CATEGORIES=metal_nut

# Full 15-class benchmark (multi-GB, hours)
make gpu-data
```

`make gpu-data` fetches the official tarball, extracts it, and builds `data/mvtec_prepared/` with a **seeded 20% val hold-out from the official test set**. F1 uses val. AUROC is reported on the remaining test images. That F1 is not comparable to papers that threshold on the full test split.

## 4. Train

```bash
# One category (recommended first)
make gpu-train GPU_CONFIG=configs/cuda/mvtec_single.yaml

# All 15 categories in configs/cuda/mvtec.yaml (hours)
make gpu-train
```

`scripts/check_gpu.py` refuses to start on Apple Silicon.

## 5. Evaluate, serve, dashboard

```bash
make gpu-eval GPU_CONFIG=configs/cuda/mvtec_single.yaml
make gpu-serve
# other terminal
make ui
```

API: http://127.0.0.1:8103 — pass `category=metal_nut` (or bottle, cable, …) with the inspect form. Dashboard: http://localhost:3103.

Measured GPU numbers live in `artifacts/gpu/metrics.json` and `docs/GPU_MODEL_COMPARISON.md`. If a cell is missing, it was not run. Do not invent it.

## What “real” means here

| | Mac smoke | This GPU path |
|---|---|---|
| Data | Generated 64×64 rings/stripes | Official MVTec AD photos |
| Train images | Good parts only | Good parts only (unsupervised AD) |
| Models | RGB patches + tiny conv AE | WR50 PatchCore, R18 PaDiM, larger AE |
| Image size | 64 | 256 |
| Categories | mixed into one model | **one model per category** |
| Time | minutes | tens of minutes → hours |

Anomalib YAML under `configs/cuda/anomalib_*.yaml` is optional (`uv sync --extra anomalib` then `anomalib train --config ...`). The supported path is `make gpu-train`.

## Disk / RAM notes

- Full MVTec AD tarball is several gigabytes. The download script **refuses** if free disk &lt; 8 GiB.
- Wide-ResNet-50 weights download from torchvision on first PatchCore fit (~100 MB, cached).
- Do not commit `data/` or `artifacts/gpu/` (gitignored).
