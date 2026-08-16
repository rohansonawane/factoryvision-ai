# Cloud GPU training — do not run on the 16 GB MacBook. Do not create paid instances from this repo.

This folder is a **workstation playbook** for a licensed NVIDIA machine with enough disk for MVTec AD.

## What was NOT done here

- No AWS/GCP/Azure GPU was provisioned.
- No Hugging Face Jobs.
- Anomalib CUDA configs under `configs/cuda/` were **not executed** on Apple Silicon.

## On a CUDA host

1. Read MVTec license at https://www.mvtec.com/company/research/datasets/mvtec-ad
2. Download MVTec AD yourself (not redistributed here).
3. Install Anomalib in a CUDA PyTorch environment.
4. Run `bash cloud/run_gpu_training.sh` after editing paths.

Local smoke metrics in `artifacts/` are from a **generated 64×64 toy set**. They are not MVTec numbers.
