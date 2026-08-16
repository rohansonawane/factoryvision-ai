# Cloud / workstation GPU training

Do **not** create paid cloud GPUs from the MacBook. Use your own NVIDIA machine (or a GPU you already pay for).

Playbook: **[GPU_SETUP.md](../GPU_SETUP.md)** at the repo root.

```bash
git clone https://github.com/rohansonawane/factoryvision-ai.git
cd factoryvision-ai
make gpu-setup && make gpu-check
make gpu-data CATEGORIES=metal_nut    # after reading MVTec's license
bash cloud/run_gpu_training.sh configs/cuda/mvtec_single.yaml
```

Local smoke metrics in `artifacts/` are from a **generated 64×64 toy set**. MVTec numbers belong in `artifacts/gpu/` after `make gpu-eval`.
