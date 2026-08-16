# GPU model comparison

**Not benchmarked on this hardware.**

Clone this repo on a Linux NVIDIA machine, then:

```bash
make gpu-setup && make gpu-check
make gpu-data CATEGORIES=metal_nut
make gpu-train GPU_CONFIG=configs/cuda/mvtec_single.yaml
make gpu-eval  GPU_CONFIG=configs/cuda/mvtec_single.yaml
```

`make gpu-eval` overwrites this file from `artifacts/gpu/metrics.json`. Until that command has been run, there are no MVTec numbers to report.

Do not copy Mac toy-set AUROC into this page.
