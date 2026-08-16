# Error / limitation analysis (from the smoke run)

This is not a production-line postmortem. It explains **measured** toy-set behaviour in `artifacts/metrics.json` and `artifacts/benchmark.json`.

## Detector quality (overall test, generated 64×64 set)

| Observation | Evidence |
|---|---|
| PaDiM and PatchCore both separate good vs planted defects well | overall image AUROC 0.9850 and 0.9825 |
| Conv autoencoder is weaker overall | overall image AUROC 0.7225 |
| AE is **not** uniformly bad | metal_nut image AUROC 0.9931; cable 0.7812 |
| Pixel F1 is much lower than pixel AUROC | maps rank defect pixels well but a single global pixel threshold (fit on mixed-category val) is coarse |

The AE overall number is pulled down by **training one reconstruction net on two visual categories** (metal_nut rings vs cable stripes). That is an expected baseline failure mode, not a bug in the training loop. Final model = **padim** (quality, then p50 latency).

## Runtime (Apple M4, PyTorch CPU, batch-1 64×64)

- PaDiM p50 0.55 ms / p95 0.67 ms (53976 B)
- PatchCore p50 1.44 ms / p95 1.83 ms (535070 B)
- AE p50 0.34 ms / p95 0.49 ms (164231 B)
- AE ONNX export **succeeded** (161454 bytes). This run: Torch 0.3162 ms vs ONNX Runtime 0.1804 ms (ratio 1.75). Sub-millisecond rankings on this tiny net are noisy; we report the measured pair and do not generalize a production speedup.
- Process peak RSS after the benchmark loop: 305.5 MB (`artifacts/benchmark.json`).

## Not executed / not claimed

- Full MVTec AD was **not** downloaded (`scripts/download_data.py` can fetch if disk ≥ 8 GiB and the license flag is set; this session did not pass `--download`).
- Anomalib CUDA configs were **not** trained (no NVIDIA GPU).
- VLM weights were **not** downloaded (16 GB RAM). `TemplateExplainer` only.
- Docker compose was **not** applied (daemon may be down); Dockerfiles still exist.
- 26 pytest tests passed locally (`make test`).
