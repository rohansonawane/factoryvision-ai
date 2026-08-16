# Resume bullets

Numbers below are from `artifacts/metrics.json` and `artifacts/benchmark.json` after the local smoke run on Apple M4 CPU (generated 64×64 toy set, not MVTec AD).

- Built FactoryVision AI, an industrial visual anomaly platform (PatchCore-style memory bank, PaDiM-style Gaussians, conv autoencoder) with FastAPI inference (`:8103`) and a Next.js inspection UI (`:3103`).
- Trained three detectors on a generated two-category toy set (124 images, 34 pixel masks). Overall test image AUROC: PaDiM **0.9850**, PatchCore **0.9825**, autoencoder **0.7225**; overall F1 0.9474 / 0.9474 / 0.8085 at validation-only thresholds.
- Selected **PaDiM** as the serving model (quality then latency): p50 **0.55 ms**, p95 **0.67 ms**, 53976 bytes. PatchCore pixel AUROC 0.9872 vs PaDiM 0.9571; AE was weaker overall because one reconstructor covered two textures.
- Exported the autoencoder to ONNX (161454 bytes). Measured Torch 0.3162 ms vs ONNX Runtime 0.1804 ms on this tiny net (batch-1). Did not download a VLM (16 GB RAM); template explanations only; pass/fail stays on the detector.
- Shipped upload hardening (MIME, size, decode, safe filenames), batch CSV inspection, compose/K8s manifests, and CI that never downloads MVTec AD (26 pytest tests passing locally).
