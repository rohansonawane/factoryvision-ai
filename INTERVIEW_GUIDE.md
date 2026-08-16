# Interview guide — FactoryVision AI

## 5 minutes

Industrial inspection is an **unsupervised** problem: you get plenty of good parts and scarce labeled defects. I train PatchCore-style and PaDiM-style models on good images, freeze thresholds on validation, and keep a conv autoencoder as a weak reconstruction baseline. Pass/fail is the detector. A VLM, when present, only writes hypotheses. Toy-set numbers live in `artifacts/metrics.json`; I do not quote MVTec if I did not run MVTec.

## 15 minutes

Walk the pipeline: 64×64 generated `metal_nut`/`cable` with pixel masks → three methods → image AUROC/AUPRC/F1 and pixel AUROC/F1 → p50/p95 latency. Thresholds from VAL F1, never test. Localization is connected components on the anomaly map (“defect candidate regions”). API validates MIME, size, and decode. ONNX is attempted for the AE and only claimed if both runtimes are measured. Hardware is M4 16 GB, no CUDA, no full MVTec.

## 30 minutes

Design review: why memory-bank / Gaussian embedding methods beat naive reconstruction on local defects; why pixel F1 needs a val-chosen map threshold; why CV cannot name a spindle as root cause; how synthetic telemetry is labeled; how I would swap in Anomalib Wide-ResNet PatchCore on a GPU host using `configs/cuda/` without changing the inspection JSON schema; edge export; and how I would collect a real line dataset (optics, lighting, conveyor jitter) before any production AUROC claim.

## Likely questions

- **Why not supervised Faster R-CNN?** Defects are rare and morph; unsupervised AD is the standard MVTec setting. Boxes here are CC regions, not a detector.
- **Why is the AE in the table?** To be honest when it loses.
- **Did you use Anomalib?** Configs yes, local execution no — too heavy / CUDA-oriented for this laptop. Three methods are implemented in-repo.
