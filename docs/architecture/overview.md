# Architecture diagrams

See also the repository root [`ARCHITECTURE.md`](../../ARCHITECTURE.md).

## System context

```mermaid
flowchart TB
  op[Inspector / engineer]
  dash[Next.js dashboard :3103]
  api[FastAPI :8103]
  models[Detectors on disk]
  art[artifacts/metrics.json]
  op --> dash --> api
  api --> models
  dash --> api
  api --> art
```

## Localization

Anomaly maps are thresholded with a **pixel threshold fit on validation**. Connected components become **anomaly regions** / **defect candidate regions**. They are not object-detection boxes unless a detector is added later.
