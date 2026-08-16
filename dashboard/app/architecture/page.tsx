export default function ArchitecturePage() {
  return (
    <div>
      <h1>Architecture</h1>
      <p>Train on good images only. Thresholds freeze on validation. Inference never peeks at test labels.</p>
      <div className="card">
        <pre style={{ whiteSpace: "pre-wrap" }}>{`image → preprocess → anomaly model → score + heatmap
    → VAL threshold → PASS / REVIEW
    → connected-component regions
    → optional template explainer (not a verdict)`}</pre>
      </div>
      <p>
        See <code>docs/architecture/overview.md</code> in the repository for mermaid diagrams. Ports: API 8103,
        dashboard 3103, MLflow 5103.
      </p>
    </div>
  );
}
