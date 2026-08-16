"use client";

import { FormEvent, useState } from "react";
import { API_URL, InspectionResult } from "@/lib/types";

export default function ReportPage() {
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<InspectionResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (!file) return;
    const body = new FormData();
    body.append("file", file);
    body.append("include_telemetry", "true");
    try {
      const res = await fetch(`${API_URL}/api/v1/inspect`, { method: "POST", body });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setResult((await res.json()) as InspectionResult);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "failed");
    }
  }

  return (
    <div>
      <h1>Multimodal Report</h1>
      <p>
        Optional layer only. Core pass/fail is the visual detector. Telemetry is
        <strong> synthetic demonstration metadata</strong>. A VLM was not downloaded on this laptop.
      </p>
      <form className="card" onSubmit={onSubmit}>
        <input type="file" accept="image/png,image/jpeg" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        <button type="submit" disabled={!file} style={{ marginLeft: "0.8rem" }}>
          Inspect + template explanation
        </button>
      </form>
      {error ? <div className="error card">{error}</div> : null}
      {result ? (
        <div className="card">
          <p>
            Visual finding: {result.is_anomalous ? "Detected visual anomaly" : "No visual anomaly above threshold"}
          </p>
          <p>Telemetry source: {result.telemetry_source || "none"}</p>
          <p>{result.explanation}</p>
          <h3>Possible operational contributors (hypotheses)</h3>
          {result.possible_contributors.length === 0 ? (
            <p>None listed.</p>
          ) : (
            <ul>
              {result.possible_contributors.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          )}
        </div>
      ) : (
        <div className="empty card">Run an inspection to generate a report.</div>
      )}
    </div>
  );
}
