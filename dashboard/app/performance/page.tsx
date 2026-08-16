"use client";

import { useEffect, useState } from "react";
import { API_URL } from "@/lib/types";

type Metrics = {
  status?: string;
  detail?: string;
  models?: Record<
    string,
    {
      overall: {
        image: { auroc: number | null; auprc: number | null; f1: number; precision: number; recall: number };
        pixel: { pixel_auroc: number | null; pixel_f1: number };
      };
    }
  >;
};

export default function PerformancePage() {
  const [data, setData] = useState<Metrics | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${API_URL}/api/v1/benchmarks`)
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return (await res.json()) as Metrics;
      })
      .then(setData)
      .catch((err: unknown) => setError(err instanceof Error ? err.message : "failed"));
  }, []);

  if (error) {
    return (
      <div className="error card">
        Could not load artifacts via API ({error}). Start the API after `make evaluate`.
      </div>
    );
  }
  if (!data) return <div className="card">Loading model metrics…</div>;
  if (!data.models) {
    return <div className="empty card">{data.detail || "No benchmark artifacts yet."}</div>;
  }
  return (
    <div>
      <h1>Model Performance</h1>
      <p>Values are served from artifacts/metrics.json. They are toy-set measurements, not a production line.</p>
      <div className="card">
        <table>
          <thead>
            <tr>
              <th>model</th>
              <th>AUROC</th>
              <th>AUPRC</th>
              <th>F1</th>
              <th>P</th>
              <th>R</th>
              <th>pixel AUROC</th>
              <th>pixel F1</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(data.models).map(([name, blob]) => (
              <tr key={name}>
                <td>{name}</td>
                <td>{fmt(blob.overall.image.auroc)}</td>
                <td>{fmt(blob.overall.image.auprc)}</td>
                <td>{fmt(blob.overall.image.f1)}</td>
                <td>{fmt(blob.overall.image.precision)}</td>
                <td>{fmt(blob.overall.image.recall)}</td>
                <td>{fmt(blob.overall.pixel.pixel_auroc)}</td>
                <td>{fmt(blob.overall.pixel.pixel_f1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function fmt(value: number | null | undefined): string {
  if (value === null || value === undefined) return "n/a";
  return value.toFixed(4);
}
