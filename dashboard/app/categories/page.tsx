"use client";

import { useEffect, useState } from "react";
import { API_URL } from "@/lib/types";

type Metrics = {
  models?: Record<
    string,
    {
      categories: Record<
        string,
        { image: { auroc: number | null; f1: number; n: number; n_anomalous: number } }
      >;
    }
  >;
};

export default function CategoriesPage() {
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

  if (error) return <div className="error card">{error}</div>;
  if (!data) return <div className="card">Loading category metrics…</div>;
  if (!data.models) return <div className="empty card">No per-category artifacts. Run make evaluate.</div>;

  const first = Object.values(data.models)[0];
  return (
    <div>
      <h1>Category Analysis</h1>
      <p>Per-category test metrics from the generated toy set (metal_nut, cable).</p>
      {Object.entries(data.models).map(([model, blob]) => (
        <div className="card" key={model}>
          <h2>{model}</h2>
          <table>
            <thead>
              <tr>
                <th>category</th>
                <th>AUROC</th>
                <th>F1</th>
                <th>n</th>
                <th>anomalous</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(blob.categories).map(([cat, row]) => (
                <tr key={cat}>
                  <td>{cat}</td>
                  <td>{row.image.auroc?.toFixed(4) ?? "n/a"}</td>
                  <td>{row.image.f1.toFixed(4)}</td>
                  <td>{row.image.n}</td>
                  <td>{row.image.n_anomalous}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
      {!first ? <div className="empty card">Empty metrics payload.</div> : null}
    </div>
  );
}
