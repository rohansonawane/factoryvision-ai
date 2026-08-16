"use client";

import { useEffect, useState } from "react";
import { InspectionResult } from "@/lib/types";

export default function HistoryPage() {
  const [rows, setRows] = useState<InspectionResult[] | null>(null);

  useEffect(() => {
    const raw = sessionStorage.getItem("fv-history");
    setRows(raw ? (JSON.parse(raw) as InspectionResult[]) : []);
  }, []);

  if (rows === null) return <div className="card">Loading history…</div>;
  if (rows.length === 0) {
    return <div className="empty card">No inspections in this browser session yet.</div>;
  }
  return (
    <div>
      <h1>History</h1>
      <div className="card">
        <table>
          <thead>
            <tr>
              <th>id</th>
              <th>decision</th>
              <th>score</th>
              <th>model</th>
              <th>latency_ms</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.inspection_id}>
                <td>{row.inspection_id.slice(0, 8)}</td>
                <td>{row.decision}</td>
                <td>{row.anomaly_score.toFixed(4)}</td>
                <td>{row.model.name}</td>
                <td>{row.latency_ms.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
