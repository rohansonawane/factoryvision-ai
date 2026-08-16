"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import { API_URL, InspectionResult } from "@/lib/types";

type View = "original" | "overlay" | "heatmap" | "mask";

export default function LiveInspectionPage() {
  const [file, setFile] = useState<File | null>(null);
  const [model, setModel] = useState("padim");
  const [models, setModels] = useState<string[]>(["padim", "patchcore", "autoencoder"]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<InspectionResult | null>(null);
  const [view, setView] = useState<View>("overlay");

  useEffect(() => {
    fetch(`${API_URL}/api/v1/models`)
      .then(async (res) => {
        if (!res.ok) return;
        const payload = (await res.json()) as { models?: { name: string }[]; default?: string };
        const names = (payload.models || []).map((item) => item.name).filter(Boolean);
        if (names.length > 0) {
          setModels(names);
          if (payload.default && names.includes(payload.default)) {
            setModel(payload.default);
          }
        }
      })
      .catch(() => undefined);
  }, []);

  const src = useMemo(() => {
    if (!result) return null;
    const map: Record<View, string | null | undefined> = {
      original: result.original_png_b64,
      overlay: result.overlay_png_b64,
      heatmap: result.heatmap_png_b64,
      mask: result.mask_png_b64,
    };
    const b64 = map[view];
    return b64 ? `data:image/png;base64,${b64}` : null;
  }, [result, view]);

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (!file) return;
    setBusy(true);
    setError(null);
    const body = new FormData();
    body.append("file", file);
    body.append("model", model);
    try {
      const res = await fetch(`${API_URL}/api/v1/inspect`, { method: "POST", body });
      if (!res.ok) {
        const payload = (await res.json().catch(() => ({}))) as { detail?: string; error?: string };
        throw new Error(payload.detail || payload.error || `HTTP ${res.status}`);
      }
      const payload = (await res.json()) as InspectionResult;
      setResult(payload);
      const history = JSON.parse(sessionStorage.getItem("fv-history") || "[]") as InspectionResult[];
      sessionStorage.setItem("fv-history", JSON.stringify([payload, ...history].slice(0, 50)));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Inspection failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <h1>Live Inspection</h1>
      <p>Upload a PNG/JPEG. Pass/fail comes from the anomaly detector only.</p>
      <form className="card" onSubmit={onSubmit}>
        <input
          type="file"
          accept="image/png,image/jpeg"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
        <select value={model} onChange={(e) => setModel(e.target.value)} style={{ margin: "0 0.8rem" }}>
          {models.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
        <button type="submit" disabled={!file || busy}>
          {busy ? "Inspecting…" : "Inspect"}
        </button>
      </form>
      {error ? <div className="error card">{error}</div> : null}
      {!result && !error ? (
        <div className="empty card">No inspection yet. API default: {API_URL}</div>
      ) : null}
      {result ? (
        <div className="row">
          <div className="card">
            <div className="toggles">
              {(["original", "overlay", "heatmap", "mask"] as View[]).map((item) => (
                <label key={item}>
                  <input
                    type="radio"
                    name="view"
                    checked={view === item}
                    onChange={() => setView(item)}
                  />
                  {item}
                </label>
              ))}
            </div>
            {src ? <img className="preview" src={src} alt={view} /> : <p>No image payload</p>}
          </div>
          <div className="card">
            <p>
              Decision{" "}
              <span className={`badge ${result.decision === "PASS" ? "pass" : "review"}`}>
                {result.decision}
              </span>
            </p>
            <p>Score {result.anomaly_score.toFixed(4)} / threshold {result.threshold.toFixed(4)}</p>
            <p>Model {result.model.name} {result.model.version}</p>
            <p>Latency {result.latency_ms.toFixed(2)} ms (measured)</p>
            <p>Anomaly regions: {result.regions.length} (connected components, not detector boxes)</p>
            <ul>
              {result.regions.map((region, i) => (
                <li key={i}>
                  ({region.x1},{region.y1})–({region.x2},{region.y2}) score {region.region_score.toFixed(3)}
                </li>
              ))}
            </ul>
          </div>
        </div>
      ) : null}
    </div>
  );
}
