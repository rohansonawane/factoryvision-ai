export type Region = {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  region_score: number;
  area_px?: number;
};

export type InspectionResult = {
  inspection_id: string;
  category: string;
  is_anomalous: boolean;
  anomaly_score: number;
  threshold: number;
  regions: Region[];
  model: { name: string; version: string };
  possible_contributors: string[];
  requires_human_review: boolean;
  latency_ms: number;
  decision: string;
  explanation?: string | null;
  telemetry_source?: string | null;
  heatmap_png_b64?: string | null;
  overlay_png_b64?: string | null;
  mask_png_b64?: string | null;
  original_png_b64?: string | null;
};

export const API_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8103";
