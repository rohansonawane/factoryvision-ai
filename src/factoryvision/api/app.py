"""FastAPI application for FactoryVision AI."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ValidationError

from factoryvision import __version__
from factoryvision.data.validation import ImageValidationError, UploadLimits, validate_image_bytes
from factoryvision.inference.pipeline import InspectionPipeline
from factoryvision.models.registry import load_detector
from factoryvision.multimodal.explainer import TemplateExplainer
from factoryvision.multimodal.telemetry import SyntheticTelemetry
from factoryvision.utils.io import load_json
from factoryvision.utils.logging import get_logger, new_request_id

logger = get_logger("factoryvision.api")

ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "artifacts/models"))
MAX_BYTES = int(os.environ.get("API_MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
MAX_SIDE = int(os.environ.get("API_MAX_IMAGE_SIDE", "1024"))


class AppState:
    pipelines: dict[str, InspectionPipeline]
    default_model: str
    default_category: str
    metrics: dict[str, Any]
    image_size: int

    def __init__(self) -> None:
        self.pipelines = {}
        self.default_model = "patchcore"
        self.default_category = "metal_nut"
        self.metrics = {}
        self.image_size = 64


STATE = AppState()


def _discover_models() -> None:
    STATE.pipelines.clear()
    if not MODELS_DIR.exists():
        logger.info("No models directory at %s", MODELS_DIR)
        return
    meta_path = MODELS_DIR / "index.json"
    index: dict[str, Any] = load_json(meta_path) if meta_path.exists() else {}
    STATE.image_size = int(index.get("image_size", 64))
    STATE.default_model = str(index.get("final_model", "patchcore"))
    STATE.default_category = str(index.get("default_category", "metal_nut"))
    for name in ("patchcore", "padim", "autoencoder"):
        suffix = ".pt" if name == "autoencoder" else ".npz"
        path = MODELS_DIR / f"{name}{suffix}"
        if not path.exists():
            continue
        detector = load_detector(name, path)
        category = STATE.default_category
        STATE.pipelines[name] = InspectionPipeline(
            detector, category=category, image_size=STATE.image_size
        )
    metrics_path = ARTIFACTS / "metrics.json"
    if metrics_path.exists():
        STATE.metrics = load_json(metrics_path)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _discover_models()
    yield


def create_app() -> FastAPI:
    application = FastAPI(
        title="FactoryVision AI",
        version=__version__,
        description="Industrial visual anomaly detection API. Pass/fail is detector-only.",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def add_request_id(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or new_request_id()
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        return response

    @application.exception_handler(ImageValidationError)
    async def _validation_handler(_request: Request, exc: ImageValidationError):
        return JSONResponse(status_code=400, content={"error": exc.code, "detail": exc.message})

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "factoryvision", "version": __version__}

    @application.get("/ready")
    def ready() -> dict[str, Any]:
        if not STATE.pipelines:
            raise HTTPException(status_code=503, detail="No anomaly models loaded.")
        return {
            "status": "ready",
            "models": sorted(STATE.pipelines),
            "default_model": STATE.default_model,
        }

    @application.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        lines = [
            "# HELP factoryvision_models_loaded Number of loaded detectors.",
            "# TYPE factoryvision_models_loaded gauge",
            f"factoryvision_models_loaded {len(STATE.pipelines)}",
        ]
        return "\n".join(lines) + "\n"

    @application.get("/api/v1/models")
    def list_models() -> dict[str, Any]:
        items = []
        for name, pipeline in STATE.pipelines.items():
            items.append(
                {
                    "name": name,
                    "version": pipeline.detector.version,
                    "image_threshold": pipeline.detector.image_threshold,
                    "pixel_threshold": pipeline.detector.pixel_threshold,
                }
            )
        return {"models": items, "default": STATE.default_model}

    @application.get("/api/v1/benchmarks")
    def benchmarks() -> dict[str, Any]:
        if not STATE.metrics:
            metrics_path = ARTIFACTS / "metrics.json"
            if metrics_path.exists():
                STATE.metrics = load_json(metrics_path)
        if not STATE.metrics:
            return {
                "status": "missing",
                "detail": "Run make evaluate to produce artifacts/metrics.json",
            }
        return STATE.metrics

    @application.post("/api/v1/inspect")
    async def inspect(
        file: UploadFile = File(...),
        model: str | None = Form(default=None),
        category: str | None = Form(default=None),
        include_telemetry: bool = Form(default=False),
        telemetry_json: str | None = Form(default=None),
    ) -> dict[str, Any]:
        if not STATE.pipelines:
            raise HTTPException(status_code=503, detail="No anomaly models loaded.")
        name = model or STATE.default_model
        if name not in STATE.pipelines:
            raise HTTPException(status_code=404, detail=f"Unknown model {name}")
        data = await file.read()
        image, _safe = validate_image_bytes(
            data,
            file.filename or "upload.png",
            file.content_type,
            MAX_BYTES,
            MAX_SIDE,
        )
        pipeline = STATE.pipelines[name]
        if category:
            pipeline = InspectionPipeline(
                pipeline.detector, category=category, image_size=pipeline.image_size
            )
        result = pipeline.inspect_pil(image, include_images=True)
        telemetry = None
        if include_telemetry or telemetry_json:
            if telemetry_json:
                try:
                    telemetry = SyntheticTelemetry.model_validate_json(telemetry_json)
                except ValidationError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
            else:
                telemetry = SyntheticTelemetry()
            text, contributors = TemplateExplainer().explain(result, telemetry)
            result.explanation = text
            result.possible_contributors = contributors
            result.telemetry_source = telemetry.source
        return result.to_public_dict(include_images=True)

    @application.post("/api/v1/inspect/batch")
    async def inspect_batch(
        files: list[UploadFile] = File(...),
        model: str | None = Form(default=None),
        category: str | None = Form(default=None),
    ) -> dict[str, Any]:
        if not STATE.pipelines:
            raise HTTPException(status_code=503, detail="No anomaly models loaded.")
        name = model or STATE.default_model
        if name not in STATE.pipelines:
            raise HTTPException(status_code=404, detail=f"Unknown model {name}")
        pipeline = STATE.pipelines[name]
        if category:
            pipeline = InspectionPipeline(
                pipeline.detector, category=category, image_size=pipeline.image_size
            )
        limits = UploadLimits(max_bytes=MAX_BYTES, max_side=MAX_SIDE)
        rows = []
        for upload in files:
            raw = await upload.read()
            image, safe = validate_image_bytes(
                raw,
                upload.filename or "upload.png",
                upload.content_type,
                limits.max_bytes,
                limits.max_side,
            )
            result = pipeline.inspect_pil(image, include_images=False)
            rows.append(
                {
                    "filename": safe,
                    "category": result.category,
                    "anomaly_score": result.anomaly_score,
                    "decision": result.decision,
                    "is_anomalous": result.is_anomalous,
                    "model": result.model.name,
                    "latency_ms": result.latency_ms,
                    "inspection_id": result.inspection_id,
                }
            )
        return {"results": rows, "n": len(rows)}

    return application


app = create_app()


class ServeSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8103


def run() -> None:
    import uvicorn

    uvicorn.run("factoryvision.api.app:app", host="0.0.0.0", port=8103, reload=False)
