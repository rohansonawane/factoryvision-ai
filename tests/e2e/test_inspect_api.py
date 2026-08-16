from __future__ import annotations

import importlib
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from factoryvision.models.patchcore import PatchCoreDetector

api_mod = importlib.import_module("factoryvision.api.app")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    rng = np.random.default_rng(0)
    good = rng.normal(0.5, 0.02, size=(10, 32, 32, 3)).clip(0, 1).astype(np.float32)
    model = PatchCoreDetector(patch_size=8, stride=8, pca_dim=8, max_memory=200)
    model.fit(good)
    model.image_threshold = 0.05
    model.pixel_threshold = 0.02
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model.save(models_dir / "patchcore.npz")
    (models_dir / "index.json").write_text(
        '{"image_size": 32, "final_model": "patchcore", "default_category": "metal_nut", '
        '"models": {"patchcore": {"path": "unused"}}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(api_mod, "MODELS_DIR", models_dir)
    monkeypatch.setattr(api_mod, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(api_mod, "MAX_BYTES", 50_000)
    monkeypatch.setattr(api_mod, "MAX_SIDE", 64)
    api_mod._discover_models()
    with TestClient(api_mod.app) as test_client:
        yield test_client


def _png() -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((32, 32, 3), 90, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_inspect_returns_heatmap_fields(client: TestClient) -> None:
    res = client.post(
        "/api/v1/inspect",
        files={"file": ("sample.png", _png(), "image/png")},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert "anomaly_score" in body
    assert "threshold" in body
    assert "heatmap_png_b64" in body and body["heatmap_png_b64"]
    assert "overlay_png_b64" in body and body["overlay_png_b64"]
    assert "mask_png_b64" in body
    assert "latency_ms" in body
    assert body["latency_ms"] >= 0
    assert "regions" in body
    assert body["model"]["name"] == "patchcore"


def test_invalid_image(client: TestClient) -> None:
    res = client.post(
        "/api/v1/inspect",
        files={"file": ("a.png", b"not-an-image", "image/png")},
    )
    assert res.status_code == 400
    assert res.json()["error"] == "corrupt_image"


def test_oversized(client: TestClient) -> None:
    res = client.post(
        "/api/v1/inspect",
        files={"file": ("a.png", b"x" * 60_000, "image/png")},
    )
    assert res.status_code == 400
    assert res.json()["error"] == "file_too_large"


def test_missing_model(client: TestClient) -> None:
    res = client.post(
        "/api/v1/inspect",
        files={"file": ("sample.png", _png(), "image/png")},
        data={"model": "does-not-exist"},
    )
    assert res.status_code == 404


def test_ready_and_models(client: TestClient) -> None:
    assert client.get("/ready").status_code == 200
    models = client.get("/api/v1/models").json()["models"]
    assert any(m["name"] == "patchcore" for m in models)
