from __future__ import annotations

import importlib
from pathlib import Path

from fastapi.testclient import TestClient

api_mod = importlib.import_module("factoryvision.api.app")


def test_ready_503_when_no_models_loaded(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_mod, "MODELS_DIR", tmp_path / "empty-models")
    api_mod.STATE.pipelines = {}
    with TestClient(api_mod.app) as client:
        res = client.get("/ready")
        assert res.status_code == 503
        inspect = client.post(
            "/api/v1/inspect",
            files={"file": ("a.png", b"xxxx", "image/png")},
        )
        assert inspect.status_code == 503
