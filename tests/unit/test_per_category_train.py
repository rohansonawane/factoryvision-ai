from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from factoryvision.models.patchcore import PatchCoreDetector


def _load_train_module():
    path = Path(__file__).resolve().parents[2] / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("factoryvision_train_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_per_category_train_writes_separate_weights(tmp_path: Path) -> None:
    def dump(path: Path, value: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((32, 32, 3), value, dtype=np.uint8)).save(path)

    root = tmp_path / "data"
    for cat, base in (("metal_nut", 110), ("cable", 40)):
        for i in range(6):
            dump(root / cat / "train" / "good" / f"{i}.png", base)
        for i in range(3):
            dump(root / cat / "val" / "good" / f"{i}.png", base)
            dump(root / cat / "val" / "scratch" / f"{i}.png", 10)
            dump(root / cat / "ground_truth" / "scratch" / f"{i}_mask.png", 255)
        for i in range(3):
            dump(root / cat / "test" / "good" / f"{i}.png", base)
            dump(root / cat / "test" / "scratch" / f"{i}.png", 10)
            dump(root / cat / "ground_truth" / "scratch" / f"{i}_mask.png", 255)

    cfg = {
        "dataset_kind": "toy",
        "train_mode": "per_category",
        "image_size": 32,
        "data_root": str(root),
        "artifacts_dir": str(tmp_path / "art"),
        "models_dir": str(tmp_path / "art" / "models"),
        "device": "cpu",
        "categories": ["metal_nut", "cable"],
        "methods": {
            "patchcore": {
                "patch_size": 8,
                "stride": 8,
                "pca_dim": 4,
                "max_memory": 50,
                "n_neighbors": 1,
            }
        },
        "threshold": {
            "image": "max_f1",
            "pixel": "max_pixel_f1",
        },
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    train_fn = _load_train_module().train
    index = train_fn(cfg_path)
    assert index["train_mode"] == "per_category"
    nut = Path(index["models"]["patchcore"]["by_category"]["metal_nut"]["path"])
    cable = Path(index["models"]["patchcore"]["by_category"]["cable"]["path"])
    assert nut.exists() and cable.exists()
    assert nut != cable
    loaded = PatchCoreDetector.load(nut)
    scores, heat = loaded.predict(np.zeros((1, 32, 32, 3), dtype=np.float32))
    assert scores.shape == (1,)
    assert heat.shape == (1, 32, 32)


def test_check_gpu_refuses_apple_silicon() -> None:
    import platform
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[2] / "scripts" / "check_gpu.py"
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        assert result.returncode == 1
        assert "Apple Silicon" in result.stderr or "smoke machine" in result.stderr
    elif result.returncode == 0:
        assert "cuda_available=True" in result.stdout
