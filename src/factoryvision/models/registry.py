from __future__ import annotations

from pathlib import Path

from factoryvision.models.autoencoder import ConvAutoencoderDetector
from factoryvision.models.base import AnomalyDetector
from factoryvision.models.padim import PaDiMDetector
from factoryvision.models.patchcore import PatchCoreDetector

DETECTORS: dict[str, type[AnomalyDetector]] = {
    "patchcore": PatchCoreDetector,
    "padim": PaDiMDetector,
    "autoencoder": ConvAutoencoderDetector,
}


def build_detector(name: str, **kwargs: object) -> AnomalyDetector:
    if name not in DETECTORS:
        raise KeyError(f"Unknown detector {name}. Choose from {sorted(DETECTORS)}")
    return DETECTORS[name](**kwargs)  # type: ignore[arg-type]


def load_detector(name: str, path: Path) -> AnomalyDetector:
    if name not in DETECTORS:
        raise KeyError(f"Unknown detector {name}")
    return DETECTORS[name].load(path)
