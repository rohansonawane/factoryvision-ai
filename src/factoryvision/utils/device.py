"""Select CPU or Apple MPS. Never assume CUDA on this hardware."""

from __future__ import annotations

import os

import torch


def get_device() -> torch.device:
    requested = os.environ.get("FACTORYVISION_DEVICE", "cpu").lower()
    if requested == "mps" and torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_name() -> str:
    return str(get_device())
