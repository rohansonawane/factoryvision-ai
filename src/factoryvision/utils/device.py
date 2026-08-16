"""Select CUDA, Apple MPS, or CPU. CUDA wins when the NVIDIA box has a working wheel."""

from __future__ import annotations

import os

import torch


def get_device() -> torch.device:
    requested = os.environ.get("FACTORYVISION_DEVICE", "auto").lower().strip()
    if requested in {"auto", "", "default"}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested in {"cuda", "gpu"}:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is False. "
                "Install NVIDIA wheels — see GPU_SETUP.md."
            )
        return torch.device("cuda")
    if requested == "mps":
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return torch.device("mps")
        raise RuntimeError("MPS was requested but is not available.")
    if requested == "cpu":
        return torch.device("cpu")
    raise RuntimeError(f"Unknown FACTORYVISION_DEVICE={requested}")


def device_name() -> str:
    device = get_device()
    if device.type == "cuda":
        return f"cuda:{torch.cuda.current_device()} ({torch.cuda.get_device_name(0)})"
    return str(device)


def apply_device_config(cfg: dict) -> None:
    """Honor configs/*.yaml `device:` unless the env var is already set."""
    if os.environ.get("FACTORYVISION_DEVICE"):
        return
    os.environ["FACTORYVISION_DEVICE"] = str(cfg.get("device", "auto")).lower()
