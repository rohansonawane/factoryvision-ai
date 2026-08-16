#!/usr/bin/env python3
"""Record local hardware/software. No secrets."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from factoryvision.utils.device import device_name
from factoryvision.utils.io import save_json


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=8).strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return "unavailable"


def main() -> None:
    usage = shutil.disk_usage("/")
    payload = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch_device": device_name(),
        "disk_free_gb": round(usage.free / (1024**3), 2),
        "uv": _run(["uv", "--version"]),
        "git": _run(["git", "--version"]),
        "docker": _run(["docker", "version", "--format", "{{.Server.Version}}"]),
        "nvidia_smi": _run(["nvidia-smi"]),
        "env_subset": {
            "FACTORYVISION_ENV": os.environ.get("FACTORYVISION_ENV"),
            "API_PORT": os.environ.get("API_PORT", "8103"),
        },
    }
    try:
        import torch

        payload["torch_version"] = torch.__version__
        payload["mps_available"] = bool(torch.backends.mps.is_available())
        payload["cuda_available"] = bool(torch.cuda.is_available())
    except ImportError:
        payload["torch_version"] = None
    dest = Path("artifacts/environment.json")
    save_json(dest, payload)
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
