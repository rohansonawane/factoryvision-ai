#!/usr/bin/env bash
# Run on a CUDA workstation only. This script refuses to start on Apple Silicon.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
python3 scripts/check_gpu.py
CONFIG="${1:-configs/cuda/mvtec_single.yaml}"
echo "Training with ${CONFIG}"
make gpu-train GPU_CONFIG="$CONFIG"
make gpu-eval GPU_CONFIG="$CONFIG"
