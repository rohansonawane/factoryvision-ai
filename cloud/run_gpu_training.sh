#!/usr/bin/env bash
# Run on a CUDA workstation only. This script refuses to start on Apple Silicon.
set -euo pipefail
if [[ "$(uname -m)" == "arm64" ]] && [[ "$(uname -s)" == "Darwin" ]]; then
  echo "Refusing: this is the Apple Silicon smoke machine, not a CUDA trainer."
  exit 1
fi
if ! command -v nvidia-smi >/dev/null; then
  echo "Refusing: nvidia-smi not found."
  exit 1
fi
echo "Example: anomalib train --config configs/cuda/anomalib_patchcore.yaml"
echo "You must supply licensed MVTec data yourself."
