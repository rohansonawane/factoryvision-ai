"""Frozen ImageNet CNN feature maps for PatchCore / PaDiM (CUDA workstation).

RGB-patch detectors stay the default on Apple Silicon so tests never download
Wide-ResNet weights. Set `backbone: resnet18` or `wide_resnet50_2` in a CUDA config.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from factoryvision.utils.device import get_device

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SUPPORTED_BACKBONES = ("resnet18", "wide_resnet50_2")


def _load_torchvision_backbone(name: str) -> nn.Module:
    try:
        from torchvision.models import (
            ResNet18_Weights,
            Wide_ResNet50_2_Weights,
            resnet18,
            wide_resnet50_2,
        )
    except ImportError as exc:
        raise RuntimeError(
            "CNN backbones need torchvision. On the GPU machine run: "
            "uv sync --extra gpu  (see GPU_SETUP.md)"
        ) from exc
    if name == "resnet18":
        return resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if name == "wide_resnet50_2":
        return wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
    raise ValueError(f"Unsupported backbone {name}. Choose from {SUPPORTED_BACKBONES}")


class FeatureExtractor(nn.Module):
    """ResNet stages → concatenated feature map (N, C, Gh, Gw)."""

    def __init__(self, backbone: str, layers: Sequence[str]) -> None:
        super().__init__()
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone {backbone}")
        if not layers:
            raise ValueError("layers must be non-empty")
        net = _load_torchvision_backbone(backbone)
        self.backbone_name = backbone
        self.layers = tuple(layers)
        self.stem = nn.Sequential(
            net.conv1,  # type: ignore[arg-type]
            net.bn1,  # type: ignore[arg-type]
            net.relu,  # type: ignore[arg-type]
            net.maxpool,  # type: ignore[arg-type]
        )
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4
        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats: dict[str, torch.Tensor] = {}
        x = self.stem(x)
        x = self.layer1(x)
        feats["layer1"] = x
        x = self.layer2(x)
        feats["layer2"] = x
        x = self.layer3(x)
        feats["layer3"] = x
        x = self.layer4(x)
        feats["layer4"] = x
        selected = []
        for name in self.layers:
            if name not in feats:
                raise KeyError(f"Unknown layer {name}")
            selected.append(feats[name])
        target_h, target_w = selected[0].shape[-2:]
        aligned = [
            torch.nn.functional.interpolate(
                feat, size=(target_h, target_w), mode="bilinear", align_corners=False
            )
            for feat in selected
        ]
        return torch.cat(aligned, dim=1)


class FrozenBackbone:
    def __init__(self, backbone: str, layers: Sequence[str], batch_size: int = 8) -> None:
        self.backbone = backbone
        self.layers = tuple(layers)
        self.batch_size = max(1, int(batch_size))
        self.device = get_device()
        self.net = FeatureExtractor(backbone, self.layers).to(self.device)
        self.net.eval()
        mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self._mean = mean
        self._std = std

    def embed(self, images: np.ndarray) -> np.ndarray:
        """images (N,H,W,3) float32 [0,1] → (N, C, Gh, Gw) float32."""
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("Expected images shaped (N, H, W, 3)")
        chunks: list[np.ndarray] = []
        n = images.shape[0]
        use_amp = self.device.type == "cuda"
        with torch.inference_mode():
            for start in range(0, n, self.batch_size):
                batch = images[start : start + self.batch_size]
                tensor = torch.from_numpy(np.transpose(batch, (0, 3, 1, 2))).to(
                    self.device, dtype=torch.float32
                )
                tensor = (tensor - self._mean) / self._std
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        feats = self.net(tensor)
                else:
                    feats = self.net(tensor)
                chunks.append(feats.float().cpu().numpy())
        return np.concatenate(chunks, axis=0)
