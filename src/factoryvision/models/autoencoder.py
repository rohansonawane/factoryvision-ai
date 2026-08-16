"""Tiny convolutional autoencoder baseline (reconstruction error)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from factoryvision.models.base import AnomalyDetector
from factoryvision.utils.device import get_device


class ConvAutoencoder(nn.Module):
    def __init__(self, latent: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, latent, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ConvAutoencoderDetector(AnomalyDetector):
    name = "autoencoder"
    version = "0.1.0"

    def __init__(
        self,
        epochs: int = 25,
        batch_size: int = 8,
        lr: float = 1e-3,
        latent: int = 32,
        seed: int = 42,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.latent = latent
        self.seed = seed
        self.device = get_device()
        self.net = ConvAutoencoder(latent=latent)
        self.train_loss_history: list[float] = []
        self.score_percentile = 99.0
        self.heatmap_sigma = 1.0

    def fit(self, images: np.ndarray) -> None:
        torch.manual_seed(self.seed)
        self.net = ConvAutoencoder(latent=self.latent).to(self.device)
        tensor = _to_nchw(images)
        loader = DataLoader(
            TensorDataset(tensor),
            batch_size=min(self.batch_size, len(tensor)),
            shuffle=True,
            pin_memory=self.device.type == "cuda",
        )
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.epochs, 1))
        mse_fn = nn.MSELoss()
        l1_fn = nn.L1Loss()
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda") if use_amp else None
        self.net.train()
        self.train_loss_history = []
        for _ in range(self.epochs):
            running = 0.0
            n_batches = 0
            for (batch,) in loader:
                batch = batch.to(self.device, non_blocking=self.device.type == "cuda")
                noisy = (batch + 0.02 * torch.randn_like(batch)).clamp(0, 1)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", enabled=use_amp):
                    recon = self.net(noisy)
                    loss = mse_fn(recon, batch) + 0.5 * l1_fn(recon, batch)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
                running += float(loss.detach().float().item())
                n_batches += 1
            sched.step()
            self.train_loss_history.append(running / max(n_batches, 1))
        self.net.eval()

    @torch.no_grad()
    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.net = self.net.to(self.device)
        self.net.eval()
        tensor = _to_nchw(images).to(self.device)
        recon = self.net(tensor).clamp(0, 1)
        err = (tensor - recon).abs().mean(dim=1)
        heatmaps = err.detach().cpu().numpy().astype(np.float32)
        from factoryvision.inference.postprocess import smooth_heatmaps

        heatmaps = smooth_heatmaps(heatmaps, sigma=self.heatmap_sigma)
        # Local defects are drowned by a global mean; use a high percentile like PatchCore/PaDiM max.
        flat = heatmaps.reshape(heatmaps.shape[0], -1)
        image_scores = np.percentile(flat, self.score_percentile, axis=1).astype(np.float32)
        return image_scores, heatmaps

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.cpu().state_dict(),
                "latent": self.latent,
                "image_threshold": self.image_threshold,
                "pixel_threshold": self.pixel_threshold,
                "epochs": self.epochs,
                "train_loss_history": self.train_loss_history,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> ConvAutoencoderDetector:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except (TypeError, RuntimeError):
            payload = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(latent=int(payload.get("latent", 32)))
        model.net = ConvAutoencoder(latent=model.latent)
        model.net.load_state_dict(payload["state_dict"])
        model.net.eval()
        model.image_threshold = float(payload.get("image_threshold", 0.5))
        model.pixel_threshold = float(payload.get("pixel_threshold", 0.5))
        model.train_loss_history = list(payload.get("train_loss_history", []))
        return model


def _to_nchw(images: np.ndarray) -> torch.Tensor:
    arr = np.transpose(images.astype(np.float32), (0, 3, 1, 2))
    return torch.from_numpy(arr)
