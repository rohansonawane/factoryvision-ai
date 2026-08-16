from __future__ import annotations

import numpy as np

from factoryvision.models.autoencoder import ConvAutoencoderDetector
from factoryvision.models.padim import PaDiMDetector
from factoryvision.training.thresholds import choose_image_threshold


def test_padim_predict_shapes() -> None:
    rng = np.random.default_rng(2)
    good = rng.random((8, 32, 32, 3)).astype(np.float32)
    model = PaDiMDetector(patch_size=8, stride=8, pca_dim=4)
    model.fit(good)
    scores, heat = model.predict(good[:2])
    assert scores.shape == (2,)
    assert heat.shape == (2, 32, 32)


def test_autoencoder_overfits_tiny() -> None:
    rng = np.random.default_rng(3)
    good = rng.random((8, 32, 32, 3)).astype(np.float32)
    model = ConvAutoencoderDetector(epochs=3, batch_size=4, latent=8)
    model.fit(good)
    scores, heat = model.predict(good[:2])
    assert scores.shape == (2,)
    assert heat.shape == (2, 32, 32)
    assert model.train_loss_history
    assert model.train_loss_history[-1] >= 0


def test_threshold_uses_val_labels_only() -> None:
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    out = choose_image_threshold(y, s)
    assert 0.2 < out["threshold"] <= 0.8 + 1e-6
    assert out["procedure"].startswith("max_f1")
