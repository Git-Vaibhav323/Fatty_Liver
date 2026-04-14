"""Classification, optional localization, and malignancy risk heads for HAMIL-Net."""

from __future__ import annotations

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """
    Three-way classification: Normal / Benign / Malignant.

    Produces calibrated logits for standard cross-entropy or focal training.
    """

    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LesionLocalizationHead(nn.Module):
    """
    Predicts a normalized axis-aligned box (x, y, w, h) in [0, 1].

    When voxel-level boxes are absent, gradients still regularize the head via
    an auxiliary attention-based loss in training.
    """

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Linear(256, 4),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MalignancyScoreHead(nn.Module):
    """
    Continuous malignancy risk in [0, 1] for clinical decision support.

    Soft targets are derived from class indices during training so the score
    aligns with ordinal disease severity on image-only setups.
    """

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
