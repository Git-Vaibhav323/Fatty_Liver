"""Plain EfficientNet-B4 classifier without attention or transformer neck."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn


class EfficientNetB4Baseline(nn.Module):
    """Single-stream EfficientNet-B4 for fair comparison against the full HAMIL pipeline."""

    def __init__(self, num_classes: int = 3, pretrained: bool = True) -> None:
        super().__init__()
        self.net = timm.create_model(
            "efficientnet_b4",
            pretrained=pretrained,
            in_chans=3,
            num_classes=num_classes,
        )
        self.score_head = nn.Sequential(nn.Linear(self.net.num_features, 1), nn.Sigmoid())

    def forward(self, full_image: torch.Tensor, lesion_crop: torch.Tensor | None = None) -> dict:
        feat = self.net.forward_features(full_image)
        feat = self.net.global_pool(feat)
        logits = self.net.classifier(feat)
        score = self.score_head(feat)
        return {"classification": logits, "malignancy_score": score}
