"""Vision Transformer B/16 baseline with grayscale patch embedding."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn


class ViTB16Baseline(nn.Module):
    """ViT-B/16 encoder for global context without explicit lesion modeling."""

    def __init__(self, num_classes: int = 3, pretrained: bool = True) -> None:
        super().__init__()
        self.net = timm.create_model(
            "vit_base_patch16_224",
            pretrained=pretrained,
            in_chans=3,
            num_classes=num_classes,
        )
        self.score_head = nn.Sequential(nn.Linear(self.net.num_features, 1), nn.Sigmoid())

    def forward(self, full_image: torch.Tensor, lesion_crop: torch.Tensor | None = None) -> dict:
        feat = self.net.forward_features(full_image)
        cls = feat[:, 0]
        logits = self.net.forward_head(feat)
        score = self.score_head(cls)
        return {"classification": logits, "malignancy_score": score}
