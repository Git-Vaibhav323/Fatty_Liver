"""DenseNet-121 baseline (RGB) for ultrasound classification."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class DenseNet121Baseline(nn.Module):
    """DenseNet-121 encoder with a two-head output for class logits and risk score."""

    def __init__(self, num_classes: int = 3, pretrained: bool = True) -> None:
        super().__init__()
        w = models.DenseNet121_Weights.DEFAULT if pretrained else None
        self.backbone = models.densenet121(weights=w)
        in_feat = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Linear(in_feat, num_classes)
        self.score_head = nn.Sequential(nn.Linear(in_feat, 1), nn.Sigmoid())

    def forward(self, full_image: torch.Tensor, lesion_crop: torch.Tensor | None = None) -> dict:
        feat = self.backbone.features(full_image)
        feat = nn.functional.relu(feat, inplace=True)
        feat = nn.functional.adaptive_avg_pool2d(feat, (1, 1))
        feat = torch.flatten(feat, 1)
        logits = self.backbone.classifier(feat)
        score = self.score_head(feat)
        return {"classification": logits, "malignancy_score": score}
