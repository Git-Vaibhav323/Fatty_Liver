"""ResNet-50 baseline (RGB ImageNet stem) for ultrasound classification."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class ResNet50Baseline(nn.Module):
    """Standard ImageNet ResNet-50 (3-channel). Ignores lesion crops."""

    def __init__(self, num_classes: int = 3, pretrained: bool = True) -> None:
        super().__init__()
        w = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=w)
        in_feat = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_feat, num_classes)
        self.score_head = nn.Sequential(nn.Linear(in_feat, 1), nn.Sigmoid())

    def forward(self, full_image: torch.Tensor, lesion_crop: torch.Tensor | None = None) -> dict:
        x = self.backbone.conv1(full_image)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        feat = torch.flatten(x, 1)
        logits = self.backbone.fc(feat)
        score = self.score_head(feat)
        return {"classification": logits, "malignancy_score": score}
