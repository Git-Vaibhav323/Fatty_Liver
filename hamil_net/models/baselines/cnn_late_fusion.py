"""Late fusion of full-image and lesion crops without attention (ablation)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from models.cnn_backbone import EfficientNetBackbone


class CNNLateFusionBaseline(nn.Module):
    """
    Two independent EfficientNet encoders (late fusion) vs. HAMIL cross-attention.

    Concatenates pooled descriptors before classification to test whether
    attentional alignment adds value beyond feature stacking.
    """

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.branch_full = EfficientNetBackbone(pretrained=True, embed_dim=config.embed_dim)
        self.branch_lesion = EfficientNetBackbone(pretrained=True, embed_dim=config.embed_dim)
        self.classifier = nn.Linear(config.embed_dim * 2, config.num_classes)
        self.score_head = nn.Sequential(nn.Linear(config.embed_dim * 2, 1), nn.Sigmoid())

    def forward(self, full_image: torch.Tensor, lesion_crop: torch.Tensor | None = None) -> dict:
        if lesion_crop is None:
            lesion_crop = torch.zeros(
                full_image.shape[0], 1, 112, 112, device=full_image.device, dtype=full_image.dtype
            )
        f_full = self.branch_full(full_image)
        f_full = F.adaptive_avg_pool2d(f_full, 1).flatten(1)
        up = F.interpolate(
            lesion_crop,
            size=(full_image.shape[-2], full_image.shape[-1]),
            mode="bilinear",
            align_corners=False,
        )
        f_les = self.branch_lesion(up)
        f_les = F.adaptive_avg_pool2d(f_les, 1).flatten(1)
        cat = torch.cat([f_full, f_les], dim=1)
        logits = self.classifier(cat)
        score = self.score_head(cat)
        return {"classification": logits, "malignancy_score": score}
