"""EfficientNet-B4 backbone with standard 3-channel ImageNet stem (RGB ultrasound)."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn


class EfficientNetBackbone(nn.Module):
    """
    EfficientNet-B4 with the original pretrained 3×3 RGB stem.

    Ultrasound frames are treated as RGB tensors so ImageNet transfer applies to
    all three input channels without manual filter averaging.
    """

    def __init__(self, pretrained: bool = True, embed_dim: int = 512) -> None:
        super().__init__()
        self.base = timm.create_model(
            "efficientnet_b4",
            pretrained=pretrained,
            in_chans=3,
            num_classes=0,
            global_pool="",
        )
        self.proj = nn.Sequential(
            nn.Conv2d(1792, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) RGB tensor.

        Returns:
            Tensor of shape (B, embed_dim, 7, 7) for 224×224 inputs.
        """
        if x.dim() != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected (B,3,H,W), got {tuple(x.shape)}")
        feat = self.base.forward_features(x)
        if feat.dim() != 4:
            raise RuntimeError(f"forward_features must return NCHW, got {tuple(feat.shape)}")
        return self.proj(feat)
