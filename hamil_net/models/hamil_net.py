"""HAMIL-Net: dual-branch, attention-enriched liver ultrasound classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from models.cnn_backbone import EfficientNetBackbone
from models.dual_attention import DualAttentionBlock, LesionContextAttention
from models.task_heads import (
    ClassificationHead,
    LesionLocalizationHead,
    MalignancyScoreHead,
)
from models.transformer_neck import SwinTransformerNeck


class HAMILNet(nn.Module):
    """
    Hybrid Attention-based Multi-task Image-Lesion Network.

    A single EfficientNet trunk processes both the full field and an upsampled
    lesion crop; dual attention refines each stream, a Swin neck models global
    interactions on the liver branch, and lesion tokens cross-attend to liver
    tokens before fusion and multi-task prediction.
    """

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.shared_backbone = EfficientNetBackbone(
            pretrained=True, embed_dim=config.embed_dim
        )
        self.dual_attn_full = DualAttentionBlock(config.embed_dim)
        self.dual_attn_lesion = DualAttentionBlock(config.embed_dim)
        self.transformer_neck = SwinTransformerNeck(
            embed_dim=config.embed_dim,
            num_blocks=config.num_swin_blocks,
            num_heads=config.num_attention_heads,
        )
        self.lesion_context_attn = LesionContextAttention(
            config.embed_dim, config.num_attention_heads
        )
        self.fusion = nn.Sequential(
            nn.Linear(config.embed_dim * 2, config.embed_dim),
            nn.LayerNorm(config.embed_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.cls_head = ClassificationHead(config.embed_dim, config.num_classes)
        self.loc_head = LesionLocalizationHead(config.embed_dim)
        self.score_head = MalignancyScoreHead(config.embed_dim)

    def forward(self, full_image: torch.Tensor, lesion_crop: torch.Tensor) -> dict:
        if full_image.dim() != 4 or lesion_crop.dim() != 4:
            raise ValueError("full_image and lesion_crop must be 4D tensors")
        feat_full = self.shared_backbone(full_image)
        feat_full = self.dual_attn_full(feat_full)
        tokens_full = self.transformer_neck(feat_full)

        lesion_up = F.interpolate(
            lesion_crop, size=(self.config.img_size, self.config.img_size), mode="bilinear", align_corners=False
        )
        feat_lesion = self.shared_backbone(lesion_up)
        feat_lesion = self.dual_attn_lesion(feat_lesion)
        b, c, h, w = feat_lesion.shape
        tokens_lesion = feat_lesion.flatten(2).transpose(1, 2)

        tokens_lesion, attn_weights = self.lesion_context_attn(tokens_lesion, tokens_full)

        repr_full = tokens_full.mean(dim=1)
        repr_lesion = tokens_lesion.mean(dim=1)
        fused = self.fusion(torch.cat([repr_full, repr_lesion], dim=1))

        return {
            "classification": self.cls_head(fused),
            "localization": self.loc_head(fused),
            "malignancy_score": self.score_head(fused),
            "attn_weights": attn_weights,
            "fused_repr": fused,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
