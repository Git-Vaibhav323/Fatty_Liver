"""
Dual spatial-channel attention and lesion–context cross-attention for HAMIL-Net.

Radiologists integrate local lesion appearance with global liver parenchyma context;
the cross-attention branch operationalizes that reasoning in feature space.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation style channel re-weighting using avg and max pooling."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"ChannelAttention expects NCHW, got {tuple(x.shape)}")
        b, c, _, _ = x.shape
        avg = F.adaptive_avg_pool2d(x, 1).view(b, c)
        mx = F.adaptive_max_pool2d(x, 1).view(b, c)
        w = torch.sigmoid(self.mlp(avg) + self.mlp(mx)).view(b, c, 1, 1)
        return x * w


class SpatialAttention(nn.Module):
    """CBAM-style spatial map from channel-wise statistics."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=pad, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"SpatialAttention expects NCHW, got {tuple(x.shape)}")
        avg = torch.mean(x, dim=1, keepdim=True)
        mx = torch.max(x, dim=1, keepdim=True).values
        z = torch.cat([avg, mx], dim=1)
        w = torch.sigmoid(self.conv(z))
        return x * w


class DualAttentionBlock(nn.Module):
    """
    Parallel channel and spatial attention with a learnable scalar gate.

    The gate balances emphasis on channel-wise salience versus spatial focus,
    then applies a residual connection and batch norm for stable optimization.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention()
        self.gate = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ch_out = self.channel_attn(x)
        sp_out = self.spatial_attn(x)
        g = torch.sigmoid(self.gate)
        fused = g * ch_out + (1.0 - g) * sp_out
        return self.norm(fused + x)


class LesionContextAttention(nn.Module):
    """
    Cross-attention where lesion tokens query full-liver tokens.

    Lesion crops carry fine texture; the full field encodes background liver and
    artifact context needed to judge malignancy risk in ultrasound.
    """

    def __init__(self, embed_dim: int = 512, num_heads: int = 8) -> None:
        super().__init__()
        self.lesion_proj = nn.Linear(embed_dim, embed_dim)
        self.full_proj = nn.Linear(embed_dim, embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=0.1, batch_first=True
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(
        self, lesion_tokens: torch.Tensor, full_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if lesion_tokens.shape != full_tokens.shape:
            raise ValueError(
                f"Lesion and full token shapes must match, got {tuple(lesion_tokens.shape)} vs {tuple(full_tokens.shape)}"
            )
        q = self.lesion_proj(lesion_tokens)
        k = self.full_proj(full_tokens)
        v = self.full_proj(full_tokens)
        attn_out, attn_weights = self.cross_attn(
            q, k, v, need_weights=True, average_attn_weights=True
        )
        # PyTorch may return attention weights without grad to query; loss still trains via cls/score.
        out = self.norm1(attn_out + lesion_tokens)
        out2 = self.ffn(out)
        out = self.norm2(out2 + out)
        return out, attn_weights
