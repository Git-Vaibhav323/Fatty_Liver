"""Swin Transformer blocks on 7x7 CNN feature maps for long-range context."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.swin_transformer import SwinTransformerBlock


def _build_2d_sinusoidal_pos(h: int, w: int, dim: int) -> torch.Tensor:
    """Vectorized 2D sinusoidal pattern for learnable PE initialization (1, H, W, dim)."""
    grid_y, grid_x = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    grid_y = grid_y / max(h - 1, 1) * 2 * math.pi
    grid_x = grid_x / max(w - 1, 1) * 2 * math.pi
    parts = []
    for i in range(dim):
        freq = float((i // 2) + 1)
        if i % 2 == 0:
            parts.append(torch.sin(grid_y * freq).unsqueeze(-1))
        else:
            parts.append(torch.cos(grid_x * freq).unsqueeze(-1))
    pe = torch.cat(parts, dim=-1)
    if pe.shape[-1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[-1]))
    else:
        pe = pe[..., :dim]
    return pe.unsqueeze(0)


class SwinTransformerNeck(nn.Module):
    """
    A short stack of Swin blocks on spatial CNN tokens (7x7 by default).

    Window size 7 matches the spatial map from the backbone at 224px input so
    each window can cover the full liver when the feature map is 7x7.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        num_blocks: int = 4,
        num_heads: int = 8,
        spatial_size: int = 7,
    ) -> None:
        super().__init__()
        self.spatial_size = spatial_size
        self.embed_dim = embed_dim
        pe = _build_2d_sinusoidal_pos(spatial_size, spatial_size, embed_dim)
        self.pos_embed = nn.Parameter(pe)
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            shift = 0 if i % 2 == 0 else min(3, spatial_size // 2)
            self.blocks.append(
                SwinTransformerBlock(
                    dim=embed_dim,
                    input_resolution=(spatial_size, spatial_size),
                    num_heads=num_heads,
                    window_size=spatial_size,
                    shift_size=shift,
                    mlp_ratio=4.0,
                    proj_drop=0.0,
                    attn_drop=0.0,
                    drop_path=0.0,
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) with H=W=spatial_size.

        Returns:
            (B, H*W, C) enriched token sequence.
        """
        if x.dim() != 4:
            raise ValueError(f"Expected NCHW, got {tuple(x.shape)}")
        b, c, h, w = x.shape
        if h != self.spatial_size or w != self.spatial_size:
            raise ValueError(
                f"Expected spatial ({self.spatial_size},{self.spatial_size}), got ({h},{w})"
            )
        if c != self.embed_dim:
            raise ValueError(f"Expected {self.embed_dim} channels, got {c}")
        tok = x.permute(0, 2, 3, 1)
        tok = tok + self.pos_embed.to(dtype=tok.dtype, device=tok.device)
        for block in self.blocks:
            tok = block(tok)
        tok = tok.reshape(b, h * w, c)
        return tok
