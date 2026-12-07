"""Attention primitives used by the ProCLIM encoders."""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-excitation channel recalibration."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False), nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1)).view(b, c, 1, 1)
        return x * w


class CBAM(nn.Module):
    """Convolutional block attention module (channel + spatial)."""

    def __init__(self, channels: int, reduction: int = 8, kernel: int = 7):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, channels, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(x, 1)
        mx = F.adaptive_max_pool2d(x, 1)
        ca = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        x = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True),
                                                   x.max(1, keepdim=True)[0]], dim=1)))
        return x * sa


class TransformerBlock(nn.Module):
    """Pre-norm transformer encoder block."""

    def __init__(self, dim: int, heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x


class MultiScaleTokenAggregator(nn.Module):
    """Fuse multi-resolution feature maps into one token sequence.

    Each scale is projected to a common width, flattened into tokens and tagged
    with a learned scale embedding plus a sinusoidal position embedding before a
    shallow transformer and attention pooling.
    """

    def __init__(self, in_channels: List[int], dim: int = 128, heads: int = 4,
                 depth: int = 2, dropout: float = 0.1, use_cbam: bool = True):
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(c, dim, 1) for c in in_channels])
        self.cbam = nn.ModuleList([CBAM(c) for c in in_channels]) if use_cbam else None
        self.scale_emb = nn.Parameter(torch.zeros(len(in_channels), dim))
        nn.init.trunc_normal_(self.scale_emb, std=0.02)
        self.pos_mlp = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, dropout=dropout)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.pool_score = nn.Linear(dim, 1)
        self.dim = dim

    def encode(self, feats: List[torch.Tensor]) -> torch.Tensor:
        """Return the fused token sequence (B, N, dim)."""
        tokens = []
        for i, f in enumerate(feats):
            if self.cbam is not None:
                f = self.cbam[i](f)
            f = self.proj[i](f)
            b, c, h, w = f.shape
            t = f.flatten(2).transpose(1, 2)                     # B, HW, C
            ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w),
                                    indexing="ij")
            pos = torch.stack([ys.flatten(), xs.flatten()], -1).to(f.device)
            t = t + self.scale_emb[i].unsqueeze(0).unsqueeze(0) + self.pos_mlp(pos).unsqueeze(0)
            tokens.append(t)
        x = torch.cat(tokens, dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def pool(self, x: torch.Tensor) -> torch.Tensor:
        """Attention-weighted token pooling."""
        w = torch.softmax(self.pool_score(x).squeeze(-1), dim=1)
        return (x * w.unsqueeze(-1)).sum(1)

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        return self.pool(self.encode(feats))
