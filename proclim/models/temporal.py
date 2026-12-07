"""Temporal models: dual-path transformer + dilated TCN with gated fusion."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import TransformerBlock
from .heads import EvidentialClassifier, NIGRegressor, StandardClassifier, StandardRegressor


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class CausalTCN(nn.Module):
    """Stack of dilated causal convolutions with residual connections."""

    def __init__(self, dim: int, dilations=(1, 2, 4, 8), kernel: int = 3, dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList()
        for d in dilations:
            pad = (kernel - 1) * d // 2 * 2
            self.blocks.append(nn.Sequential(
                nn.Conv1d(dim, dim, kernel, dilation=d, padding=pad), nn.GELU(),
                nn.Dropout(dropout), nn.Conv1d(dim, dim, 1)))
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # B, L, D
        h = x.transpose(1, 2)
        for blk in self.blocks:
            out = blk(h)
            out = out[..., -h.shape[-1]:]                    # crop to causal length
            h = h + self.drop(out)
        return self.norm(h.transpose(1, 2))


class ProCLIMTemporal(nn.Module):
    """Dual-path temporal encoder with gated branch fusion and evidential heads."""

    def __init__(self, n_vars: int, dim: int = 64, heads: int = 4, depth: int = 2,
                 dropout: float = 0.1, use_transformer: bool = True, use_tcn: bool = True,
                 n_classes: Optional[int] = None, n_targets: Optional[int] = None,
                 evidential: bool = True, tcn_dilations=(1, 2, 4, 8)):
        super().__init__()
        self.use_transformer = use_transformer
        self.use_tcn = use_tcn
        self.embed = nn.Linear(n_vars, dim)
        self.pos = PositionalEncoding(dim)
        self.drop = nn.Dropout(dropout)
        if use_transformer:
            self.blocks = nn.ModuleList([TransformerBlock(dim, heads, dropout=dropout)
                                         for _ in range(depth)])
            self.norm_t = nn.LayerNorm(dim)
        if use_tcn:
            self.tcn = CausalTCN(dim, tcn_dilations, dropout=dropout)
        if use_transformer and use_tcn:
            self.gate = nn.Sequential(nn.Linear(4 * dim, dim), nn.GELU(), nn.Linear(dim, 1))
        feat_dim = 2 * dim
        self.cls_head = None
        self.reg_head = None
        if n_classes:
            self.cls_head = (EvidentialClassifier if evidential else StandardClassifier)(
                feat_dim, n_classes, hidden=128, dropout=dropout)
        if n_targets:
            self.reg_head = (NIGRegressor if evidential else StandardRegressor)(
                feat_dim, n_targets, hidden=128, dropout=dropout)

    @staticmethod
    def _pool(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.mean(1), x[:, -1]], dim=-1)

    def forward(self, x: torch.Tensor):
        h = self.drop(self.pos(self.embed(x)))
        zs = []
        if self.use_transformer:
            t = h
            for blk in self.blocks:
                t = blk(t)
            zs.append(self._pool(self.norm_t(t)))
        if self.use_tcn:
            zs.append(self._pool(self.tcn(h)))
        if len(zs) == 2:
            g = torch.sigmoid(self.gate(torch.cat(zs, -1)))
            z = g * zs[0] + (1 - g) * zs[1]
        else:
            z = zs[0]
        out = {"feat": z}
        if self.cls_head is not None:
            out["cls"] = self.cls_head(z)
        if self.reg_head is not None:
            out["reg"] = self.reg_head(z)
        return out


class RecurrentBaseline(nn.Module):
    """LSTM / GRU baseline returning the same output dictionary."""

    def __init__(self, n_vars: int, dim: int = 64, layers: int = 1, kind: str = "lstm",
                 dropout: float = 0.1, n_classes: Optional[int] = None,
                 n_targets: Optional[int] = None, bidirectional: bool = False):
        super().__init__()
        rnn = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = rnn(n_vars, dim, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0,
                       bidirectional=bidirectional)
        feat_dim = dim * (2 if bidirectional else 1) * 2
        self.cls_head = StandardClassifier(feat_dim, n_classes, 128, dropout) if n_classes else None
        self.reg_head = StandardRegressor(feat_dim, n_targets, 128, dropout) if n_targets else None

    def forward(self, x):
        h, _ = self.rnn(x)
        z = torch.cat([h.mean(1), h[:, -1]], dim=-1)
        out = {"feat": z}
        if self.cls_head is not None:
            out["cls"] = self.cls_head(z)
        if self.reg_head is not None:
            out["reg"] = self.reg_head(z)
        return out


class CNNBaseline(nn.Module):
    """1-D CNN baseline (temporal convolution without attention)."""

    def __init__(self, n_vars: int, dim: int = 64, n_classes: Optional[int] = None,
                 n_targets: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_vars, dim, 5, padding=2), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(dim, dim * 2, 5, padding=2), nn.GELU(), nn.AdaptiveAvgPool1d(8))
        feat_dim = dim * 2 * 8
        self.cls_head = StandardClassifier(feat_dim, n_classes, 128, dropout) if n_classes else None
        self.reg_head = StandardRegressor(feat_dim, n_targets, 128, dropout) if n_targets else None

    def forward(self, x):
        h = self.net(x.transpose(1, 2)).flatten(1)
        out = {"feat": h}
        if self.cls_head is not None:
            out["cls"] = self.cls_head(h)
        if self.reg_head is not None:
            out["reg"] = self.reg_head(h)
        return out
