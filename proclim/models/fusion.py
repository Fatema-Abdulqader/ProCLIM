"""Cross-modal gated fusion between SAR and optical token sequences."""
from __future__ import annotations

import torch
import torch.nn as nn


class CrossModalGatedFusion(nn.Module):
    """Bidirectional cross-attention followed by a learned modality gate.

    Each modality attends to the other, the enriched tokens are pooled, and a
    sigmoid gate weights the two pooled vectors according to the per-sample
    reliability of each sensor.
    """

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm_s = nn.LayerNorm(dim)
        self.norm_o = nn.LayerNorm(dim)
        self.s2o = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.o2s = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn_s = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(dim * 2, dim))
        self.ffn_o = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(dim * 2, dim))
        self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, tok_s: torch.Tensor, tok_o: torch.Tensor):
        s, o = self.norm_s(tok_s), self.norm_o(tok_o)
        attn_s, _ = self.s2o(s, o, o, need_weights=False)
        attn_o, _ = self.o2s(o, s, s, need_weights=False)
        ts = tok_s + attn_s
        to = tok_o + attn_o
        ts = ts + self.ffn_s(ts)
        to = to + self.ffn_o(to)
        return ts, to
