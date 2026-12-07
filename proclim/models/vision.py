"""Vision encoders, multi-scale feature caching and the ProCLIM vision models."""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torchvision.models.feature_extraction import create_feature_extractor

from .attention import MultiScaleTokenAggregator
from .fusion import CrossModalGatedFusion
from .heads import EvidentialClassifier, StandardClassifier


def _vit_at_64(pretrained: bool = True) -> nn.Module:
    """ViT-B/16 evaluated on 64x64 tiles.

    The ImageNet checkpoint is defined at 224x224 (14x14 patches); we rebuild the
    network for 4x4 patches and interpolate the positional grid, which preserves
    the pretrained filters while cutting attention cost by a factor of twelve.
    """
    dst = tvm.vit_b_16(weights=None, image_size=64)
    if not pretrained:
        return dst
    src = tvm.vit_b_16(weights="IMAGENET1K_V1")
    sd_src, sd_dst = src.state_dict(), dst.state_dict()
    for k, v in sd_dst.items():
        if k == "encoder.pos_embedding":
            cls, grid = sd_src[k][:, :1], sd_src[k][:, 1:]
            side = int(round(grid.shape[1] ** 0.5))
            grid = grid.reshape(1, side, side, -1).permute(0, 3, 1, 2)
            grid = F.interpolate(grid, size=(4, 4), mode="bilinear", align_corners=False)
            grid = grid.permute(0, 2, 3, 1).reshape(1, 16, -1)
            sd_dst[k] = torch.cat([cls, grid], dim=1)
        elif k in sd_src and sd_src[k].shape == v.shape:
            sd_dst[k] = sd_src[k]
    dst.load_state_dict(sd_dst)
    return dst


# name -> (builder(pretrained: bool), return_nodes, channels in node order, kind)
BACKBONES: Dict[str, Tuple] = {
    "resnet18": (lambda p: tvm.resnet18(weights="IMAGENET1K_V1" if p else None),
                 ["layer3", "layer4"], [256, 512], "cnn"),
    "resnet50": (lambda p: tvm.resnet50(weights="IMAGENET1K_V2" if p else None),
                 ["layer3", "layer4"], [1024, 2048], "cnn"),
    "mobilenet_v3_large": (lambda p: tvm.mobilenet_v3_large(weights="IMAGENET1K_V2" if p else None),
                           ["features.12", "features.16"], [112, 960], "cnn"),
    "efficientnet_b0": (lambda p: tvm.efficientnet_b0(weights="IMAGENET1K_V1" if p else None),
                        ["features.5", "features.8"], [112, 1280], "cnn"),
    "densenet121": (lambda p: tvm.densenet121(weights="IMAGENET1K_V1" if p else None),
                    ["features.denseblock3", "features.denseblock4"], [1024, 1024], "cnn"),
    "convnext_tiny": (lambda p: tvm.convnext_tiny(weights="IMAGENET1K_V1" if p else None),
                      ["features.5", "features.7"], [384, 768], "cnn"),
    "vit_b_16": (lambda p: _vit_at_64(p), ["encoder.ln"], [768], "vit"),
}


class FeatureExtractor(nn.Module):
    """Wraps a torchvision backbone and returns the selected multi-scale maps."""

    def __init__(self, name: str, in_channels: int = 3, pretrained: bool = True):
        super().__init__()
        builder, nodes, channels, kind = BACKBONES[name]
        self.net = builder(pretrained)
        if in_channels != 3:
            self._adapt_stem(in_channels)
        self.extractor = create_feature_extractor(
            self.net, return_nodes={n: n.replace(".", "_") for n in nodes})
        self.nodes = nodes
        self.channels = channels
        self.kind = kind

    def _find_stem(self):
        net = self.net
        if isinstance(getattr(net, "conv1", None), nn.Conv2d):
            return net, "conv1", net.conv1
        if hasattr(net, "features"):
            f = net.features
            if isinstance(f[0], nn.Conv2d):
                return f, "0", f[0]
            if hasattr(f, "conv0") and isinstance(f.conv0, nn.Conv2d):
                return f, "conv0", f.conv0
            if isinstance(f[0], nn.Sequential) and isinstance(f[0][0], nn.Conv2d):
                return f[0], "0", f[0][0]
        raise ValueError("stem not found for this backbone")

    def _adapt_stem(self, in_ch: int) -> None:
        parent, attr, conv = self._find_stem()
        new = nn.Conv2d(in_ch, conv.out_channels, conv.kernel_size, conv.stride,
                        conv.padding, bias=False)
        with torch.no_grad():
            new.weight[:] = conv.weight.mean(1, keepdim=True).repeat(1, in_ch, 1, 1)
        setattr(parent, attr, new)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        out = self.extractor(x)
        feats = []
        for n in self.nodes:
            f = out[n.replace(".", "_")]
            if f.ndim == 3:                              # ViT token output
                f = f[:, 1:, :]                          # drop CLS
                h = w = int(round(f.shape[1] ** 0.5))
                f = f.transpose(1, 2).reshape(f.shape[0], f.shape[2], h, w)
            feats.append(f)
        return feats


class ProCLIMVision(nn.Module):
    """Encoder-agnostic transfer head: CBAM + multi-scale tokens + evidential head."""

    def __init__(self, in_channels: List[int], n_classes: int, dim: int = 128,
                 heads: int = 4, depth: int = 2, dropout: float = 0.2,
                 use_cbam: bool = True, evidential: bool = True, hidden: int = 256):
        super().__init__()
        self.agg = MultiScaleTokenAggregator(in_channels, dim, heads, depth, dropout, use_cbam)
        head_cls = EvidentialClassifier if evidential else StandardClassifier
        self.head = head_cls(dim, n_classes, hidden, dropout)

    def forward(self, feats: List[torch.Tensor]):
        z = self.agg(feats)
        return self.head(z)


class StandardVision(nn.Module):
    """Non-adaptive baseline: global average pooling of every scale + MLP softmax head."""

    def __init__(self, in_channels: List[int], n_classes: int, hidden: int = 256,
                 dropout: float = 0.2):
        super().__init__()
        self.head = StandardClassifier(int(sum(in_channels)), n_classes, hidden, dropout)

    def forward(self, feats: List[torch.Tensor]):
        z = torch.cat([f.mean(dim=(2, 3)) for f in feats], dim=1)
        return self.head(z)


class ProCLIMFlood(nn.Module):
    """Cross-modal SAR + optical model with gated fusion."""

    def __init__(self, sar_ch: List[int], opt_ch: List[int], n_classes: int = 2,
                 dim: int = 128, heads: int = 4, depth: int = 2, dropout: float = 0.2,
                 use_cbam: bool = True, evidential: bool = True, fuse: bool = True,
                 modality: str = "both"):
        super().__init__()
        self.modality = modality
        self.fuse = fuse
        if modality in ("both", "sar"):
            self.sar = MultiScaleTokenAggregator(sar_ch, dim, heads, depth, dropout, use_cbam)
        if modality in ("both", "optical"):
            self.opt = MultiScaleTokenAggregator(opt_ch, dim, heads, depth, dropout, use_cbam)
        if modality == "both":
            self.fusion = CrossModalGatedFusion(dim, heads, dropout) if fuse else None
            self.opt_proj = None if fuse else nn.Linear(dim, dim)
        self.pool = nn.Linear(dim, 1)
        head_cls = EvidentialClassifier if evidential else StandardClassifier
        self.head = head_cls(dim, n_classes, 256, dropout)

    @staticmethod
    def _pool(tokens: torch.Tensor, score: nn.Linear) -> torch.Tensor:
        w = torch.softmax(score(tokens).squeeze(-1), dim=1)
        return (tokens * w.unsqueeze(-1)).sum(1)

    def forward(self, feats_sar, feats_opt):
        if self.modality == "sar":
            z = self._pool(self.sar.encode(feats_sar), self.pool)
        elif self.modality == "optical":
            z = self._pool(self.opt.encode(feats_opt), self.pool)
        else:
            ts, to = self.sar.encode(feats_sar), self.opt.encode(feats_opt)
            if self.fuse:
                ts, to = self.fusion(ts, to)
                z = self._pool(ts, self.pool)
            else:   # late fusion baseline
                z = 0.5 * (self._pool(ts, self.pool) + self.opt_proj(self._pool(to, self.pool)))
        return self.head(z)


class StandardFlood(nn.Module):
    """Concatenation-fusion baseline: global average pooling of both sensors + MLP head."""

    def __init__(self, sar_ch: List[int], opt_ch: List[int], n_classes: int = 2,
                 hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        in_dim = int(sum(sar_ch) + sum(opt_ch))
        self.head = StandardClassifier(in_dim, n_classes, hidden, dropout)

    def forward(self, feats_sar, feats_opt):
        z = torch.cat([f.mean(dim=(2, 3)) for f in feats_sar]
                      + [f.mean(dim=(2, 3)) for f in feats_opt], dim=1)
        return self.head(z)
