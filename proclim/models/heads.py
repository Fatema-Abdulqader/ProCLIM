"""Prediction heads: softmax / Dirichlet (evidential) / NIG (evidential regression)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardClassifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x):
        return {"logits": self.net(x)}


class EvidentialClassifier(nn.Module):
    """Dirichlet evidential head (Sensoy et al., 2018)."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x):
        logits = self.net(x)
        alpha = F.softplus(logits) + 1.0
        return {"logits": logits, "alpha": alpha}

    @staticmethod
    def prob(alpha: torch.Tensor) -> torch.Tensor:
        return alpha / alpha.sum(-1, keepdim=True)

    @staticmethod
    def uncertainty(alpha: torch.Tensor) -> torch.Tensor:
        """Total Dirichlet uncertainty K / S (higher = less confident)."""
        return alpha.shape[-1] / alpha.sum(-1)


class StandardRegressor(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 2 * out_dim))
        self.out_dim = out_dim

    def forward(self, x):
        o = self.net(x)
        mu, log_sigma = torch.split(o, self.out_dim, dim=-1)
        return {"mu": mu, "sigma": F.softplus(log_sigma) + 1e-3}


class NIGRegressor(nn.Module):
    """Normal-inverse-gamma evidential regressor (Amini et al., 2020)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, out_dim * 4))
        self.out_dim = out_dim

    def forward(self, x):
        o = self.net(x)
        mu, logv, loga, logb = torch.split(o, self.out_dim, dim=-1)
        v = F.softplus(logv) + 1e-4
        alpha = F.softplus(loga) + 1.0 + 1e-4
        beta = F.softplus(logb) + 1e-4
        return {"mu": mu, "v": v, "alpha": alpha, "beta": beta}

    @staticmethod
    def moments(o):
        mu = o["mu"]
        aleatoric = o["beta"] / (o["alpha"] - 1.0)
        epistemic = o["beta"] / (o["v"] * (o["alpha"] - 1.0))
        return mu, aleatoric, epistemic


# ----------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------
def evidential_classification_loss(alpha: torch.Tensor, target: torch.Tensor,
                                   lam: float = 0.05,
                                   weight: torch.Tensor | None = None) -> torch.Tensor:
    y = F.one_hot(target, alpha.shape[-1]).float()
    s = alpha.sum(-1, keepdim=True)
    p = alpha / s
    err = (y - p) ** 2
    var = alpha * (s - alpha) / (s * s * (s + 1))
    per_sample = (err + var).sum(-1)
    if weight is not None:
        per_sample = per_sample * weight[target]
    loss = per_sample.mean()
    # mild KL-style regulariser towards a flat Dirichlet prior
    reg = (torch.lgamma(s.squeeze(-1)) - torch.lgamma(alpha).sum(-1)
           + ((alpha - 1) * (torch.digamma(alpha) - torch.digamma(s))).sum(-1))
    return loss + lam * reg.mean()


def nig_loss(o, y: torch.Tensor, lam: float = 0.01) -> torch.Tensor:
    mu, v, alpha, beta = o["mu"], o["v"], o["alpha"], o["beta"]
    w = 2 * beta * (1 + v)
    nll = (0.5 * torch.log(math.pi / v) - alpha * torch.log(w)
           + (alpha + 0.5) * torch.log((y - mu) ** 2 * v + w)
           + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))
    reg = torch.abs(y - mu) * (2 * v + alpha)
    return (nll + lam * reg).mean()


def gaussian_nll(o, y: torch.Tensor) -> torch.Tensor:
    """Heteroscedastic Gaussian negative log-likelihood with a learned scale."""
    mu, sigma = o["mu"], o["sigma"]
    return (0.5 * ((y - mu) / sigma) ** 2 + torch.log(sigma)).mean()
