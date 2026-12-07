"""Shared utilities: reproducibility, metrics, timing and logging."""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, r2_score)


# ----------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)
    os.environ["PYTHONHASHSEED"] = str(seed)


def configure_threads(n: int = 6) -> None:
    n = int(os.environ.get("PROCLIM_THREADS", n))
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(max(1, n // 2))
    except RuntimeError:
        pass


# ----------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------
class Timer:
    """Context manager returning wall-clock seconds."""

    def __init__(self) -> None:
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._t0


@dataclass
class Meter:
    values: list = field(default_factory=list)

    def update(self, v: float, n: int = 1) -> None:
        self.values.extend([float(v)] * n)

    @property
    def mean(self) -> float:
        return float(np.mean(self.values)) if self.values else float("nan")


# ----------------------------------------------------------------------
# Classification metrics
# ----------------------------------------------------------------------
def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           y_prob: Optional[np.ndarray] = None,
                           n_classes: Optional[int] = None) -> Dict[str, float]:
    n_classes = n_classes or int(max(y_true.max(), y_pred.max())) + 1
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }
    if y_prob is not None:
        try:
            if n_classes == 2:
                out["auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
                out["ap"] = float(average_precision_score(y_true, y_prob[:, 1]))
            else:
                out["auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr",
                                                 average="macro"))
                out["ap"] = float("nan")
        except ValueError:
            out["auc"] = float("nan")
            out["ap"] = float("nan")
        out["ece"] = float(expected_calibration_error(y_true, y_prob))
        out["brier"] = float(brier_score(y_true, y_prob))
    return out


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 15) -> float:
    conf = y_prob.max(axis=1)
    pred = y_prob.argmax(axis=1)
    acc = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return ece


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    onehot = np.zeros_like(y_prob)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((y_prob - onehot) ** 2, axis=1)))


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, class_names: Iterable[str]):
    names = list(class_names)
    p = precision_score(y_true, y_pred, average=None, zero_division=0, labels=range(len(names)))
    r = recall_score(y_true, y_pred, average=None, zero_division=0, labels=range(len(names)))
    f = f1_score(y_true, y_pred, average=None, zero_division=0, labels=range(len(names)))
    sup = np.bincount(y_true, minlength=len(names))
    return {n: {"precision": float(pi), "recall": float(ri), "f1": float(fi), "support": int(si)}
            for n, pi, ri, fi, si in zip(names, p, r, f, sup)}


# ----------------------------------------------------------------------
# Regression metrics
# ----------------------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                       sigma: Optional[np.ndarray] = None) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    err = y_pred - y_true
    denom = np.clip(np.abs(y_true), 1e-6, None)
    out = {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs(err) / denom) * 100.0),
        "smape": float(np.mean(2 * np.abs(err) / (np.abs(y_true) + np.abs(y_pred) + 1e-6)) * 100.0),
        "bias": float(np.mean(err)),
        "p90_abs_err": float(np.percentile(np.abs(err), 90)),
    }
    if sigma is not None:
        sigma = np.clip(np.asarray(sigma, dtype=np.float64).ravel(), 1e-6, None)
        z = np.abs(err) / sigma
        out["picp95"] = float(np.mean(z <= 1.96) * 100.0)
        out["pinaw"] = float(np.mean(2 * 1.96 * sigma))
        out["crps"] = float(np.mean(sigma * (z * (2 * _norm_cdf(z) - 1) + 2 * _norm_pdf(z)
                                             - 1 / np.sqrt(np.pi))))
        out["nll"] = float(np.mean(0.5 * np.log(2 * np.pi * sigma ** 2) + 0.5 * z ** 2))
    return out


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    from scipy.stats import norm
    return norm.cdf(x)


# ----------------------------------------------------------------------
# Persistence
# ----------------------------------------------------------------------
def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
