"""Split-conformal calibration used by the proactive decision layer."""
from __future__ import annotations

import numpy as np


class APSConformal:
    """Adaptive prediction sets for classification (Romano et al., 2020)."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.q = None

    def calibrate(self, prob: np.ndarray, y: np.ndarray) -> "APSConformal":
        # nonconformity: cumulative mass of classes ranked above the true label
        order = np.argsort(-prob, axis=1)
        cum = np.cumsum(np.take_along_axis(prob, order, axis=1), axis=1)
        rank = np.argmax(order == y.reshape(-1, 1), axis=1)
        scores = cum[np.arange(len(y)), rank]
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_sets(self, prob: np.ndarray) -> np.ndarray:
        order = np.argsort(-prob, axis=1)
        cum = np.cumsum(np.take_along_axis(prob, order, axis=1), axis=1)
        mask = cum <= self.q
        mask[:, 0] = True
        sets = np.zeros_like(prob, dtype=bool)
        np.put_along_axis(sets, order, mask, axis=1)
        return sets

    def evaluate(self, prob: np.ndarray, y: np.ndarray) -> dict:
        sets = self.predict_sets(prob)
        cov = sets[np.arange(len(y)), y].mean()
        return {"coverage": float(cov), "avg_set_size": float(sets.sum(1).mean()),
                "target_coverage": 1 - self.alpha}


class CQR:
    """Conformalized quantile regression on evidential scale estimates."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.q = None

    def calibrate(self, mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> "CQR":
        z = np.abs(y - mu) / np.clip(sigma, 1e-6, None)
        n = len(z)
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q = float(np.quantile(z, level, method="higher"))
        return self

    def evaluate(self, mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> dict:
        half = self.q * np.clip(sigma, 1e-6, None)
        cover = np.abs(y - mu) <= half
        return {"coverage": float(cover.mean()), "mpiw": float((2 * half).mean()),
                "target_coverage": 1 - self.alpha}
