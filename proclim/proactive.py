"""Proactive decision layer: risk scores, cost-sensitive thresholds, lead time."""
from __future__ import annotations

from typing import Dict

import numpy as np


def risk_score(prob: np.ndarray, uncertainty: np.ndarray, mode: str = "ucb",
               beta: float = 1.0) -> np.ndarray:
    """Combine predictive probability with epistemic uncertainty.

    ucb  : p + beta * u   (optimistic upper bound -> conservative alerting)
    lcb  : p - beta * u
    plain: p
    """
    if mode == "plain":
        return prob
    return np.clip(prob + beta * uncertainty if mode == "ucb" else prob - beta * uncertainty,
                   0.0, 1.0)


def optimal_threshold(c_fp: float = 1.0, c_fn: float = 5.0) -> float:
    """Bayes-optimal alert threshold for the given cost ratio."""
    return c_fp / (c_fp + c_fn)


def alert_metrics(y: np.ndarray, score: np.ndarray, thr: float) -> Dict[str, float]:
    pred = (score >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    far = fp / max(1, fp + tn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "far": far, "csi": tp / max(1, tp + fp + fn),
            "f1": 2 * prec * rec / max(1e-9, prec + rec)}


def expected_cost(y: np.ndarray, score: np.ndarray, thr: float,
                  c_fp: float = 1.0, c_fn: float = 5.0) -> float:
    m = alert_metrics(y, score, thr)
    return (c_fp * m["fp"] + c_fn * m["fn"]) / max(1, len(y))


def sweep_thresholds(y: np.ndarray, score: np.ndarray, c_fp: float = 1.0,
                     c_fn: float = 5.0) -> Dict[str, float]:
    grid = np.linspace(0.01, 0.99, 99)
    costs = [expected_cost(y, score, t, c_fp, c_fn) for t in grid]
    i = int(np.argmin(costs))
    return {"threshold": float(grid[i]), "cost": float(costs[i])}


def lead_time_analysis(score: np.ndarray, event: np.ndarray, thr: float,
                       window: int = 3) -> Dict[str, float]:
    """Mean warning lead (in samples) before each event onset.

    An onset is a 0->1 transition of the event series. For every onset we look
    back up to ``window`` samples and record the distance to the most recent
    alert that fired before the onset.
    """
    leads, missed = [], 0
    onsets = np.where((event[1:] == 1) & (event[:-1] == 0))[0] + 1
    for t in onsets:
        lo = max(0, t - window)
        seg = score[lo:t]
        idx = np.where(seg >= thr)[0]
        if len(idx) == 0:
            missed += 1
        else:
            leads.append(t - (lo + idx[-1]))
    return {"n_events": int(len(onsets)), "missed": int(missed),
            "mean_lead": float(np.mean(leads)) if leads else 0.0,
            "detection_rate": float(1 - missed / max(1, len(onsets)))}
