"""Vision experiments on cached frozen-backbone features."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset

from ..models.heads import evidential_classification_loss
from ..models.vision import ProCLIMFlood, ProCLIMVision, StandardFlood, StandardVision
from ..utils import (classification_metrics, configure_threads, count_parameters,
                     per_class_report, set_seed)

from ..paths import PROCESSED_DATA_DIR as PROC, CACHE_DIR as CACHE


@dataclass
class VisionConfig:
    dataset: str = "eurosat"
    backbone: str = "resnet18"
    model: str = "proclim"          # proclim | standard | no_cbam | single_scale | no_transformer
    epochs: int = 40
    lr: float = 1e-3
    wd: float = 1e-4
    batch: int = 256
    dropout: float = 0.2
    dim: int = 128
    heads: int = 4
    depth: int = 2
    seed: int = 42
    fusion: bool = True
    modality: str = "both"          # both | sar | optical
    evidential: bool = True
    patience: int = 12
    lam: float = 0.005
    tag: str = ""


class FeatDataset(Dataset):
    """Holds cached feature maps (and optionally a second stream)."""

    def __init__(self, x: List[torch.Tensor], y: torch.Tensor,
                 opt: Optional[List[torch.Tensor]] = None):
        self.x, self.y, self.opt = x, y, opt

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> Dict:
        d = {"x": [t[i] for t in self.x], "y": self.y[i]}
        if self.opt is not None:
            d["o"] = [t[i] for t in self.opt]
        return d


# ----------------------------------------------------------------------
# data helpers
# ----------------------------------------------------------------------
def dataset_arrays(dataset: str) -> Dict[str, np.ndarray]:
    return dict(np.load(f"{PROC}/{dataset}.npz"))


def load_cached(dataset: str, backbone: str, stream: Optional[str] = None) -> List[np.ndarray]:
    base = f"{CACHE}/{dataset}/{stream + '_' if stream else ''}{backbone}"
    meta = json.load(open(f"{base}/meta.json"))
    return [np.load(f"{base}/s{k}.npy", mmap_mode="r") for k in range(len(meta["shapes"]))]


def to_tensors(arrs: List[np.ndarray], idx: np.ndarray) -> List[torch.Tensor]:
    idx = np.sort(idx)
    return [torch.from_numpy(np.asarray(a[idx], dtype=np.float32)) for a in arrs]


def class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    cnt = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = cnt.sum() / (n_classes * np.clip(cnt, 1, None))
    return torch.tensor(w, dtype=torch.float32)


def class_names(dataset: str) -> List[str]:
    if dataset == "eurosat":
        return json.load(open(f"{PROC}/eurosat_meta.json"))["classes"]
    return ["NoFlood", "Flood"]


# ----------------------------------------------------------------------
# model factory
# ----------------------------------------------------------------------
def build_model(cfg: VisionConfig, in_ch: List[int], n_classes: int,
                opt_ch: Optional[List[int]] = None):
    kw = dict(n_classes=n_classes, dim=cfg.dim, heads=cfg.heads, depth=cfg.depth,
              dropout=cfg.dropout)
    if cfg.dataset == "flood":
        if cfg.model == "standard":
            return StandardFlood(in_ch, opt_ch, n_classes, hidden=256, dropout=cfg.dropout)
        return ProCLIMFlood(in_ch, opt_ch, use_cbam=cfg.model != "no_cbam",
                            evidential=cfg.evidential, fuse=cfg.fusion,
                            modality=cfg.modality, **kw)
    if cfg.model == "standard":
        return StandardVision(in_ch, n_classes, hidden=kw["dim"] * 2, dropout=cfg.dropout)
    use_cbam = cfg.model != "no_cbam"
    depth = 0 if cfg.model == "no_transformer" else cfg.depth
    ch = in_ch[-1:] if cfg.model == "single_scale" else in_ch
    return ProCLIMVision(ch, use_cbam=use_cbam, evidential=cfg.evidential,
                         **{**kw, "depth": depth})


def gap_features(arrs: List[np.ndarray], idx: np.ndarray) -> np.ndarray:
    idx = np.sort(idx)
    return np.concatenate([np.asarray(a[idx], dtype=np.float32).mean(axis=(2, 3))
                           for a in arrs], axis=1)


# ----------------------------------------------------------------------
# evaluation / calibration
# ----------------------------------------------------------------------
def predict(model, loader, cfg) -> Dict[str, np.ndarray]:
    model.eval()
    probs, ys, uncs = [], [], []
    with torch.no_grad():
        for b in loader:
            out = model(b["x"], b["o"]) if cfg.dataset == "flood" else model(b["x"])
            if "alpha" in out:
                a = out["alpha"]
                p = a / a.sum(-1, keepdim=True)
                u = a.shape[-1] / a.sum(-1)
            else:
                p = torch.softmax(out["logits"], -1)
                u = -(p * torch.log(p.clamp_min(1e-8))).sum(-1) / np.log(p.shape[-1])
            probs.append(p.numpy()); ys.append(b["y"].numpy()); uncs.append(u.numpy())
    return {"prob": np.concatenate(probs), "y": np.concatenate(ys),
            "unc": np.concatenate(uncs)}


def fit_temperature(prob: np.ndarray, y: np.ndarray) -> float:
    logits = torch.from_numpy(np.log(np.clip(prob, 1e-8, 1.0)))
    yt = torch.from_numpy(y)
    best_t, best_nll = 1.0, 1e9
    for t in np.geomspace(0.15, 5.0, 40):
        nll = F.cross_entropy(logits / t, yt).item()
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def apply_temperature(prob: np.ndarray, t: float) -> np.ndarray:
    logits = np.log(np.clip(prob, 1e-8, 1.0)) / t
    logits -= logits.max(1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


# ----------------------------------------------------------------------
# training
# ----------------------------------------------------------------------
def train(cfg: VisionConfig, verbose: bool = True) -> Dict:
    configure_threads(6)
    set_seed(cfg.seed)
    d = dataset_arrays(cfg.dataset)
    y_all = d["y"].astype(np.int64)
    split = d["split"]
    n_classes = int(y_all.max()) + 1
    tr_idx, va_idx, te_idx = (np.where(split == s)[0] for s in (0, 1, 2))

    if cfg.dataset == "flood":
        sar, optf = load_cached("flood", cfg.backbone, "sar"), load_cached("flood", cfg.backbone, "opt")
        tr_x, va_x, te_x = to_tensors(sar, tr_idx), to_tensors(sar, va_idx), to_tensors(sar, te_idx)
        tr_o, va_o, te_o = to_tensors(optf, tr_idx), to_tensors(optf, va_idx), to_tensors(optf, te_idx)
        in_ch, opt_ch = [a.shape[1] for a in sar], [a.shape[1] for a in optf]
        model = build_model(cfg, in_ch, n_classes, opt_ch)
    else:
        feats = load_cached(cfg.dataset, cfg.backbone)
        if cfg.model == "single_scale":
            feats = feats[-1:]
        tr_x, va_x, te_x = to_tensors(feats, tr_idx), to_tensors(feats, va_idx), to_tensors(feats, te_idx)
        tr_o = va_o = te_o = None
        model = build_model(cfg, [f.shape[1] for f in feats], n_classes)

    y_tr, y_va, y_te = (torch.from_numpy(y_all[i]) for i in (tr_idx, va_idx, te_idx))
    mk = lambda x, o, y, sh: DataLoader(FeatDataset(x, y, o), batch_size=cfg.batch,
                                        shuffle=sh, drop_last=False)
    tr_loader, va_loader, te_loader = mk(tr_x, tr_o, y_tr, True), mk(va_x, va_o, y_va, False), \
        mk(te_x, te_o, y_te, False)

    cw = class_weights(y_all[tr_idx], n_classes)
    optm = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(optm, max_lr=cfg.lr, epochs=cfg.epochs,
                                                steps_per_epoch=max(1, len(tr_loader)),
                                                pct_start=0.15)
    n_params = count_parameters(model)

    best_f1, best_state, bad, hist = -1.0, None, 0, []
    t_start = time.perf_counter()
    for ep in range(cfg.epochs):
        model.train()
        t0 = time.perf_counter()
        tot, nb = 0.0, 0
        for b in tr_loader:
            out = model(b["x"], b["o"]) if cfg.dataset == "flood" else model(b["x"])
            if "alpha" in out:
                loss = evidential_classification_loss(out["alpha"], b["y"], lam=cfg.lam)
            else:
                loss = F.cross_entropy(out["logits"], b["y"], weight=cw)
            optm.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optm.step(); sched.step()
            tot += loss.item(); nb += 1
        ep_time = time.perf_counter() - t0
        val = predict(model, va_loader, cfg)
        vm = classification_metrics(val["y"], val["prob"].argmax(1), val["prob"], n_classes)
        hist.append({"epoch": ep + 1, "train_loss": tot / nb, "val_acc": vm["accuracy"],
                     "val_f1": vm["f1_macro"], "epoch_time": ep_time})
        if verbose:
            print(f"    ep{ep + 1:02d} loss={tot / nb:.4f} valF1={vm['f1_macro']:.4f} ({ep_time:.1f}s)")
        if vm["f1_macro"] > best_f1:
            best_f1, best_state, bad = vm["f1_macro"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    train_time = time.perf_counter() - t_start
    model.load_state_dict(best_state)

    val_out = predict(model, va_loader, cfg)
    t0 = time.perf_counter()
    te_out = predict(model, te_loader, cfg)
    infer_time = time.perf_counter() - t0
    n_test = len(te_out["y"])

    T = fit_temperature(val_out["prob"], val_out["y"])
    prob_cal = apply_temperature(te_out["prob"], T)
    pred, pred_cal = te_out["prob"].argmax(1), prob_cal.argmax(1)
    metrics = classification_metrics(te_out["y"], pred, te_out["prob"], n_classes)
    metrics["ece_after_ts"] = classification_metrics(te_out["y"], pred_cal, prob_cal,
                                                     n_classes)["ece"]
    metrics["temperature"] = T

    names = class_names(cfg.dataset)
    res = {
        "config": asdict(cfg), "n_params": int(n_params),
        "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "n_test": int(len(te_idx)),
        "metrics": metrics,
        "per_class": per_class_report(te_out["y"], pred, names),
        "confusion": confusion_matrix(te_out["y"], pred, labels=list(range(n_classes))).tolist(),
        "confusion_calibrated": confusion_matrix(te_out["y"], pred_cal,
                                                 labels=list(range(n_classes))).tolist(),
        "train_time_s": train_time, "infer_time_s": infer_time,
        "latency_ms": infer_time / n_test * 1000,
        "throughput_sps": n_test / infer_time,
        "epoch_time_mean": float(np.mean([h["epoch_time"] for h in hist])),
        "n_epochs_run": len(hist), "history": hist, "best_val_f1": best_f1,
    }
    return {"result": res, "prob": te_out["prob"], "prob_cal": prob_cal, "unc": te_out["unc"],
            "y": te_out["y"], "state": model.state_dict()}


# ----------------------------------------------------------------------
# classical baselines on identical features
# ----------------------------------------------------------------------
def classical_baseline(cfg: VisionConfig, kind: str = "logreg") -> Dict:
    d = dataset_arrays(cfg.dataset)
    y, split = d["y"].astype(np.int64), d["split"]
    if cfg.dataset == "flood":
        sar, optf = load_cached("flood", cfg.backbone, "sar"), load_cached("flood", cfg.backbone, "opt")
        feats = [np.concatenate([a, b], axis=1) for a, b in zip(sar, optf)]
    else:
        feats = load_cached(cfg.dataset, cfg.backbone)
    Xtr, Xte = gap_features(feats, np.where(split == 0)[0]), gap_features(feats, np.where(split == 2)[0])
    ytr, yte = y[split == 0], y[split == 2]
    clf = (LogisticRegression(max_iter=3000, C=1.0, n_jobs=6) if kind == "logreg"
           else RandomForestClassifier(n_estimators=300, n_jobs=6, random_state=cfg.seed))
    t0 = time.perf_counter(); clf.fit(Xtr, ytr); train_t = time.perf_counter() - t0
    t0 = time.perf_counter(); prob = clf.predict_proba(Xte); infer_t = time.perf_counter() - t0
    n_classes = int(y.max()) + 1
    pred = prob.argmax(1)
    return {"config": {**asdict(cfg), "model": kind},
            "metrics": classification_metrics(yte, pred, prob, n_classes),
            "per_class": per_class_report(yte, pred, class_names(cfg.dataset)),
            "confusion": confusion_matrix(yte, pred, labels=list(range(n_classes))).tolist(),
            "train_time_s": train_t, "infer_time_s": infer_t,
            "latency_ms": infer_t / len(yte) * 1000,
            "n_params": int(Xtr.shape[1] * n_classes)}
