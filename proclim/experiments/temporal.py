"""Temporal experiments: Jena Climate and GHCN-Daily."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from ..models.heads import evidential_classification_loss, gaussian_nll, nig_loss
from ..models.temporal import CNNBaseline, ProCLIMTemporal, RecurrentBaseline
from ..utils import (classification_metrics, configure_threads, count_parameters,
                     per_class_report, regression_metrics, set_seed)

from ..paths import PROCESSED_DATA_DIR as PROC


@dataclass
class TemporalConfig:
    dataset: str = "jena"           # jena | ghcn
    model: str = "proclim"          # proclim | lstm | gru | cnn | transformer | tcn
    dim: int = 64
    heads: int = 4
    depth: int = 2
    dropout: float = 0.1
    lr: float = 1e-3
    wd: float = 1e-4
    batch: int = 256
    epochs: int = 40
    seed: int = 42
    lam_reg: float = 1.0
    lam_cls: float = 0.5
    lam_nig: float = 0.01
    evidential: bool = True
    patience: int = 10
    train_stride: int = 2
    log_target: bool = True
    tag: str = ""


def load_dataset(name: str):
    d = dict(np.load(f"{PROC}/{name}.npz"))
    meta = json.load(open(f"{PROC}/{name}_meta.json"))
    return d, meta


def build_model(cfg: TemporalConfig, n_vars: int, n_classes: int, n_targets: int):
    if cfg.model == "proclim":
        return ProCLIMTemporal(n_vars, cfg.dim, cfg.heads, cfg.depth, cfg.dropout,
                               n_classes=n_classes, n_targets=n_targets,
                               evidential=cfg.evidential)
    if cfg.model == "transformer":
        return ProCLIMTemporal(n_vars, cfg.dim, cfg.heads, cfg.depth, cfg.dropout,
                               use_tcn=False, n_classes=n_classes, n_targets=n_targets,
                               evidential=cfg.evidential)
    if cfg.model == "tcn":
        return ProCLIMTemporal(n_vars, cfg.dim, cfg.heads, cfg.depth, cfg.dropout,
                               use_transformer=False, n_classes=n_classes,
                               n_targets=n_targets, evidential=cfg.evidential)
    if cfg.model in ("lstm", "gru"):
        return RecurrentBaseline(n_vars, cfg.dim, 1, cfg.model, cfg.dropout,
                                 n_classes=n_classes, n_targets=n_targets)
    if cfg.model == "cnn":
        return CNNBaseline(n_vars, cfg.dim, n_classes, n_targets, cfg.dropout)
    raise ValueError(cfg.model)


def _predict(model, loader):
    model.eval()
    mu, sig, prob, yreg, ycls = [], [], [], [], []
    with torch.no_grad():
        for xb, yb, cb in loader:
            out = model(xb)
            r = out["reg"]
            m = r["mu"]
            if "alpha" in r:      # NIG
                alea = r["beta"] / (r["alpha"] - 1.0)
                epis = r["beta"] / (r["v"] * (r["alpha"] - 1.0))
                s = torch.sqrt(alea + epis)
            else:
                s = r["sigma"]
            mu.append(m.numpy()); sig.append(s.numpy()); yreg.append(yb.numpy())
            c = out["cls"]
            p = (c["alpha"] / c["alpha"].sum(-1, keepdim=True)) if "alpha" in c \
                else torch.softmax(c["logits"], -1)
            prob.append(p.numpy()); ycls.append(cb.numpy())
    return {"mu": np.concatenate(mu), "sigma": np.concatenate(sig),
            "y": np.concatenate(yreg), "prob": np.concatenate(prob),
            "ycls": np.concatenate(ycls)}


def train(cfg: TemporalConfig, verbose: bool = True) -> Dict:
    configure_threads(6)
    set_seed(cfg.seed)
    d, meta = load_dataset(cfg.dataset)
    X = torch.from_numpy(d["X"].astype(np.float32))
    split = d["split"]
    ycls_all = d["y_cls"].astype(np.int64)
    yreg_all = (d["Y"] if cfg.dataset == "jena" else d["y_reg"][:, None]).astype(np.float32)
    log_t = bool(cfg.log_target) and cfg.dataset == "ghcn"
    if log_t:   # precipitation is heavy tailed; model log(1 + PRCP)
        yreg_all = np.log1p(np.clip(yreg_all, 0.0, None)).astype(np.float32)

    n_classes = int(ycls_all.max()) + 1
    n_targets = yreg_all.shape[1]
    tr = np.where(split == 0)[0][:: cfg.train_stride]
    va = np.where(split == 1)[0]
    te = np.where(split == 2)[0]

    mu_y = yreg_all[tr].mean(0)
    sd_y = yreg_all[tr].std(0) + 1e-6
    Yn = torch.from_numpy(((yreg_all - mu_y) / sd_y).astype(np.float32))

    mk = lambda idx, sh: DataLoader(
        TensorDataset(X[idx], Yn[idx], torch.from_numpy(ycls_all[idx])),
        batch_size=cfg.batch, shuffle=sh)
    tr_loader, va_loader, te_loader = mk(tr, True), mk(va, False), mk(te, False)

    model = build_model(cfg, X.shape[-1], n_classes, n_targets)
    optm = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(optm, max_lr=cfg.lr, epochs=cfg.epochs,
                                                steps_per_epoch=max(1, len(tr_loader)),
                                                pct_start=0.2)
    cw = torch.tensor(
        (len(tr) / (n_classes * np.clip(np.bincount(ycls_all[tr], minlength=n_classes), 1, None))
         ).astype(np.float32))

    best_score, best_state, bad, hist = -1e9, None, 0, []
    t_start = time.perf_counter()
    for ep in range(cfg.epochs):
        model.train()
        t0 = time.perf_counter()
        tot, nb = 0.0, 0
        for xb, yb, cb in tr_loader:
            out = model(xb)
            if "alpha" in out["reg"]:
                lr_ = nig_loss(out["reg"], yb, cfg.lam_nig)
            else:
                lr_ = gaussian_nll(out["reg"], yb)
            if "alpha" in out["cls"]:
                lc = evidential_classification_loss(out["cls"]["alpha"], cb, weight=cw)
            else:
                lc = F.cross_entropy(out["cls"]["logits"], cb, weight=cw)
            loss = cfg.lam_reg * lr_ + cfg.lam_cls * lc
            optm.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optm.step(); sched.step()
            tot += loss.item(); nb += 1
        ep_time = time.perf_counter() - t0
        v = _predict(model, va_loader)
        mae = float(np.mean(np.abs(v["mu"] * sd_y + mu_y - (v["y"] * sd_y + mu_y))))
        f1 = classification_metrics(v["ycls"], v["prob"].argmax(1), v["prob"], n_classes)["f1_macro"]
        score = -mae + 2.0 * f1
        hist.append({"epoch": ep + 1, "train_loss": tot / nb, "val_mae": mae,
                     "val_f1": f1, "epoch_time": ep_time})
        if verbose:
            print(f"    ep{ep + 1:02d} loss={tot / nb:.4f} valMAE={mae:.3f} valF1={f1:.4f} "
                  f"({ep_time:.1f}s)")
        if score > best_score:
            best_score, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    train_time = time.perf_counter() - t_start
    model.load_state_dict(best_state)

    t0 = time.perf_counter()
    te_out = _predict(model, te_loader)
    infer_time = time.perf_counter() - t0

    mu = te_out["mu"] * sd_y + mu_y
    sig = te_out["sigma"] * sd_y
    ytrue = te_out["y"] * sd_y + mu_y
    reg = regression_metrics(ytrue, mu, sig)
    if log_t:
        reg["mae_mm"] = float(np.mean(np.abs(np.expm1(mu) - np.expm1(ytrue))))
        reg["rmse_mm"] = float(np.sqrt(np.mean((np.expm1(mu) - np.expm1(ytrue)) ** 2)))
        reg["r2_log"] = reg["r2"]
    per_h = {}
    if n_targets > 1:
        for i, h in enumerate(meta["horizons"]):
            per_h[f"h{h}"] = regression_metrics(ytrue[:, i], mu[:, i], sig[:, i])
    cls = classification_metrics(te_out["ycls"], te_out["prob"].argmax(1), te_out["prob"], n_classes)
    names = (["Cool", "Warm", "ExtremeHeat"] if cfg.dataset == "jena" else ["Normal", "ExtremeRain"])

    res = {
        "config": asdict(cfg), "n_params": count_parameters(model),
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "regression": reg, "regression_per_horizon": per_h, "classification": cls,
        "per_class": per_class_report(te_out["ycls"], te_out["prob"].argmax(1), names),
        "confusion": confusion_matrix(te_out["ycls"], te_out["prob"].argmax(1),
                                      labels=list(range(n_classes))).tolist(),
        "train_time_s": train_time, "infer_time_s": infer_time,
        "latency_ms": infer_time / len(te) * 1000,
        "epoch_time_mean": float(np.mean([h["epoch_time"] for h in hist])),
        "n_epochs_run": len(hist), "history": hist,
    }
    return {"result": res, "mu": mu, "sigma": sig, "y": ytrue, "prob": te_out["prob"],
            "ycls": te_out["ycls"], "state": model.state_dict(), "meta": meta}


# ----------------------------------------------------------------------
# naive reference forecasts
# ----------------------------------------------------------------------
def persistence_baseline(dataset: str) -> Dict:
    """Persistence (last observed value) and climatology references."""
    d, meta = load_dataset(dataset)
    split = d["split"]
    te = np.where(split == 2)[0]
    if dataset == "jena":
        t_idx = meta["t_index"]
        last = d["X"][te, -1, t_idx] * meta["sd"][t_idx] + meta["mu"][t_idx]
        Y = d["Y"][te]
        out = {}
        for i, h in enumerate(meta["horizons"]):
            out[f"h{h}"] = regression_metrics(Y[:, i], last)
        clim = np.full_like(Y, Y[split == 0].mean(0))
        out["climatology"] = regression_metrics(Y, clim)
        return out
    last = d["X"][te, -1, 0] * meta["sd"][0] + meta["mu"][0]
    y = d["y_reg"][te]
    return {"persistence": regression_metrics(y, last),
            "climatology": regression_metrics(y, np.full_like(y, d["y_reg"][split == 0].mean()))}
