"""Generate all manuscript figures from saved results (PNG 600 dpi + PDF)."""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from .paths import (RAW_RESULTS_DIR as RAW, TABLES_DIR as TAB,
                    FIGURES_DIR as FIG, PROCESSED_DATA_DIR as META)
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9,
    "axes.linewidth": 0.8, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 120, "savefig.dpi": 600, "savefig.bbox": "tight",
    "mathtext.fontset": "dejavuserif",
})
C = {"proclim": "#B2182B", "base": "#2166AC", "alt": "#4D9221", "grey": "#777777",
     "orange": "#E08214", "purple": "#762A83"}


def save(fig, name: str) -> None:
    fig.savefig(f"{FIG}/{name}.png", dpi=600, facecolor="white")
    fig.savefig(f"{FIG}/{name}.pdf", facecolor="white")
    plt.close(fig)
    print("  saved", name)


def load_all() -> Dict[str, dict]:
    out = {}
    for f in sorted(glob.glob(f"{RAW}/*.json")):
        out[os.path.basename(f)[:-5]] = json.load(open(f))
    return out


def load_pred(tag: str) -> Optional[dict]:
    p = f"{RAW}/{tag}_pred.npz"
    return dict(np.load(p)) if os.path.exists(p) else None


def parse_ablation(res: Dict[str, dict], prefix: str, key: str) -> pd.DataFrame:
    """Collect ablation rows whose tag encodes the swept value (e.g. abl_eurosat_lr_0.001)."""
    rows = []
    for tag, r in res.items():
        if not tag.startswith(prefix):
            continue
        parts = tag.split("_")
        if key not in parts:
            continue
        val = parts[parts.index(key) + 1]
        try:
            x = float(val)
        except ValueError:
            continue
        m = r.get("metrics", {})
        reg = r.get("regression", {})
        cls = r.get("classification", {})
        rows.append({"x": x,
                     "acc": 100.0 * m.get("accuracy", np.nan) if m else np.nan,
                     "f1": m.get("f1_macro", cls.get("f1_macro", np.nan)),
                     "ece": m.get("ece", cls.get("ece", np.nan)),
                     "mae": reg.get("mae", np.nan),
                     "r2": reg.get("r2", np.nan),
                     "train": r.get("train_time_s", np.nan) / 60.0})
    cols = ["x", "acc", "f1", "ece", "mae", "r2", "train"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows, columns=cols).sort_values("x").reset_index(drop=True)


# ----------------------------------------------------------------------
def confusion_fig(cm: np.ndarray, names: List[str], title: str, name: str,
                  figsize=(4.2, 3.8), rotation: int = 45) -> None:
    cm = np.asarray(cm, dtype=float)
    norm = cm / cm.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=rotation, ha="right" if rotation else "center")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] == 0:
                continue
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.55 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Row-normalised frequency")
    cb.ax.tick_params(labelsize=7)
    save(fig, name)


def panel_confusions(res: Dict[str, dict], name: str = "fig6_confusions") -> None:
    specs = [("eurosat_convnext_tiny_proclim", "EuroSAT (10 classes)", 45),
             ("flood_proclim", "Sen1Floods11 flood", 0),
             ("jena_proclim", "Jena heat events", 0),
             ("ghcn_proclim", "GHCN extreme rain", 0)]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.6))
    for ax, (tag, title, rot) in zip(axes.ravel(), specs):
        r = res.get(tag)
        if r is None and tag.startswith("eurosat"):
            for alt in ("eurosat_resnet50_proclim", "eurosat_resnet18_proclim"):
                if alt in res:
                    tag, r = alt, res[alt]
                    break
        if r is None:
            ax.axis("off"); continue
        cm = np.asarray(r["confusion"], float)
        norm = cm / cm.sum(1, keepdims=True).clip(1)
        names = [str(i) for i in range(cm.shape[0])]
        if tag.startswith("eurosat"):
            names = json.load(open(f"{META}/eurosat_meta.json"))["classes"]
            names = [n.replace("HerbaceousVegetation", "HerbVeg").replace("PermanentCrop", "PermCrop")
                     .replace("SeaLake", "SeaLake") for n in names]
        elif cm.shape[0] == 2:
            names = ["No flood" if tag.startswith("flood") else "Normal", "Flood" if tag.startswith("flood") else "Extreme"]
        elif tag.startswith("jena"):
            names = ["Cool", "Warm", "Extreme"]
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(names)), names, rotation=rot, ha="right" if rot else "center")
        ax.set_yticks(range(len(names)), names)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] == 0:
                    continue
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=6.5,
                        color="white" if norm[i, j] > 0.55 else "black")
    fig.tight_layout()
    save(fig, name)


# ----------------------------------------------------------------------
def ablation_figure(res: Dict[str, dict], name: str = "fig7_ablation") -> None:
    panels = [("lr", "Learning rate", True, None), ("batch", "Batch size", False, None),
              ("wd", "Weight decay", False, ["0", "$10^{-4}$", "$10^{-2}$"]),
              ("dropout", "Dropout", False, None),
              ("dim", "Embedding width $d$", False, None), ("depth", "Transformer blocks", False, None)]
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.2))
    for ax, (p, xl, logx, cat) in zip(axes.ravel(), panels):
        d = parse_ablation(res, "abl_eurosat_", p).dropna(subset=["f1"])
        if d.empty:
            ax.axis("off"); continue
        if cat is not None:
            xs = np.arange(len(d))
        else:
            xs = d["x"].to_numpy(dtype=float)
        ax.plot(xs, d["f1"], "o-", color=C["proclim"], ms=4, lw=1.4)
        ax.set_xlabel(xl); ax.set_ylabel("Macro-F1", color=C["proclim"])
        if logx:
            ax.set_xscale("log")
        if cat is not None:
            ax.set_xticks(xs, cat)
        ax.tick_params(axis="y", colors=C["proclim"])
        ax2 = ax.twinx()
        ax2.plot(xs, d["acc"], "s--", color=C["base"], ms=3.5, lw=1.1)
        ax2.set_ylabel("Accuracy (%)", color=C["base"])
        ax2.tick_params(axis="y", colors=C["base"])
        ax.grid(alpha=0.25, ls=":")
        ax.set_title(xl, fontsize=9)
    fig.tight_layout()
    save(fig, name)


def lambda_figure(res: Dict[str, dict], name: str = "fig8_lambda") -> None:
    d = parse_ablation(res, "abl_eurosat_lam_", "lam").dropna(subset=["f1"])
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.9))
    ax = axes[0]
    ax.plot(d["x"], d["f1"], "o-", color=C["proclim"], ms=4, label="Macro-F1")
    ax.plot(d["x"], d["acc"] / 100.0, "s--", color=C["base"], ms=3.5, label="Accuracy")
    ax.set_xlabel(r"KL weight $\lambda_{\mathrm{KL}}$"); ax.set_ylabel("Score")
    ax.set_xscale("symlog", linthresh=1e-3); ax.grid(alpha=0.25, ls=":"); ax.legend()
    ax.set_title("(a) Discrimination", fontsize=9)
    ax = axes[1]
    ax.plot(d["x"], d["ece"], "o-", color=C["orange"], ms=4)
    ax.set_xlabel(r"KL weight $\lambda_{\mathrm{KL}}$"); ax.set_ylabel("ECE")
    ax.set_xscale("symlog", linthresh=1e-3); ax.grid(alpha=0.25, ls=":")
    ax.set_title("(b) Calibration", fontsize=9)
    fig.tight_layout()
    save(fig, name)


def components_figure(res: Dict[str, dict], name: str = "fig9_components") -> None:
    tags = [("abl_eurosat_lam_0.005", "Full ProCLIM (4 seeds)"),
            ("abl_eurosat_no_cbam", "w/o CBAM"),
            ("abl_eurosat_single_scale", "single-scale"),
            ("abl_eurosat_no_transformer", "w/o transformer"),
            ("abl_eurosat_no_evidential", "softmax head"),
            ("eurosat_resnet18_mlp", "GAP + MLP")]
    rows = []
    for tag, lab in tags:
        r = res.get(tag)
        if r is None or "metrics" not in r:
            continue
        m = r["metrics"]
        rows.append({"label": lab, "f1": m.get("f1_macro", np.nan),
                     "acc": 100 * m.get("accuracy", np.nan), "ece": m.get("ece", np.nan)})
    if not rows:
        return
    # average the reference configuration over its four runs (seed 42 + seeds 1-3)
    ref = [res[t]["metrics"] for t in ["abl_eurosat_lam_0.005"] + [f"abl_eurosat_seed_{s}" for s in (1, 2, 3)]
           if t in res and "metrics" in res[t]]
    if len(ref) > 1:
        rows[0]["f1"] = float(np.mean([m.get("f1_macro", np.nan) for m in ref]))
        rows[0]["acc"] = float(100 * np.mean([m.get("accuracy", np.nan) for m in ref]))
        rows[0]["ece"] = float(np.mean([m.get("ece", np.nan) for m in ref]))
    df = pd.DataFrame(rows)
    seeds = [res[f"abl_eurosat_seed_{s}"]["metrics"]["f1_macro"] for s in (1, 2, 3)
             if f"abl_eurosat_seed_{s}" in res]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1))
    y = np.arange(len(df))
    axes[0].barh(y, df["f1"], color=[C["proclim"]] + [C["grey"]] * (len(df) - 1))
    axes[0].set_yticks(y, df["label"], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(df["f1"].min() - 0.01, df["f1"].max() + 0.005)
    axes[0].set_xlabel("Macro-F1")
    axes[0].set_title("(a) Component ablation (EuroSAT)", fontsize=9)
    if seeds:
        axes[0].axvline(np.mean(seeds), color=C["base"], ls="--", lw=1.0,
                        label=f"seed mean {np.mean(seeds):.4f}")
        axes[0].legend(loc="lower right")
    axes[1].barh(y, df["ece"], color=[C["proclim"]] + [C["grey"]] * (len(df) - 1))
    axes[1].set_yticks(y, df["label"], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Expected calibration error (before scaling)")
    axes[1].set_title("(b) Calibration", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.25, axis="x", ls=":")
    fig.tight_layout()
    save(fig, name)


def temporal_ablation_figure(res: Dict[str, dict], name: str = "fig10_ablation_temporal") -> None:
    specs = [("abl_jena_", "dim", "Width $d$ (Jena)", None),
             ("abl_jena_", "dropout", "Dropout (Jena)", None),
             ("abl_jena_", "lamcls", r"$\lambda_{\mathrm{cls}}$ (Jena)", None),
             ("abl_ghcn_", "lr", "Learning rate (GHCN)", ["$3\times10^{-4}$", "$10^{-3}$", "$3\times10^{-3}$"])]
    fig, axes = plt.subplots(1, 4, figsize=(10.0, 2.8))
    for ax, (pref, p, xl, cat) in zip(axes, specs):
        d = parse_ablation(res, pref, p).dropna(subset=["mae"])
        if d.empty:
            ax.axis("off"); continue
        xs = np.arange(len(d)) if cat is not None else d["x"].to_numpy(dtype=float)
        ax.plot(xs, d["mae"], "o-", color=C["proclim"], ms=4)
        ax.set_xlabel(xl); ax.set_ylabel("MAE")
        if cat is not None:
            ax.set_xticks(xs, cat)
        ax.grid(alpha=0.25, ls=":")
        ax.set_title(xl, fontsize=8.5)
    fig.tight_layout()
    save(fig, name)


# ----------------------------------------------------------------------
def timing_figure(res: Dict[str, dict], name: str = "fig11_timing") -> None:
    rows = []
    for tag, r in res.items():
        cfg = r.get("config", {})
        if "latency_ms" not in r or "metrics" not in r or not tag.startswith("eurosat"):
            continue
        model = cfg.get("model", "")
        if model not in ("proclim", "standard", "logreg", "rf"):
            continue
        bb = cfg.get("backbone", "")
        rows.append({"method": f"{bb.replace('_v3_large', '').replace('_b0', '').replace('_tiny', '')}"
                               f"+{model}", "lat": r["latency_ms"], "train": r.get("train_time_s", np.nan) / 60})
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values("lat")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    y = np.arange(len(df))
    colors = [C["proclim"] if "proclim" in m else C["base"] for m in df["method"]]
    axes[0].barh(y, df["lat"], color=colors)
    axes[0].set_yticks(y, df["method"], fontsize=6.5)
    axes[0].set_xlabel("Inference latency (ms/sample, 2 CPU threads)")
    axes[0].set_title("(a) Prediction cost", fontsize=9)
    axes[0].set_xscale("log")
    axes[1].barh(y, df["train"], color=colors)
    axes[1].set_yticks(y, df["method"], fontsize=6.5)
    axes[1].set_xlabel("Training time (min, 40 epochs)")
    axes[1].set_title("(b) Adaptation cost", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.25, axis="x", ls=":")
    fig.tight_layout()
    save(fig, name)


# ----------------------------------------------------------------------
def regression_figure(res: Dict[str, dict], name: str = "fig12_regression") -> None:
    pred = load_pred("jena_proclim")
    if pred is None:
        return
    mu, sig, y = pred["mu"], pred["sigma"], pred["y"]
    horizons = json.load(open(f"{META}/jena_meta.json"))["horizons"]
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.8))
    ax = axes[0, 0]
    h = horizons.index(24)
    hb = ax.hexbin(y[:, h], mu[:, h], gridsize=45, cmap="Blues", mincnt=1, bins="log")
    lims = [min(y[:, h].min(), mu[:, h].min()), max(y[:, h].max(), mu[:, h].max())]
    ax.plot(lims, lims, "k--", lw=0.9)
    ax.set_xlabel("Observed temperature (°C)"); ax.set_ylabel("Predicted (°C)")
    ax.set_title("(a) 24-h forecast", fontsize=9)
    cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03); cb.set_label("count", fontsize=7)

    ax = axes[0, 1]
    resid = mu[:, h] - y[:, h]
    ax.hist(resid, bins=60, color=C["base"], alpha=0.8, density=True)
    xs = np.linspace(resid.min(), resid.max(), 200)
    ax.plot(xs, np.exp(-0.5 * (xs / resid.std()) ** 2) / (resid.std() * np.sqrt(2 * np.pi)),
            color=C["proclim"], lw=1.3, label=f"Gaussian, σ={resid.std():.2f}")
    ax.set_xlabel("Residual (°C)"); ax.set_ylabel("Density")
    ax.set_title("(b) Residual distribution (24 h)", fontsize=9); ax.legend()

    ax = axes[1, 0]
    for tag, lab, col in [("jena_proclim", "ProCLIM", C["proclim"]),
                          ("jena_transformer", "Transformer-only", C["base"]),
                          ("jena_lstm", "LSTM", C["alt"]),
                          ("jena_tcn", "TCN-only", C["orange"])]:
        p = load_pred(tag)
        if p is None:
            continue
        maes = [np.mean(np.abs(p["mu"][:, i] - p["y"][:, i])) for i in range(len(horizons))]
        ax.plot(horizons, maes, "o-", ms=3.5, lw=1.3, label=lab, color=col)
    ax.set_xlabel("Forecast horizon (h)"); ax.set_ylabel("MAE (°C)")
    ax.set_title("(c) Error growth with lead time", fontsize=9); ax.legend(); ax.grid(alpha=0.25, ls=":")

    ax = axes[1, 1]
    levels = np.linspace(0.5, 0.99, 10)
    for tag, lab, col in [("jena_proclim", "ProCLIM (evidential)", C["proclim"]),
                          ("jena_lstm", "LSTM (Gaussian)", C["alt"]),
                          ("jena_transformer", "Transformer-only", C["base"])]:
        p = load_pred(tag)
        if p is None:
            continue
        z = np.abs(p["y"][:, h] - p["mu"][:, h]) / np.clip(p["sigma"][:, h], 1e-6, None)
        cov = [np.mean(z <= norm.ppf(0.5 + lv / 2)) for lv in levels]
        ax.plot(levels * 100, np.array(cov) * 100, "o-", ms=3.5, label=lab, color=col)
    ax.plot([50, 100], [50, 100], "k--", lw=0.9, label="ideal")
    ax.set_xlabel("Nominal coverage (%)"); ax.set_ylabel("Empirical coverage (%)")
    ax.set_title("(d) Interval calibration (24 h)", fontsize=9); ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, name)


# ----------------------------------------------------------------------
def reliability_figure(res: Dict[str, dict], name: str = "fig13_reliability") -> None:
    tags = [("eurosat", "eurosat_densenet121_proclim", "EuroSAT (10 classes)"),
            ("flood", "flood_proclim", "Sen1Floods11 flood"),
            ("jena", "jena_proclim", "Jena heat events"),
            ("ghcn", "ghcn_proclim", "GHCN extreme rain")]
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 2.7))
    for ax, (ds, tag, lab) in zip(axes, tags):
        p = load_pred(tag)
        if p is None and ds == "eurosat":
            for alt in ("eurosat_resnet50_proclim", "eurosat_resnet18_proclim"):
                p = load_pred(alt)
                if p is not None:
                    break
        if p is None:
            ax.axis("off"); continue
        prob, y = p["prob"], (p["ycls"] if "ycls" in p else p["y"])
        prob = np.asarray(prob, float); prob = prob / prob.sum(1, keepdims=True).clip(1e-12)

        def curve(pr, nbin=10):
            conf = pr.max(1); corr = (pr.argmax(1) == y).astype(float)
            order = np.argsort(conf)
            xs, ys = [], []
            for chunk in np.array_split(order, nbin):
                if len(chunk) >= 5:
                    xs.append(conf[chunk].mean()); ys.append(corr[chunk].mean())
            ece = np.average(np.abs(np.array(ys) - np.array(xs)),
                             weights=[len(c) for c in np.array_split(order, nbin)])
            return np.array(xs), np.array(ys), ece

        xs, ys, e0 = curve(prob)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="ideal")
        ax.plot(xs, ys, "o-", color=C["proclim"], ms=3.5, lw=1.2,
                label=f"raw (ECE {e0:.3f})")
        if "prob_cal" in p:
            pc = np.asarray(p["prob_cal"], float); pc = pc / pc.sum(1, keepdims=True).clip(1e-12)
            xs2, ys2, e1 = curve(pc)
            ax.plot(xs2, ys2, "s--", color=C["base"], ms=3.0, lw=1.0,
                    label=f"scaled (ECE {e1:.3f})")
        lo = max(0.0, xs.min() - 0.06); hi = 1.0
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(lab, fontsize=8.5)
        ax.set_xlabel("Confidence", fontsize=8); ax.grid(alpha=0.25, ls=":")
        ax.tick_params(labelsize=7)
        if ax is axes[0]:
            ax.set_ylabel("Empirical accuracy", fontsize=8)
        ax.legend(loc="lower right", fontsize=5.8, frameon=False)
    fig.tight_layout()
    save(fig, name)


# ----------------------------------------------------------------------
def training_dynamics(res: Dict[str, dict], name: str = "fig14_dynamics") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.0))
    ax = axes[0]
    for tag, lab, col in [("jena_proclim", "ProCLIM (dual-path)", C["proclim"]),
                          ("jena_transformer", "Transformer-only", C["base"]),
                          ("jena_tcn", "TCN-only", C["orange"]),
                          ("jena_lstm", "LSTM", C["alt"])]:
        r = res.get(tag)
        if r is None:
            continue
        h = r["history"]
        ax.plot([e["epoch"] for e in h], [e["val_mae"] for e in h], "-", color=col, lw=1.4, label=lab)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation MAE (°C)")
    ax.set_title("(a) Jena convergence", fontsize=9); ax.grid(alpha=0.25, ls=":"); ax.legend()
    ax = axes[1]
    for tag, lab, col in [("eurosat_resnet18_proclim", "ResNet-18", C["proclim"]),
                          ("eurosat_resnet50_proclim", "ResNet-50", C["base"]),
                          ("eurosat_densenet121_proclim", "DenseNet-121", C["alt"]),
                          ("eurosat_convnext_tiny_proclim", "ConvNeXt-T", C["orange"])]:
        r = res.get(tag)
        if r is None:
            continue
        h = r["history"]
        ax.plot([e["epoch"] for e in h], [e["val_f1"] for e in h], "-", color=col, lw=1.4, label=lab)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation macro-F1")
    ax.set_title("(b) EuroSAT convergence", fontsize=9); ax.grid(alpha=0.25, ls=":"); ax.legend()
    fig.tight_layout()
    save(fig, name)


# ----------------------------------------------------------------------
def proactive_figure(name: str = "fig15_proactive") -> None:
    p = load_pred("jena_proclim")
    if p is None:
        return
    prob = p["prob_cal"] if "prob_cal" in p else p["prob"]
    ycls = p["ycls"]
    ybin = (ycls == 2).astype(int)
    if "unc" in p:
        u = p["unc"]
    else:   # normalised entropy of the predicted distribution
        u = -(prob * np.log(np.clip(prob, 1e-8, 1))).sum(1) / np.log(prob.shape[1])
    tau = 1.0 / 6.0
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.1))
    ax = axes[0]
    # 400-window (800 h) held-out segment containing the densest cluster of extreme events
    win = 400
    counts = np.convolve(ybin, np.ones(win, dtype=int), mode="valid")
    start = int(np.argmax(counts))
    idx = np.arange(start, start + win)
    t = idx - start
    pe = prob[idx, 2]
    ax.fill_between(t, 0, 1, where=ybin[idx] > 0, color=C["proclim"], alpha=0.16,
                    step="mid", label="true extreme-heat window")
    ax.plot(t, pe, color=C["base"], lw=1.0, label="$p$(extreme heat), 24-h lead")
    ax.axhline(tau, color=C["orange"], ls="--", lw=1.0,
               label=r"cost-derived threshold $\tau^{\star}=0.167$")
    fire = pe >= tau
    ax.scatter(t[fire], np.full(fire.sum(), 1.05), marker="v", color=C["proclim"],
               s=12, label=f"alert ({fire.mean()*100:.0f}% of segment)")
    ax.set_xlabel("Time within held-out segment (h)"); ax.set_ylabel("Probability")
    ax.set_ylim(0, 1.12); ax.set_xlim(0, win)
    ax.set_title("(a) Proactive alert stream on held-out heat events", fontsize=9)
    ax.legend(fontsize=6.2, loc="upper right", framealpha=0.9); ax.grid(alpha=0.2, ls=":")

    ax = axes[1]
    ths = np.linspace(0.01, 0.9, 60)
    prec, rec, cost = [], [], []
    for th in ths:
        pred = (prob[:, 2] >= th).astype(int)
        tp = ((pred == 1) & (ybin == 1)).sum()
        fp = ((pred == 1) & (ybin == 0)).sum()
        fn = ((pred == 0) & (ybin == 1)).sum()
        prec.append(tp / max(tp + fp, 1)); rec.append(tp / max(tp + fn, 1))
        cost.append((1.0 * fp + 5.0 * fn) / len(ybin))
    ax.plot(ths, prec, color=C["base"], lw=1.3, label="Precision")
    ax.plot(ths, rec, color=C["proclim"], lw=1.3, label="Recall")
    ax.plot(ths, cost, color=C["alt"], lw=1.3, label="Expected cost")
    ax.axvline(tau, color=C["orange"], ls="--", lw=1.0, label=r"$\tau^{\star}$")
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("Score")
    ax.set_title("(b) Operating characteristics", fontsize=9)
    ax.legend(fontsize=6.5); ax.grid(alpha=0.2, ls=":")
    fig.tight_layout()
    save(fig, name)


def main() -> None:
    res = load_all()
    panel_confusions(res)
    ablation_figure(res)
    lambda_figure(res)
    components_figure(res)
    temporal_ablation_figure(res)
    timing_figure(res)
    regression_figure(res)
    reliability_figure(res)
    training_dynamics(res)
    proactive_figure()


if __name__ == "__main__":
    main()
