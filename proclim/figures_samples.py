"""Qualitative panels: five test instances per dataset with model decisions."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .figures import C, FIG, load_pred, save

from .paths import PROCESSED_DATA_DIR as PROC
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
                     "savefig.dpi": 600, "savefig.bbox": "tight", "mathtext.fontset": "dejavuserif"})


def _test_idx(ds: str) -> np.ndarray:
    d = np.load(f"{PROC}/{ds}.npz", mmap_mode="r")
    return np.sort(np.where(d["split"] == 2)[0])


def eurosat_panel(name: str = "fig2_samples_eurosat") -> None:
    pred = load_pred("eurosat_densenet121_proclim") or load_pred("eurosat_resnet18_proclim")
    if pred is None:
        return
    d = np.load(f"{PROC}/eurosat.npz", mmap_mode="r")
    classes = json.load(open(f"{PROC}/eurosat_meta.json"))["classes"]
    idx = _test_idx("eurosat")
    prob = pred["prob_cal"] if "prob_cal" in pred else pred["prob"]
    y = pred["y"]
    # four correctly classified tiles from four different classes + one error (if any)
    picks = []
    for c in [0, 1, 2, 4]:
        cand = np.where((y == c) & (prob.argmax(1) == c))[0]
        if len(cand):
            picks.append(int(cand[0]))
    wrong = np.where(prob.argmax(1) != y)[0]
    if len(wrong):
        picks.append(int(wrong[0]))
    picks = picks[:5]
    fig, axes = plt.subplots(1, 5, figsize=(10.4, 2.6))
    for ax, p in zip(axes, picks):
        ax.imshow(d["X"][idx[p]], interpolation="nearest")
        t, pr = y[p], prob.argmax(1)[p]
        ok = t == pr
        ax.set_title(f"True: {classes[t]}\nPred: {classes[pr]} ({prob[p, pr]:.2f})",
                     fontsize=7, color="#1a7a1a" if ok else "#b2182b")
        ax.axis("off")
    fig.suptitle("EuroSAT: representative test tiles with ProCLIM decisions", fontsize=9, y=1.04)
    fig.tight_layout()
    save(fig, name)


def _stretch(img, lo=2, hi=98):
    """Percentile contrast stretch for display."""
    a = np.asarray(img, float)
    p1, p2 = np.percentile(a, lo), np.percentile(a, hi)
    return np.clip((a - p1) / max(p2 - p1, 1e-6), 0, 1)


def flood_panel(name: str = "fig3_samples_flood") -> None:
    pred = load_pred("flood_proclim")
    if pred is None:
        return
    d = np.load(f"{PROC}/flood.npz", mmap_mode="r")
    idx = _test_idx("flood")
    prob = pred["prob_cal"] if "prob_cal" in pred else pred["prob"]
    y = pred["y"]
    pos = np.where(y == 1)[0][:3]
    neg = np.where(y == 0)[0][:2]
    picks = list(pos) + list(neg)
    fig, axes = plt.subplots(2, 5, figsize=(10.6, 4.9))
    for k, p in enumerate(picks):
        vv = _stretch(d["S1"][idx[p], 0])
        axes[0, k].imshow(vv, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
        rgb = np.transpose(d["S2"][idx[p]][[3, 2, 1]], (1, 2, 0)).astype(float)
        p1, p2 = np.percentile(rgb, 1), np.percentile(rgb, 99)
        axes[1, k].imshow(np.clip((rgb - p1) / max(p2 - p1, 1e-6), 0, 1), interpolation="nearest")
        t, pr = y[p], prob.argmax(1)[p]
        ok = t == pr
        axes[0, k].set_title(f"True: {'flood' if t else 'no flood'}\nPred: "
                             f"{'flood' if pr else 'no flood'} ({prob[p, pr]:.2f})",
                             fontsize=6.8, color="#1a7a1a" if ok else "#b2182b")
        for r in range(2):
            axes[r, k].set_xticks([]); axes[r, k].set_yticks([])
        for sp in axes[0, k].spines.values():
            sp.set_visible(False)
        for sp in axes[1, k].spines.values():
            sp.set_visible(False)
    axes[0, 0].set_ylabel("Sentinel-1\nVV backscatter", fontsize=7.5)
    axes[1, 0].set_ylabel("Sentinel-2\nB4/B3/B2", fontsize=7.5)
    for r in range(2):
        axes[r, 0].yaxis.set_label_coords(-0.12, 0.5)
    fig.suptitle("Sen1Floods11: paired SAR/optical patches with ProCLIM decisions", fontsize=9, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, name)


def jena_panel(name: str = "fig4_samples_jena") -> None:
    pred = load_pred("jena_proclim")
    if pred is None:
        return
    d = np.load(f"{PROC}/jena.npz", mmap_mode="r")
    meta = json.load(open(f"{PROC}/jena_meta.json"))
    idx = _test_idx("jena")
    ti = meta["t_index"]
    mu, y, ycls = pred["mu"], pred["y"], pred["ycls"]
    prob = pred["prob_cal"] if "prob_cal" in pred else pred["prob"]
    # five windows: one correctly detected heat event, one missed heat event,
    # one warm-event window and two cool windows spread over the test period
    predc = prob.argmax(1)
    picks = []
    for cond in [(ycls == 2) & (predc == 2), (ycls == 2) & (predc != 2), (ycls == 1)]:
        cand = np.where(cond)[0]
        if len(cand):
            picks.append(int(cand[0]))
    cool = np.where(ycls == 0)[0]
    for frac in (0.25, 0.75):
        picks.append(int(cool[int(frac * (len(cool) - 1))]))
    picks = picks[:5]
    names = ["Cool", "Warm", "Extreme heat"]
    fig, axes = plt.subplots(1, 5, figsize=(11.0, 2.5), sharey=True)
    for ax, p in zip(axes, picks):
        win = d["X"][idx[p], :, ti] * meta["sd"][ti] + meta["mu"][ti]
        t = np.arange(len(win))
        ax.plot(t, win, color=C["base"], lw=1.2)
        hs = meta["horizons"]
        fut = [len(win) + h - 1 for h in hs]
        ax.plot([len(win) - 1], [win[-1]], "o", ms=3, color=C["base"])
        ax.plot(fut, y[p], "o", ms=3, color="black", label="observed")
        ax.plot(fut, mu[p], "x", ms=5, color=C["proclim"], label="predicted")
        ax.axvline(len(win) - 1, color="grey", ls=":", lw=0.8)
        ax.set_title(f"Pred: {names[int(prob[p].argmax())]} ({prob[p].max():.2f}) | "
                     f"True: {names[int(ycls[p])]}", fontsize=6.5)
        ax.set_xlabel("hours")
        ax.grid(alpha=0.25, ls=":")
    axes[0].set_ylabel("T (°C)")
    axes[-1].legend(fontsize=6, loc="upper left")
    fig.suptitle("Jena Climate: 72-h input windows, multi-horizon forecasts and heat-event decisions",
                 fontsize=9, y=1.04)
    fig.tight_layout()
    save(fig, name)


def ghcn_panel(name: str = "fig5_samples_ghcn") -> None:
    pred = load_pred("ghcn_proclim")
    if pred is None:
        return
    d = np.load(f"{PROC}/ghcn.npz", mmap_mode="r")
    meta = json.load(open(f"{PROC}/ghcn_meta.json"))
    idx = _test_idx("ghcn")
    mu, y, ycls = pred["mu"], pred["y"], pred["ycls"]
    prob = pred["prob_cal"] if "prob_cal" in pred else pred["prob"]
    pos = np.where(ycls == 1)[0][:3]
    neg = np.where(ycls == 0)[0][:2]
    picks = list(pos) + list(neg)
    fig, axes = plt.subplots(1, 5, figsize=(11.0, 2.5))
    for ax, p in zip(axes, picks):
        prcp = d["X"][idx[p], :, 0] * meta["sd"][0] + meta["mu"][0]
        ax.bar(np.arange(len(prcp)), prcp, color=C["base"], width=0.8)
        ax.set_xlabel("days")
        ax.set_title(f"Next-day rain: {np.expm1(y[p, 0]):.1f} mm\nPred: {np.expm1(mu[p, 0]):.1f} mm | "
                     f"{'ALERT' if prob[p, 1] > 0.5 else 'no alert'} ({prob[p, 1]:.2f})",
                     fontsize=6.5,
                     color="#b2182b" if (ycls[p] == 1 and prob[p, 1] > 0.5) else "black")
        ax.grid(alpha=0.25, axis="y", ls=":")
    axes[0].set_ylabel("Precipitation (mm/day)")
    fig.suptitle("GHCN-Daily: 30-day windows, next-day rainfall forecasts (log-scale model, "
                 "values in mm) and alert decisions",
                 fontsize=9, y=1.04)
    fig.tight_layout()
    save(fig, name)


if __name__ == "__main__":
    eurosat_panel(); flood_panel(); jena_panel(); ghcn_panel()
