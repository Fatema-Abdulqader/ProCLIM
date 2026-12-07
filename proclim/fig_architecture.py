"""Render the ProCLIM framework diagram (PNG 600 dpi + vector PDF)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from .paths import FIGURES_DIR as OUT
os.makedirs(OUT, exist_ok=True)

C_DATA = "#DCE9F7"
C_ENC = "#CFE3D4"
C_MOD = "#FBE3C8"
C_HEAD = "#F6D2D2"
C_DEC = "#E2D6F0"
EDGE = "#333333"


def box(ax, x, y, w, h, text, fc, fs=9, bold=False, rounded=0.02):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={rounded}",
                       linewidth=1.0, edgecolor=EDGE, facecolor=fc, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, xy1, xy2, style="-|>", ls="-", color=EDGE, lw=1.1, rad=0.0):
    a = FancyArrowPatch(xy1, xy2, arrowstyle=style, mutation_scale=11, linewidth=lw,
                        color=color, linestyle=ls, zorder=1,
                        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)


def main():
    fig, ax = plt.subplots(figsize=(13.2, 7.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # column headers
    heads = [("Multi-source observations", 0.10), ("Encoder bank", 0.315),
             ("ProCLIM adaptation modules", 0.545), ("Evidential heads", 0.745),
             ("Calibrated proactive layer", 0.925)]
    for t, x in heads:
        ax.text(x, 0.965, t, ha="center", va="center", fontsize=10.5, fontweight="bold",
                color="#1F3A5F")

    # ---- inputs
    inputs = [
        (0.815, "EuroSAT\nSentinel-2 RGB tiles\n64$\\times$64, 10 LULC classes", C_DATA),
        (0.615, "Sen1Floods11\nSentinel-1 VV/VH + S2 L1C\n128$\\times$128 chips", C_DATA),
        (0.415, "Jena Climate\n14 variables, 10-min $\\rightarrow$ hourly\n72-h look-back", C_DATA),
        (0.215, "GHCN-Daily\n14 US stations, 2005--2024\nTMAX/TMIN/PRCP, 30-day window", C_DATA),
    ]
    for y, t, c in inputs:
        box(ax, 0.015, y, 0.17, 0.13, t, c, fs=8.0)

    # ---- encoders
    encs = [
        (0.815, "Frozen multi-scale\nCNN / ViT backbone\n(layer$_3$, layer$_4$ maps)", C_ENC),
        (0.615, "Dual-stream backbones\nSAR stem (2-ch)\n+ optical stem (3-ch)", C_ENC),
        (0.415, "Patch embedding\n+ positional encoding\n(14 $\\rightarrow$ d)", C_ENC),
        (0.215, "Patch embedding\n+ positional encoding\n(7 $\\rightarrow$ d)", C_ENC),
    ]
    for y, t, c in encs:
        box(ax, 0.215, y, 0.17, 0.13, t, c, fs=8.0)
        arrow(ax, (0.187, y + 0.065), (0.213, y + 0.065))

    # ---- modules
    box(ax, 0.425, 0.815, 0.19, 0.12,
        "CBAM spatial--channel\nattention on every scale", C_MOD, fs=8.0)
    box(ax, 0.425, 0.665, 0.19, 0.12,
        "Multi-scale token transformer\n+ attention pooling", C_MOD, fs=8.0)
    box(ax, 0.425, 0.515, 0.19, 0.12,
        "Gated cross-modal fusion\n(bidirectional cross-attention)", C_MOD, fs=8.0)
    box(ax, 0.425, 0.365, 0.19, 0.12,
        "Temporal transformer branch\n(4 heads, 2 blocks)", C_MOD, fs=8.0)
    box(ax, 0.425, 0.215, 0.19, 0.12,
        "Dilated causal TCN branch\n(d = 1, 2, 4, 8)", C_MOD, fs=8.0)
    box(ax, 0.425, 0.075, 0.19, 0.10,
        "Learned gate: z = g$\\odot$z$_T$ + (1-g)$\\odot$z$_C$", C_MOD, fs=8.0)

    arrow(ax, (0.387, 0.88), (0.423, 0.875))
    arrow(ax, (0.387, 0.68), (0.423, 0.72))
    arrow(ax, (0.387, 0.68), (0.423, 0.575), rad=-0.15)
    arrow(ax, (0.387, 0.48), (0.423, 0.425))
    arrow(ax, (0.387, 0.28), (0.423, 0.275))
    arrow(ax, (0.52, 0.815), (0.52, 0.787))
    arrow(ax, (0.52, 0.665), (0.52, 0.637))
    arrow(ax, (0.52, 0.365), (0.52, 0.337))
    arrow(ax, (0.52, 0.215), (0.52, 0.177))
    arrow(ax, (0.52, 0.515), (0.52, 0.487))
    arrow(ax, (0.52, 0.075), (0.617, 0.40), rad=0.25)

    # ---- heads
    box(ax, 0.655, 0.63, 0.18, 0.16,
        "Dirichlet evidential\nclassifier\n$\\alpha$ = softplus(f) + 1\np = $\\alpha$/S, u = K/S", C_HEAD, fs=8.0)
    box(ax, 0.655, 0.30, 0.18, 0.18,
        "NIG evidential\nregressor\n$\\mu$, $\\nu$, $\\alpha$, $\\beta$\naleatoric + epistemic", C_HEAD, fs=8.0)
    arrow(ax, (0.617, 0.72), (0.653, 0.71))
    arrow(ax, (0.617, 0.42), (0.653, 0.39))

    # ---- decision layer
    box(ax, 0.865, 0.735, 0.125, 0.115, "Temperature\nscaling", C_DEC, fs=8.0)
    box(ax, 0.865, 0.585, 0.125, 0.115, "Split conformal\nAPS / CQR", C_DEC, fs=8.0)
    box(ax, 0.865, 0.425, 0.125, 0.115, "Risk score\nUCB: p + $\\beta$u", C_DEC, fs=8.0)
    box(ax, 0.865, 0.265, 0.125, 0.115, "Cost-sensitive\nthreshold\n$\\tau^*$ = c$_{FP}$/(c$_{FP}$+c$_{FN}$)", C_DEC, fs=8.0)
    box(ax, 0.865, 0.105, 0.125, 0.115, "Alert stream\n+ lead time\n+ expected cost", C_DEC, fs=8.0)
    arrow(ax, (0.837, 0.72), (0.863, 0.79))
    arrow(ax, (0.837, 0.68), (0.863, 0.64))
    arrow(ax, (0.927, 0.733), (0.927, 0.703))
    arrow(ax, (0.927, 0.583), (0.927, 0.543))
    arrow(ax, (0.927, 0.423), (0.927, 0.383))
    arrow(ax, (0.927, 0.263), (0.927, 0.223))

    # feedback loop
    arrow(ax, (0.865, 0.16), (0.30, 0.05), rad=0.12, ls="--", color="#7A5195", lw=1.0)
    ax.text(0.56, 0.045, "calibration feedback / decision audit trail", fontsize=7.6,
            color="#7A5195", ha="center", style="italic")

    ax.text(0.5, 0.005, "ProCLIM: Proactive Climate Intelligence Network",
            ha="center", fontsize=10, fontweight="bold", color="#1F3A5F")

    plt.tight_layout()
    fig.savefig(f"{OUT}/fig1_architecture.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{OUT}/fig1_architecture.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved architecture figure")


if __name__ == "__main__":
    main()
