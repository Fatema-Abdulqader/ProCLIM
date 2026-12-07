"""Run every experiment reported in the paper.

Results are written to results/raw/<name>.json (resumable: existing files skipped).

Usage
-----
python -m proclim.run_all --stage vision_main --workers 3
python -m proclim.run_all --stage all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .paths import RAW_RESULTS_DIR as RES

# ----------------------------------------------------------------------
# experiment specifications
# ----------------------------------------------------------------------
def vision_main_specs():
    specs = []
    # transfer-learning baselines: linear probe / classical learners on each backbone
    for bb in ["resnet18", "resnet50", "mobilenet_v3_large", "efficientnet_b0",
               "densenet121", "convnext_tiny", "vit_b_16"]:
        for kind in ["logreg"]:
            specs.append(("vision_classical", {"dataset": "eurosat", "backbone": bb,
                                               "model": kind, "tag": f"eurosat_{bb}_{kind}"}))
    specs.append(("vision_classical", {"dataset": "eurosat", "backbone": "resnet18",
                                       "model": "rf", "tag": "eurosat_resnet18_rf"}))
    # MLP transfer head (no attention / no evidential) as an intermediate baseline
    specs.append(("vision", {"dataset": "eurosat", "backbone": "resnet18", "model": "standard",
                             "tag": "eurosat_resnet18_mlp"}))
    # ProCLIM with five representative encoders
    for bb in ["resnet18", "resnet50", "vit_b_16", "densenet121", "convnext_tiny"]:
        specs.append(("vision", {"dataset": "eurosat", "backbone": bb, "model": "proclim",
                                 "epochs": 40, "lr": 1e-3, "tag": f"eurosat_{bb}_proclim"}))
    return specs


def flood_specs():
    specs = []
    base = {"dataset": "flood", "backbone": "resnet18", "epochs": 30, "lr": 1e-3}
    specs.append(("vision", {**base, "model": "proclim", "modality": "sar", "fusion": False,
                             "tag": "flood_sar_proclim"}))
    specs.append(("vision", {**base, "model": "proclim", "modality": "optical", "fusion": False,
                             "tag": "flood_opt_proclim"}))
    specs.append(("vision", {**base, "model": "proclim", "modality": "both", "fusion": False,
                             "tag": "flood_late_fusion"}))
    specs.append(("vision", {**base, "model": "proclim", "modality": "both", "fusion": True,
                             "tag": "flood_proclim"}))
    specs.append(("vision", {**base, "model": "standard", "modality": "both", "fusion": True,
                             "tag": "flood_mlp_fusion"}))
    for bb in ["resnet50", "convnext_tiny"]:
        specs.append(("vision", {**base, "backbone": bb, "model": "proclim", "fusion": True,
                                 "tag": f"flood_{bb}_proclim"}))
    specs.append(("vision_classical", {"dataset": "flood", "backbone": "resnet18",
                                       "model": "logreg", "tag": "flood_logreg"}))
    specs.append(("vision_classical", {"dataset": "flood", "backbone": "resnet18",
                                       "model": "rf", "tag": "flood_rf"}))
    return specs


def temporal_main_specs():
    specs = []
    for ds in ["jena", "ghcn"]:
        for m in ["proclim", "transformer", "tcn", "lstm", "gru", "cnn"]:
            # GHCN precipitation is zero-inflated: the mode-seeking NIG head collapses,
            # so every GHCN model uses the heteroscedastic Gaussian head instead
            extra = {} if ds == "jena" else {"evidential": False}
            specs.append(("temporal", {"dataset": ds, "model": m, "epochs": 35,
                                       "train_stride": 4 if ds == "jena" else 2,
                                       **extra, "tag": f"{ds}_{m}"}))
    return specs


def vision_ablation_specs():
    base = {"dataset": "eurosat", "backbone": "resnet18", "model": "proclim", "epochs": 20}
    specs = []
    for lr in [1e-4, 5e-4, 1e-3, 5e-3]:
        specs.append(("vision", {**base, "lr": lr, "tag": f"abl_eurosat_lr_{lr}"}))
    for bs in [128, 256, 512]:
        specs.append(("vision", {**base, "batch": bs, "tag": f"abl_eurosat_batch_{bs}"}))
    for wd in [0.0, 1e-4, 1e-2]:
        specs.append(("vision", {**base, "wd": wd, "tag": f"abl_eurosat_wd_{wd}"}))
    for dp in [0.0, 0.2, 0.4]:
        specs.append(("vision", {**base, "dropout": dp, "tag": f"abl_eurosat_dropout_{dp}"}))
    for dim in [64, 128, 256]:
        specs.append(("vision", {**base, "dim": dim, "tag": f"abl_eurosat_dim_{dim}"}))
    for d in [0, 1, 2]:
        specs.append(("vision", {**base, "depth": d, "tag": f"abl_eurosat_depth_{d}"}))
    for lam in [0.0, 0.005, 0.02, 0.05, 0.2]:
        specs.append(("vision", {**base, "lam": lam, "tag": f"abl_eurosat_lam_{lam}"}))
    for comp in ["no_cbam", "single_scale", "no_transformer"]:
        specs.append(("vision", {**base, "model": comp, "tag": f"abl_eurosat_{comp}"}))
    specs.append(("vision", {**base, "evidential": False, "tag": "abl_eurosat_no_evidential"}))
    for s in [1, 2, 3]:
        specs.append(("vision", {**base, "seed": s, "tag": f"abl_eurosat_seed_{s}"}))
    return specs


def temporal_ablation_specs():
    specs = []
    base = {"dataset": "jena", "model": "proclim", "epochs": 20, "train_stride": 6}
    for dim in [32, 48, 64, 96]:
        specs.append(("temporal", {**base, "dim": dim, "tag": f"abl_jena_dim_{dim}"}))
    for dp in [0.0, 0.1, 0.2]:
        specs.append(("temporal", {**base, "dropout": dp, "tag": f"abl_jena_dropout_{dp}"}))
    for lr in [3e-4, 1e-3, 3e-3]:
        specs.append(("temporal", {**base, "lr": lr, "tag": f"abl_jena_lr_{lr}"}))
    for lc in [0.0, 0.25, 1.0]:
        specs.append(("temporal", {**base, "lam_cls": lc, "tag": f"abl_jena_lamcls_{lc}"}))
    for ln in [0.01, 0.1]:
        specs.append(("temporal", {**base, "lam_nig": ln, "tag": f"abl_jena_lamnig_{ln}"}))
    base_g = {"dataset": "ghcn", "model": "proclim", "epochs": 20, "train_stride": 2,
              "evidential": False}
    for dim in [32, 64, 96]:
        specs.append(("temporal", {**base_g, "dim": dim, "tag": f"abl_ghcn_dim_{dim}"}))
    for lr in [3e-4, 1e-3, 3e-3]:
        specs.append(("temporal", {**base_g, "lr": lr, "tag": f"abl_ghcn_lr_{lr}"}))
    return specs


STAGES = {
    "vision_main": vision_main_specs,
    "flood": flood_specs,
    "temporal_main": temporal_main_specs,
    "vision_ablation": vision_ablation_specs,
    "temporal_ablation": temporal_ablation_specs,
}


# ----------------------------------------------------------------------
# worker
# ----------------------------------------------------------------------
def run_spec(spec):
    kind, cfg = spec
    tag = cfg["tag"]
    out_path = f"{RES}/{tag}.json"
    if os.path.exists(out_path):
        return tag, "skip", 0.0
    t0 = time.perf_counter()
    try:
        from .experiments import vision as V
        from .experiments import temporal as T
        if kind == "vision":
            out = V.train(V.VisionConfig(**{k: v for k, v in cfg.items() if k != "tag"}),
                          verbose=False)
            res = out["result"]
            np.savez_compressed(f"{RES}/{tag}_pred.npz", prob=out["prob"], unc=out["unc"],
                                y=out["y"], prob_cal=out["prob_cal"])
        elif kind == "vision_classical":
            vc = V.VisionConfig(**{k: v for k, v in cfg.items() if k not in ("tag", "model")})
            res = V.classical_baseline(vc, cfg["model"])
        else:
            out = T.train(T.TemporalConfig(**{k: v for k, v in cfg.items() if k != "tag"}),
                          verbose=False)
            res = out["result"]
            np.savez_compressed(f"{RES}/{tag}_pred.npz", mu=out["mu"], sigma=out["sigma"],
                                y=out["y"], prob=out["prob"], ycls=out["ycls"])
        res["tag"] = tag
        res["wall_time_s"] = time.perf_counter() - t0
        json.dump(res, open(out_path, "w"), indent=1)
        return tag, "ok", res["wall_time_s"]
    except Exception:
        traceback.print_exc()
        return tag, "fail", time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--include", default="", help="regex filter on tags")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    os.environ["PROCLIM_THREADS"] = str(a.threads)
    stages = list(STAGES) if a.stage == "all" else [a.stage]
    specs = [s for st in stages for s in STAGES[st]()]
    if a.include:
        import re as _re
        specs = [s for s in specs if _re.search(a.include, s[1]["tag"])]
    print(f"running {len(specs)} experiments with {a.workers} workers")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_spec, s) for s in specs]
        for f in as_completed(futs):
            tag, status, dt = f.result()
            print(f"  [{status:4s}] {tag:45s} {dt:6.1f}s", flush=True)
    print(f"total {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
