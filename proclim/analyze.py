"""Aggregate raw experiment results into CSV, Markdown and LaTeX tables."""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from .paths import RAW_RESULTS_DIR as RAW, TABLES_DIR as TAB, PROCESSED_DATA_DIR as PROC
os.makedirs(TAB, exist_ok=True)

NICE = {
    "proclim": "ProCLIM (ours)",
    "standard": "MLP head",
    "no_cbam": "w/o CBAM",
    "single_scale": "single-scale",
    "no_transformer": "w/o token transformer",
    "logreg": "Linear probe",
    "rf": "Random forest",
    "lstm": "LSTM", "gru": "GRU", "cnn": "1-D CNN",
    "transformer": "Transformer-only", "tcn": "TCN-only",
}
FLOOD_NAME = {
    "flood_sar_proclim": "ProCLIM, SAR only",
    "flood_opt_proclim": "ProCLIM, optical only",
    "flood_late_fusion": "ProCLIM, late fusion",
    "flood_proclim": "ProCLIM, gated fusion",
    "flood_proclim_tuned": "ProCLIM, gated fusion (tuned)",
    "flood_mlp_fusion": "MLP fusion",
    "flood_resnet50_proclim": "ProCLIM, gated fusion (ResNet-50)",
    "flood_convnext_tiny_proclim": "ProCLIM, gated fusion (ConvNeXt-T)",
    "flood_logreg": "Linear probe",
    "flood_rf": "Random forest",
}
BACKBONE_NICE = {
    "resnet18": "ResNet-18", "resnet50": "ResNet-50", "mobilenet_v3_large": "MobileNetV3-L",
    "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121",
    "convnext_tiny": "ConvNeXt-T", "vit_b_16": "ViT-B/16",
}


def load_all() -> Dict[str, dict]:
    out = {}
    for f in sorted(glob.glob(f"{RAW}/*.json")):
        tag = os.path.basename(f)[:-5]
        out[tag] = json.load(open(f))
    return out


def _pct(x):
    return 100.0 * float(x)


# ----------------------------------------------------------------------
def table_vision(res: Dict[str, dict], prefix: str, caption: str, label: str) -> pd.DataFrame:
    fn = label.replace(":", "_")
    rows = []
    for tag, r in res.items():
        if not tag.startswith(prefix) or tag.endswith("_pred"):
            continue
        cfg = r.get("config", {})
        m = r.get("metrics", {})
        if not m:
            continue
        model = cfg.get("model", "")
        bb = cfg.get("backbone", "")
        if prefix.startswith("eurosat"):
            name = f"{BACKBONE_NICE.get(bb, bb)} + {NICE.get(model, model)}"
        elif tag in FLOOD_NAME:
            name = FLOOD_NAME[tag]
        else:
            name = f"{NICE.get(model, model)} [{cfg.get('modality', '')}]"
            if bb != "resnet18":
                name += f" ({BACKBONE_NICE.get(bb, bb)})"
        rows.append({
            "method": name, "tag": tag,
            "acc": _pct(m.get("accuracy", np.nan)),
            "f1": m.get("f1_macro", np.nan),
            "prec": m.get("precision_macro", np.nan),
            "rec": m.get("recall_macro", np.nan),
            "kappa": m.get("kappa", np.nan),
            "auc": m.get("auc", np.nan),
            "ece": m.get("ece", np.nan),
            "ece_ts": m.get("ece_after_ts", np.nan),
            "params_M": r.get("n_params", np.nan) / 1e6,
            "lat_ms": r.get("latency_ms", np.nan),
            "train_min": r.get("train_time_s", np.nan) / 60.0,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["f1", "acc"], ascending=False).reset_index(drop=True)
    df.to_csv(f"{TAB}/{fn}.csv", index=False)
    write_tex_vision(df, caption, label)
    return df


def write_tex_vision(df: pd.DataFrame, caption: str, label: str) -> None:
    fn = label.replace(":", "_")
    lines = [r"\begin{table*}[!t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\footnotesize", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{lcccccccccc}", r"\toprule",
             r"Method & Acc. (\%) & Macro-F1 & Prec. & Rec. & $\kappa$ & AUC & ECE & ECE$_{T}$ & Params (M) & Lat. (ms) \\",
             r"\midrule"]
    for _, r in df.iterrows():
        emph = ("ProCLIM" in r["method"]) and "tuned" not in r["method"]
        bold = (lambda x: r"\textbf{" + x + "}") if emph else (lambda x: x)
        lines.append(" & ".join([
            bold(r["method"]), f"{r['acc']:.2f}", f"{r['f1']:.4f}", f"{r['prec']:.4f}",
            f"{r['rec']:.4f}", f"{r['kappa']:.4f}", f"{r['auc']:.4f}",
            f"{r['ece']:.4f}", "--" if pd.isna(r["ece_ts"]) else f"{r['ece_ts']:.4f}",
            f"{r['params_M']:.2f}",
            f"{r['lat_ms']:.3f}"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""]
    open(f"{TAB}/{fn}.tex", "w").write("\n".join(lines))


def table_temporal(res: Dict[str, dict], ds: str, caption: str, label: str) -> pd.DataFrame:
    fn = label.replace(":", "_")
    rows = []
    for tag, r in res.items():
        if not tag.startswith(ds + "_") or "regression" not in r:
            continue
        cfg = r.get("config", {})
        reg = r["regression"]
        cls = r.get("classification", {})
        per_h = r.get("regression_per_horizon", {})
        row = {"method": NICE.get(cfg.get("model", ""), cfg.get("model", "")), "tag": tag,
               "mae": reg["mae"], "rmse": reg["rmse"], "r2": reg["r2"],
               "mae_mm": reg.get("mae_mm", np.nan),
               "smape": reg.get("smape", np.nan), "crps": reg.get("crps", np.nan),
               "picp": reg.get("picp95", np.nan), "pinaw": reg.get("pinaw", np.nan),
               "f1": cls.get("f1_macro", np.nan), "auc": cls.get("auc", np.nan),
               "ap": cls.get("ap", np.nan),
               "params_k": r.get("n_params", np.nan) / 1e3,
               "lat_ms": r.get("latency_ms", np.nan),
               "train_min": r.get("train_time_s", np.nan) / 60.0}
        if ds == "jena":
            for h in ["h1", "h3", "h6", "h12", "h24"]:
                row[f"mae_{h}"] = per_h.get(h, {}).get("mae", np.nan)
                row[f"r2_{h}"] = per_h.get(h, {}).get("r2", np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("mae").reset_index(drop=True)
    df.to_csv(f"{TAB}/{fn}.csv", index=False)
    write_tex_temporal(df, ds, caption, label)
    return df


def write_tex_temporal(df: pd.DataFrame, ds: str, caption: str, label: str) -> None:
    fn = label.replace(":", "_")
    if ds == "jena":
        head = (r"Method & MAE & MAE$_{1h}$ & MAE$_{3h}$ & MAE$_{6h}$ & MAE$_{12h}$ & MAE$_{24h}$ & "
                r"$R^2_{24h}$ & CRPS & PICP (\%) & PINAW & F1$_{heat}$ & AUC & Lat. (ms) \\")
        cols = ["mae", "mae_h1", "mae_h3", "mae_h6", "mae_h12", "mae_h24", "r2_h24", "crps",
                "picp", "pinaw", "f1", "auc", "lat_ms"]
        fmt = ["{:.2f}", "{:.2f}", "{:.2f}", "{:.2f}", "{:.2f}", "{:.2f}", "{:.3f}", "{:.3f}",
               "{:.1f}", "{:.2f}", "{:.3f}", "{:.3f}", "{:.2f}"]
    else:
        head = (r"Method & MAE$_{\log}$ & RMSE$_{\log}$ & $R^2_{\log}$ & MAE (mm) & sMAPE & CRPS & PICP (\%) & "
                r"PINAW & F1$_{rain}$ & AUC & AP & Lat. (ms) \\")
        cols = ["mae", "rmse", "r2", "mae_mm", "smape", "crps", "picp", "pinaw", "f1", "auc",
                "ap", "lat_ms"]
        fmt = ["{:.3f}", "{:.3f}", "{:.3f}", "{:.2f}", "{:.1f}", "{:.3f}", "{:.1f}", "{:.2f}",
               "{:.3f}", "{:.3f}", "{:.3f}", "{:.2f}"]
    lines = [r"\begin{table*}[!t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\footnotesize", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{l" + "c" * (len(cols)) + "}", r"\toprule",
             head, r"\midrule"]
    for _, r in df.iterrows():
        name = r["method"]
        if "ours" in name:
            name = r"\textbf{" + name + "}"
        vals = []
        for c, f in zip(cols, fmt):
            v = r[c]
            vals.append("--" if pd.isna(v) else f.format(v))
        lines.append(" & ".join([name] + vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""]
    open(f"{TAB}/{fn}.tex", "w").write("\n".join(lines))


# ----------------------------------------------------------------------
# ablation tables
# ----------------------------------------------------------------------
ALIAS = {"lamcls": "lam_cls", "lamnig": "lam_nig", "lr": "lr", "wd": "wd"}


def parse_tag(tag: str, key: str) -> str:
    parts = tag.split("_")
    try:
        i = parts.index(key)
        return "_".join(parts[i + 1:])
    except ValueError:
        return ""


def ablation_table(res: Dict[str, dict], prefix: str, params: List[str], caption: str,
                   label: str) -> pd.DataFrame:
    fn = label.replace(":", "_")
    rows = []
    for tag, r in res.items():
        if not tag.startswith(prefix):
            continue
        cfg = r.get("config", {})
        m = r.get("metrics", {})
        reg = r.get("regression", {})
        cls = r.get("classification", {})
        row = {"tag": tag}
        for p in params:
            val = parse_tag(tag, p)
            if not val:
                val = str(cfg.get(p, cfg.get(ALIAS.get(p, p), "")))
            row[p] = val
        row["acc"] = _pct(m.get("accuracy", np.nan)) if m else np.nan
        row["f1"] = m.get("f1_macro", np.nan) if m else cls.get("f1_macro", np.nan)
        row["auc"] = m.get("auc", np.nan) if m else cls.get("auc", np.nan)
        row["mae"] = reg.get("mae", np.nan)
        row["rmse"] = reg.get("rmse", np.nan)
        row["r2"] = reg.get("r2", np.nan)
        row["crps"] = reg.get("crps", np.nan)
        row["ece"] = m.get("ece", np.nan) if m else cls.get("ece", np.nan)
        row["params_M"] = r.get("n_params", np.nan) / 1e6
        row["train_s"] = r.get("train_time_s", np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(f"{TAB}/{fn}.csv", index=False)
    write_tex_ablation(df, params, caption, label, has_reg=df["mae"].notna().any())
    return df


def write_tex_ablation(df: pd.DataFrame, params: List[str], caption: str, label: str,
                       has_reg: bool) -> None:
    fn = label.replace(":", "_")
    head = [p.capitalize() for p in params]
    head += (["MAE", "RMSE", "$R^2$", "CRPS", "F1$_{cls}$", "AUC", "Train (s)"]
             if has_reg else ["Acc. (\\%)", "Macro-F1", "AUC", "ECE", "Params (M)", "Train (s)"])
    wide = len(head) > 9
    env = "table*" if wide else "table"
    lines = [f"\\begin{{{env}}}[!t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}"]
    if wide:
        lines += [r"\resizebox{\textwidth}{!}{%"]
    lines += [r"\begin{tabular}{l" + "c" * (len(head) - 1) + "}", r"\toprule",
             " & ".join(head) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        vals = [str(r[p]) for p in params]
        if has_reg:
            vals += [f"{r['mae']:.3f}" if pd.notna(r["mae"]) else "--",
                     f"{r['rmse']:.3f}" if pd.notna(r["rmse"]) else "--",
                     f"{r['r2']:.3f}" if pd.notna(r["r2"]) else "--",
                     f"{r['crps']:.3f}" if pd.notna(r["crps"]) else "--",
                     f"{r['f1']:.4f}" if pd.notna(r["f1"]) else "--",
                     f"{r['auc']:.3f}" if pd.notna(r["auc"]) else "--",
                     f"{r['train_s']:.0f}" if pd.notna(r["train_s"]) else "--"]
        else:
            vals += [f"{r['acc']:.2f}" if pd.notna(r["acc"]) else "--",
                     f"{r['f1']:.4f}" if pd.notna(r["f1"]) else "--",
                     f"{r['auc']:.4f}" if pd.notna(r["auc"]) else "--",
                     f"{r['ece']:.4f}" if pd.notna(r["ece"]) else "--",
                     f"{r['params_M']:.3f}" if pd.notna(r["params_M"]) else "--",
                     f"{r['train_s']:.0f}" if pd.notna(r["train_s"]) else "--"]
        lines.append(" & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if wide:
        lines += [r"}"]
    lines += [f"\\end{{{env}}}", ""]
    open(f"{TAB}/{fn}.tex", "w").write("\n".join(lines))


# ----------------------------------------------------------------------
# confusion matrices
# ----------------------------------------------------------------------
def confusion_tables(res: Dict[str, dict], tags: List[str], names: List[List[str]],
                     label: str) -> None:
    fn = label.replace(":", "_")
    fn = label.replace(":", "_")
    lines = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Confusion matrices of \proclim{} on the four test sets (rows: true class, columns: predicted class).}",
             f"\\label{{{label}}}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}"]
    for tag, cls_names in zip(tags, names):
        r = res.get(tag)
        if r is None:
            continue
        cm = np.array(r["confusion"])
        k = len(cls_names)
        colspec = "l" + "r" * k + "r"
        pretty = {"eurosat_convnext_tiny_proclim": "EuroSAT test tiles (ConvNeXt-T + ProCLIM)",
                  "flood_proclim": "Sen1Floods11 (gated fusion)",
                  "jena_proclim": "Jena heat events",
                  "ghcn_proclim": "GHCN extreme rain"}.get(tag, tag.replace('_', ' '))
        w = "0.98\\textwidth" if tag.startswith("eurosat") else "0.32\\textwidth"
        lines += [f"\\begin{{minipage}}[t]{{{w}}}", r"\centering",
                  f"\\textbf{{{pretty}}}\\par\\vspace{{2pt}}",
                  r"\resizebox{\linewidth}{!}{%",
                  f"\\begin{{tabular}}{{{colspec}}}", r"\toprule",
                  " & " + " & ".join(cls_names) + r" & Total \\", r"\midrule"]
        for i, name in enumerate(cls_names):
            row = " & ".join(str(int(v)) for v in cm[i])
            lines.append(f"{name} & {row} & {int(cm[i].sum())} \\\\")
        lines += [r"\midrule",
                  "Predicted & " + " & ".join(str(int(v)) for v in cm.sum(0)) + f" & {int(cm.sum())} \\\\",
                  r"\bottomrule", r"\end{tabular}}", r"\endgraf\end{minipage}\hfill"]
        if tag.startswith("eurosat"):
            lines.append(r"\par\vspace{4pt}")
    lines += [r"\end{table*}", ""]
    open(f"{TAB}/{fn}.tex", "w").write("\n".join(lines))


# ----------------------------------------------------------------------
def lambda_table(res: Dict[str, dict], label: str = "tab:abl_lam") -> None:
    rows = []
    for tag, r in res.items():
        if not tag.startswith("abl_eurosat_lam_"):
            continue
        lam = tag.split("_")[-1]
        m = r.get("metrics", {})
        rows.append((float(lam), m.get("accuracy", np.nan) * 100, m.get("f1_macro", np.nan),
                     m.get("ece", np.nan), m.get("ece_after_ts", np.nan), r.get("n_params", np.nan)))
    rows.sort()
    fn = label.replace(":", "_")
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Effect of the evidential KL weight $\lambda_{\mathrm{KL}}$ on EuroSAT "
             r"(ResNet-18, 20 epochs). ECE$_T$ is measured after temperature scaling.}",
             f"\\label{{{label}}}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{cccccc}", r"\toprule",
             r"$\lambda_{\mathrm{KL}}$ & Acc. (\%) & Macro-F1 & ECE & ECE$_{T}$ & Params (M) \\",
             r"\midrule"]
    best = max(rows, key=lambda t: t[2]) if rows else None
    for lam, acc, f1, ece, ecet, npar in rows:
        star = r"$^{\dagger}$" if best is not None and lam == best[0] else ""
        lines.append(f"{lam:g}{star} & {acc:.2f} & {f1:.4f} & {ece:.4f} & {ecet:.4f} & "
                     f"{npar/1e6:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    open(f"{TAB}/{fn}.tex", "w").write("\n".join(lines))


def timing_table(res: Dict[str, dict], label: str = "tab:timing") -> None:
    picks = [("eurosat_resnet18_proclim", "EuroSAT", "ResNet-18 + ProCLIM"),
             ("eurosat_resnet50_proclim", "EuroSAT", "ResNet-50 + ProCLIM"),
             ("eurosat_densenet121_proclim", "EuroSAT", "DenseNet-121 + ProCLIM"),
             ("eurosat_vit_b_16_proclim", "EuroSAT", "ViT-B/16 + ProCLIM"),
             ("eurosat_resnet50_logreg", "EuroSAT", "ResNet-50 + linear probe"),
             ("eurosat_resnet18_rf", "EuroSAT", "ResNet-18 + random forest"),
             ("eurosat_resnet18_mlp", "EuroSAT", "ResNet-18 + GAP-MLP"),
             ("flood_proclim", "Sen1Floods11", "ResNet-18 + gated fusion"),
             ("flood_sar_proclim", "Sen1Floods11", "ResNet-18 + SAR only"),
             ("jena_proclim", "Jena", "dual-path + ProCLIM"),
             ("jena_transformer", "Jena", "transformer only"),
             ("jena_lstm", "Jena", "LSTM"),
             ("ghcn_proclim", "GHCN", "dual-path + ProCLIM"),
             ("ghcn_lstm", "GHCN", "LSTM")]
    fn = label.replace(":", "_")
    fn = label.replace(":", "_")
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Execution time and model size. Training time is wall-clock on six CPU cores; "
             r"latency is per test sample including the frozen encoder forward pass.}",
             f"\\label{{{label}}}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{llcccc}", r"\toprule",
             r"Dataset & Model & Train (min) & Epoch (s) & Lat. (ms) & Params \\",
             r"\midrule"]
    for tag, ds, name in picks:
        r = res.get(tag)
        if r is None:
            continue
        lat = r.get("latency_ms", np.nan)
        ep = r.get("epoch_time_mean", np.nan)
        npar = r.get("n_params", np.nan)
        pstr = f"{npar/1e6:.2f} M" if npar > 5e5 else f"{npar/1e3:.1f} k"
        epstr = "--" if not np.isfinite(ep) else f"{ep:.1f}"
        lines.append(f"{ds} & {name} & {r.get('train_time_s', np.nan)/60:.1f} & {epstr} & {lat:.2f} & "
                     f"{pstr} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    open(f"{TAB}/{fn}.tex", "w").write("\n".join(lines))



if __name__ == "__main__":
    res = load_all()
    print(f"loaded {len(res)} result files")
    table_vision(res, "eurosat",
                 "EuroSAT land-cover classification: comparison with state-of-the-art transfer-learning baselines under an identical protocol.",
                 "tab:eurosat")
    table_vision(res, "flood",
                 "Sen1Floods11 flood mapping: comparison of fusion strategies and baselines.",
                 "tab:flood")
    table_temporal(res, "jena",
                   "Jena Climate: multi-horizon temperature forecasting and heat-event detection.",
                   "tab:jena")
    table_temporal(res, "ghcn",
                   "GHCN-Daily: next-day precipitation regression and extreme-rainfall detection.",
                   "tab:ghcn")

    ablation_table(res, "abl_eurosat_",
                   ["lr", "batch", "wd", "dropout", "dim", "depth", "lam"],
                   "Hyperparameter ablation on EuroSAT (ResNet-18 encoder, 20 epochs).",
                   "tab:abl_vision")
    ablation_table(res, "abl_jena_", ["dim", "dropout", "lr", "lamcls", "lamnig"],
                   "Hyperparameter ablation on Jena Climate (20 epochs, stride 6).",
                   "tab:abl_jena")
    ablation_table(res, "abl_ghcn_", ["dim", "batch", "lr"],
                   "Hyperparameter ablation on GHCN-Daily (20 epochs).",
                   "tab:abl_ghcn")

    confusion_tables(res,
                     ["eurosat_convnext_tiny_proclim", "flood_proclim", "jena_proclim", "ghcn_proclim"],
                     [json.load(open(str(PROC / "eurosat_meta.json")))["classes"],
                      ["No flood", "Flood"],
                      ["Cool", "Warm", "Extreme"],
                      ["Normal", "Extreme rain"]],
                     "tab:confusion")
    lambda_table(res)
    timing_table(res)
    print("tables written to", TAB)
