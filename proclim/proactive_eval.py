"""Evaluate the proactive decision layer and conformal calibration from saved predictions.

Decision rules compared on every event stream:

* ``p >= 0.5``              -- conventional probability threshold
* ``p >= tau*``             -- cost-optimal threshold, tau* = c_FP / (c_FP + c_FN)
* ``p_iso >= tau*``         -- the same rule after isotonic recalibration of the event
                               probability on the first half of the test period
* ``p + beta u >= 0.5``     -- uncertainty-adjusted upper confidence bound

The isotonic step matters because a cost-optimal threshold is only optimal when the
probability it thresholds is calibrated; over-estimated event probabilities make the
theoretical threshold over-alert.  Every cost is also expressed relative to the
"never alert" policy, which is the correct reference when the base rate is low.
"""
from __future__ import annotations

import json
import os
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .conformal import APSConformal, CQR
from .proactive import alert_metrics, expected_cost, lead_time_analysis, optimal_threshold

from .paths import RAW_RESULTS_DIR as RAW, TABLES_DIR as TAB
C_FP, C_FN = 1.0, 5.0


def load(tag: str) -> Dict[str, np.ndarray]:
    p = dict(np.load(f"{RAW}/{tag}_pred.npz"))
    if "prob_cal" in p:          # temperature-scaled probabilities drive the decision layer
        p["prob_raw"] = p["prob"]
        p["prob"] = p["prob_cal"]
    return p


def _row(yb, score, thr, name, no_alert_cost):
    m = alert_metrics(yb, score, thr)
    c = expected_cost(yb, score, thr, C_FP, C_FN)
    return {"rule": name, "precision": m["precision"], "recall": m["recall"],
            "far": m["far"], "csi": m["csi"], "cost": c,
            "cost_vs_no_alert": c / max(no_alert_cost, 1e-9)}


def binary_case(tag: str, pos_idx: int = 1) -> Dict:
    p = load(tag)
    prob = np.asarray(p["prob"], float)
    y = np.asarray(p["ycls"] if "ycls" in p else p["y"]).reshape(-1)
    u = 1.0 - prob.max(1)
    ybin = (y == pos_idx).astype(int)
    pbin = prob[:, pos_idx]
    tau = optimal_threshold(C_FP, C_FN)
    no_alert = C_FN * ybin.mean()

    half = len(y) // 2
    iso = IsotonicRegression(out_of_bounds="clip").fit(pbin[:half], ybin[:half])
    p_iso = iso.predict(pbin[half:])

    rows = [
        _row(ybin[half:], pbin[half:], 0.5, "p>=0.5", no_alert),
        _row(ybin[half:], pbin[half:], tau, "p>=tau*", no_alert),
        _row(ybin[half:], p_iso, tau, "p_iso>=tau*", no_alert),
        _row(ybin[half:], np.clip(pbin[half:] + 0.5 * u[half:] * (1 - pbin[half:]), 0, 1),
             0.5, "p+beta*u>=0.5", no_alert),
    ]
    out = {r["rule"]: r for r in rows}
    out["no_alert_cost"] = float(no_alert)
    out["threshold_tau"] = float(tau)
    out["pos_rate"] = float(ybin.mean())
    out["mean_p"] = float(pbin.mean())
    out["mean_p_iso"] = float(p_iso.mean())
    out["n"] = int(len(ybin))
    # conformal prediction sets (90 %), calibrated on the first half of the test period
    ylab = y.astype(int)
    aps = APSConformal(alpha=0.1).calibrate(prob[:half], ylab[:half])
    out["conformal"] = aps.evaluate(prob[half:], ylab[half:])
    return out


def regression_case(tag: str) -> Dict:
    p = load(tag)
    mu, sig, y = p["mu"], p["sigma"], p["y"]
    half = len(y) // 2
    cqr = CQR(alpha=0.1).calibrate(mu[:half, -1], sig[:half, -1], y[:half, -1])
    res = cqr.evaluate(mu[half:, -1], sig[half:, -1], y[half:, -1])
    z = np.abs(y[:, -1] - mu[:, -1]) / np.clip(sig[:, -1], 1e-6, None)
    res["raw_coverage"] = float(np.mean(z <= 1.96))
    res["split_half_raw_coverage"] = float(np.mean(z[half:] <= 1.96))
    res["q_conformal"] = float(cqr.q)
    return res


def lead_time_case(tag: str, pos_idx: int = 1, stride_h: int = 2, window: int = 6) -> Dict:
    p = load(tag)
    prob = p["prob"]
    y = p["ycls"] if "ycls" in p else p["y"]
    ybin = (y == pos_idx).astype(int)
    u = 1.0 - prob.max(1)
    base = lead_time_analysis(prob[:, pos_idx], ybin, 0.5, window)
    ucb = lead_time_analysis(np.clip(prob[:, pos_idx] + 0.5 * u * (1 - prob[:, pos_idx]), 0, 1),
                             ybin, 0.5, window)
    return {"base": base, "ucb": ucb, "stride_h": stride_h}


DATASETS = [
            ("flood_proclim", "Sen1Floods11 flood", 1),
            ("ghcn_proclim", "GHCN extreme rain", 1),
            ("jena_proclim", "Jena extreme heat", 2)]


def main() -> None:
    rows, summary = [], {}
    for tag, label, pos in DATASETS:
        if not os.path.exists(f"{RAW}/{tag}_pred.npz"):
            continue
        r = binary_case(tag, pos)
        summary[label] = r
        for rule in ["p>=0.5", "p>=tau*", "p_iso>=tau*", "p+beta*u>=0.5"]:
            m = r[rule]
            rows.append({"dataset": label, "rule": rule, **{k: m[k] for k in
                         ("precision", "recall", "far", "csi", "cost", "cost_vs_no_alert")}})
    df = pd.DataFrame(rows)
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(f"{TAB}/proactive.csv", index=False)
    print(df.round(4).to_string())

    lead = {}
    for tag in ["jena_proclim", "ghcn_proclim"]:
        if os.path.exists(f"{RAW}/{tag}_pred.npz"):
            lead[tag] = lead_time_case(tag, pos_idx=2 if tag.startswith("jena") else 1,
                                       stride_h=2 if tag.startswith("jena") else 1,
                                       window=6 if tag.startswith("jena") else 3)
    reg = {}
    for tag in ["jena_proclim"]:
        if os.path.exists(f"{RAW}/{tag}_pred.npz"):
            reg[tag] = regression_case(tag)
    json.dump({"lead_time": lead, "regression_conformal": reg, "decision": summary},
              open(f"{TAB}/proactive_extra.json", "w"), indent=2)
    print(json.dumps({"lead_time": lead, "regression_conformal": reg}, indent=2))

    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Proactive decision layer: alert quality of four decision rules on the "
             r"held-out test periods ($c_{\mathrm{FP}}=1$, $c_{\mathrm{FN}}=5$, "
             r"$\tau^{\star}=1/6$; cost is normalised by the cost of never alerting, so values "
             r"below 1.0 indicate a useful policy).}",
             r"\label{tab:proactive}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{llccccc}", r"\toprule",
             r"Dataset & Decision rule & Prec. & Rec. & FAR & CSI & Cost / no-alert \\", r"\midrule"]
    for ds in df["dataset"].unique():
        sub = df[df["dataset"] == ds]
        for i, (_, r) in enumerate(sub.iterrows()):
            name = ds if i == 0 else ""
            rule = {"p>=0.5": r"$p\ge0.5$", "p>=tau*": r"$p\ge\tau^{\star}$",
                    "p_iso>=tau*": r"$p_{\mathrm{iso}}\ge\tau^{\star}$",
                    "p+beta*u>=0.5": r"$p+\beta u\ge0.5$"}[r["rule"]]
            lines.append(f"{name} & {rule} & {r['precision']:.3f} & {r['recall']:.3f} & "
                         f"{r['far']:.3f} & {r['csi']:.3f} & {r['cost_vs_no_alert']:.2f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}}", r"\end{table}", ""]
    open(f"{TAB}/tab_proactive.tex", "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
