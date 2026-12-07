"""Build compact NumPy caches for the four evaluation streams.

Streams
-------
eurosat : Sentinel-2 land-use / land-cover tiles (10 classes, 64x64 RGB)
flood   : Sen1Floods11 hand-labelled chips (Sentinel-1 VV/VH + Sentinel-2 L1C)
jena    : Jena Climate 2009-2016 (14 meteorological variables, 10-min -> hourly)
ghcn    : NOAA GHCN-Daily station records (daily TMAX/TMIN/PRCP)

Run:  python -m proclim.prepare_data --all
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import urllib.request
from typing import List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .paths import RAW_DATA_DIR as RAW, PROCESSED_DATA_DIR as OUT

EUROSAT_CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
                   "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]

GHCN_STATIONS = {
    "USW00094728": "New York Central Park",
    "USW00023174": "Los Angeles Intl",
    "USW00094846": "Chicago O'Hare",
    "USW00012918": "Houston Intercontinental",
    "USW00012839": "Miami Intl",
    "USW00024233": "Seattle Tacoma",
    "USW00023062": "Denver Intl",
    "USW00014922": "Minneapolis St Paul",
    "USW00013874": "Atlanta Hartsfield",
    "USW00014739": "Boston Logan",
    "USW00023234": "San Francisco Intl",
    "USW00013961": "Dallas Fort Worth",
    "USW00024127": "Salt Lake City",
    "USW00013743": "Washington Reagan",
}


# ======================================================================================
# EuroSAT
# ======================================================================================
def prepare_eurosat(seed: int = 42) -> None:
    print("[eurosat] loading parquet ...")
    tr = pd.read_parquet(f"{RAW}/eurosat_train.parquet")
    te = pd.read_parquet(f"{RAW}/eurosat_test.parquet")
    df = pd.concat([tr, te], ignore_index=True)

    imgs, labels = [], []
    for rec, lab in tqdm(zip(df["image"], df["label"]), total=len(df), ncols=80):
        arr = np.array(Image.open(io.BytesIO(rec["bytes"])).convert("RGB"), dtype=np.uint8)
        imgs.append(arr)
        labels.append(int(lab))
    X = np.stack(imgs)
    y = np.asarray(labels, dtype=np.int64)

    # stratified 60/20/20 split
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    for c in range(len(EUROSAT_CLASSES)):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr, n_va = int(0.6 * n), int(0.2 * n)
        train_idx += idx[:n_tr].tolist()
        val_idx += idx[n_tr:n_tr + n_va].tolist()
        test_idx += idx[n_tr + n_va:].tolist()

    split = np.zeros(len(y), dtype=np.int8)
    split[val_idx] = 1
    split[test_idx] = 2
    np.savez_compressed(f"{OUT}/eurosat.npz", X=X, y=y, split=split)
    json.dump({"classes": EUROSAT_CLASSES, "n": int(len(y)),
               "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx)},
              open(f"{OUT}/eurosat_meta.json", "w"), indent=2)
    print(f"[eurosat] X={X.shape} train/val/test={len(train_idx)}/{len(val_idx)}/{len(test_idx)}")


# ======================================================================================
# Sen1Floods11
# ======================================================================================
def _s1_to_u8(a: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(a, nan=-50.0, posinf=-50.0, neginf=-50.0)
    a = np.clip(a, -50.0, 0.0)
    return ((a + 50.0) / 50.0 * 255.0).astype(np.uint8)


def _s2_to_u8(a: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(a, nan=0.0)
    a = np.clip(a.astype(np.float32) / 10000.0, 0.0, 1.0)
    return (np.sqrt(a) * 255.0).astype(np.uint8)  # gamma 0.5 stretch


def prepare_flood(patch: int = 128, min_frac: float = 0.02) -> None:
    import tifffile
    base = f"{RAW}/sen1floods11_v1.1"
    split_files = {"train": f"{base}/splits/flood_train_data.txt",
                   "val": f"{base}/splits/flood_valid_data.txt",
                   "test": f"{base}/splits/flood_test_data.txt"}
    s1_list, s2_list, y_list, frac_list, split_list, chip_list = [], [], [], [], [], []
    split_code = {"train": 0, "val": 1, "test": 2}

    for sp, fp in split_files.items():
        chips = [l.strip() for l in open(fp) if l.strip()]
        for chip in tqdm(chips, desc=f"flood/{sp}", ncols=80):
            try:
                s1 = tifffile.imread(f"{base}/data/S1GRDHand/{chip}_S1Hand.tif")
                s2 = tifffile.imread(f"{base}/data/S2L1CHand/{chip}_S2Hand.tif")
                lb = tifffile.imread(f"{base}/data/LabelHand/{chip}_LabelHand.tif")
            except FileNotFoundError:
                continue
            s1 = _s1_to_u8(s1)
            s2 = _s2_to_u8(s2)
            H, W = lb.shape
            for i in range(0, H - patch + 1, patch):
                for j in range(0, W - patch + 1, patch):
                    lab = lb[i:i + patch, j:j + patch]
                    valid = lab >= 0
                    if valid.sum() < 0.5 * patch * patch:
                        continue
                    frac = float((lab[valid] == 1).mean())
                    s1_list.append(s1[:, i:i + patch, j:j + patch])
                    s2_list.append(s2[:, i:i + patch, j:j + patch])
                    y_list.append(int(frac >= min_frac))
                    frac_list.append(frac)
                    split_list.append(split_code[sp])
                    chip_list.append(chip)

    S1 = np.stack(s1_list)   # (N,2,128,128) uint8
    S2 = np.stack(s2_list)   # (N,13,128,128) uint8
    y = np.asarray(y_list, dtype=np.int64)
    frac = np.asarray(frac_list, dtype=np.float32)
    split = np.asarray(split_list, dtype=np.int8)
    np.savez_compressed(f"{OUT}/flood.npz", S1=S1, S2=S2, y=y, frac=frac, split=split)
    np.save(f"{OUT}/flood_chips.npy", np.asarray(chip_list))
    meta = {"patch": patch, "n": int(len(y)),
            "pos_rate": float(y.mean()),
            "splits": {s: int((split == c).sum()) for s, c in split_code.items()},
            "s1_channels": ["VV", "VH"],
            "s2_channels": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A",
                            "B9", "B10", "B11", "B12"],
            "rgb_idx": [3, 2, 1]}
    json.dump(meta, open(f"{OUT}/flood_meta.json", "w"), indent=2)
    print(f"[flood] S1={S1.shape} S2={S2.shape} pos={y.mean():.3f} {meta['splits']}")


# ======================================================================================
# Jena Climate
# ======================================================================================
def prepare_jena(seq_len: int = 72, horizons: Tuple[int, ...] = (1, 3, 6, 12, 24),
                 stride: int = 2) -> None:
    df = pd.read_csv(f"{RAW}/jena_climate_2009_2016.csv")
    df["Date Time"] = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")
    df = df.set_index("Date Time")
    cols = [c for c in df.columns]
    hourly = df.resample("1h").mean().interpolate(limit_direction="both")
    X_raw = hourly[cols].to_numpy(dtype=np.float32)
    t_idx = cols.index("T (degC)")

    n = len(X_raw)
    hmax = max(horizons)
    starts = np.arange(0, n - seq_len - hmax, stride)
    X = np.stack([X_raw[s:s + seq_len] for s in starts])
    Y = np.stack([X_raw[starts + seq_len + h - 1, t_idx] for h in horizons], axis=1)

    # extreme-heat label from the maximum temperature in the next 24 h
    fut_max = np.array([X_raw[s + seq_len:s + seq_len + 24, t_idx].max() for s in starts])
    y_cls = np.where(fut_max >= 30.0, 2, np.where(fut_max >= 25.0, 1, 0)).astype(np.int64)

    n_tr, n_va = int(0.7 * len(starts)), int(0.85 * len(starts))
    split = np.zeros(len(starts), dtype=np.int8)
    split[n_tr:n_va] = 1
    split[n_va:] = 2

    mu, sd = X[:n_tr].reshape(-1, X.shape[-1]).mean(0), X[:n_tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
    Xn = (X - mu) / sd
    np.savez_compressed(f"{OUT}/jena.npz", X=Xn.astype(np.float32), Y=Y.astype(np.float32),
                        y_cls=y_cls, split=split, raw_T=X_raw[:, t_idx][starts + seq_len - 1])
    meta = {"variables": cols, "seq_len": seq_len, "horizons": list(horizons),
            "n": int(len(starts)), "n_train": int(n_tr), "n_val": int(n_va - n_tr),
            "n_test": int(len(starts) - n_va), "t_index": t_idx,
            "mu": mu.tolist(), "sd": sd.tolist(),
            "class_balance": {int(k): int(v) for k, v in zip(*np.unique(y_cls, return_counts=True))}}
    json.dump(meta, open(f"{OUT}/jena_meta.json", "w"), indent=2)
    print(f"[jena] X={X.shape} Y={Y.shape} classes={meta['class_balance']}")


# ======================================================================================
# GHCN-Daily
# ======================================================================================
def _download_ghcn(station: str) -> str:
    path = f"{RAW}/ghcn_{station}.csv.gz"
    if not os.path.exists(path):
        url = f"https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/{station}.csv.gz"
        urllib.request.urlretrieve(url, path)
    return path


def prepare_ghcn(seq_len: int = 30, stride: int = 2) -> None:
    Xs, ys_reg, ys_cls, ys_tmax, splits, st_ids = [], [], [], [], [], []
    for sid, name in GHCN_STATIONS.items():
        try:
            path = _download_ghcn(sid)
            df = pd.read_csv(path, header=None, usecols=[1, 2, 3],
                             names=["date", "elem", "val"])
        except Exception as e:  # pragma: no cover - network dependent
            print("  skip", sid, e)
            continue
        df = df[df.elem.isin(["PRCP", "TMAX", "TMIN"])]
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
        wide = df.pivot_table(index="date", columns="elem", values="val", aggfunc="first")
        wide = wide.reindex(pd.date_range("2005-01-01", "2024-12-31", freq="D"))
        wide = wide.interpolate(limit=5).ffill().bfill()
        if wide[["PRCP", "TMAX"]].isna().all().any():
            continue
        prcp = wide["PRCP"].to_numpy(dtype=np.float32) / 10.0    # tenths mm -> mm
        tmax = wide["TMAX"].to_numpy(dtype=np.float32) / 10.0    # tenths degC
        tmin = wide["TMIN"].to_numpy(dtype=np.float32) / 10.0
        # precipitation is heavy tailed: log1p plus 3-day and 7-day accumulations make the
        # antecedent wetness visible to the model without discarding the raw magnitude
        prcp_s = pd.Series(prcp)
        prcp_3 = prcp_s.rolling(3, min_periods=1).sum().to_numpy(dtype=np.float32)
        prcp_7 = prcp_s.rolling(7, min_periods=1).sum().to_numpy(dtype=np.float32)
        feats = np.stack([prcp, np.log1p(prcp), prcp_3, prcp_7, tmax, tmin,
                          (tmax + tmin) / 2, tmax - tmin,
                          np.sin(2 * np.pi * np.arange(len(prcp)) / 365.25),
                          np.cos(2 * np.pi * np.arange(len(prcp)) / 365.25)], axis=1)
        n = len(feats)
        idx = np.arange(0, n - seq_len - 1, stride)
        X = np.stack([feats[i:i + seq_len] for i in idx])
        y_next = prcp[idx + seq_len]
        y_hot = tmax[idx + seq_len]
        thr = np.percentile(prcp[prcp > 0.2], 90) if (prcp > 0.2).any() else 10.0
        y_cls = (y_next >= max(thr, 5.0)).astype(np.int64)
        years = wide.index.year.to_numpy()[idx + seq_len]
        split = np.where(years <= 2018, 0, np.where(years <= 2021, 1, 2)).astype(np.int8)
        Xs.append(X); ys_reg.append(y_next); ys_cls.append(y_cls); ys_tmax.append(y_hot)
        splits.append(split); st_ids.append(np.full(len(idx), len(st_ids)))
        print(f"  {sid:12s} {name:24s} days={n} windows={len(idx)} pos={y_cls.mean():.3f}")

    X = np.concatenate(Xs); y_reg = np.concatenate(ys_reg); y_cls = np.concatenate(ys_cls)
    y_tmax = np.concatenate(ys_tmax); split = np.concatenate(splits); st = np.concatenate(st_ids)
    mu = X[split == 0].reshape(-1, X.shape[-1]).mean(0)
    sd = X[split == 0].reshape(-1, X.shape[-1]).std(0) + 1e-6
    np.savez_compressed(f"{OUT}/ghcn.npz", X=((X - mu) / sd).astype(np.float32),
                        y_reg=y_reg.astype(np.float32), y_cls=y_cls, y_tmax=y_tmax.astype(np.float32),
                        split=split, station=st)
    meta = {"stations": {str(i): n for i, n in enumerate(list(GHCN_STATIONS.values())[:len(st)])},
            "seq_len": seq_len, "n": int(len(X)),
            "n_train": int((split == 0).sum()), "n_val": int((split == 1).sum()),
            "n_test": int((split == 2).sum()), "pos_rate": float(y_cls.mean()),
            "features": ["PRCP", "PRCP_log", "PRCP_3d", "PRCP_7d", "TMAX", "TMIN", "TMEAN",
                         "DTR", "doy_sin", "doy_cos"],
            "mu": mu.tolist(), "sd": sd.tolist()}
    json.dump(meta, open(f"{OUT}/ghcn_meta.json", "w"), indent=2)
    print(f"[ghcn] X={X.shape} pos={y_cls.mean():.3f} train/val/test="
          f"{meta['n_train']}/{meta['n_val']}/{meta['n_test']}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    todo = ["eurosat", "flood", "jena", "ghcn"] if (a.all or not a.only) else [a.only]
    for t in todo:
        globals()[f"prepare_{t}"]()
