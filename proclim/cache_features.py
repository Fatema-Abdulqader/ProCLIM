"""Cache frozen multi-scale backbone features to speed up head training on CPU.

Usage
-----
python -m proclim.cache_features --dataset eurosat --backbone resnet18
python -m proclim.cache_features --dataset flood --backbone resnet18
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from tqdm import tqdm

from .models.vision import FeatureExtractor
from .utils import configure_threads

from .paths import CACHE_DIR as CACHE, PROCESSED_DATA_DIR as PROC
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _to_tensor(batch_u8: np.ndarray, channels: int = 3) -> torch.Tensor:
    x = batch_u8.astype(np.float32) / 255.0
    if channels == 3 and x.shape[1] == 2:            # SAR VV/VH -> pseudo-RGB
        x = np.repeat(x, 3, axis=1)
    elif channels == 3 and x.shape[1] > 3:
        x = x[:, :3]
    mu, sd = MEAN[:, : x.shape[1]], STD[:, : x.shape[1]]
    x = (x - mu) / sd
    return torch.from_numpy(x)


@torch.no_grad()
def cache_stream(arr: np.ndarray, backbone: str, out_dir: str, batch: int = 256,
                 channels: int = 3, tag: str = "") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    if channels == 2 and backbone.startswith("vit"):   # ViT patch-embed expects 3 planes
        channels = 3
    model = FeatureExtractor(backbone, in_channels=channels if channels != 3 else 3,
                             pretrained=True).eval()
    n = len(arr)
    stores = None
    t0 = time.perf_counter()
    for i in tqdm(range(0, n, batch), desc=f"{tag or backbone}", ncols=80):
        x = _to_tensor(arr[i:i + batch], channels)
        feats = model(x)
        if stores is None:
            stores = [np.lib.format.open_memmap(f"{out_dir}/s{k}.npy", mode="w+",
                                                dtype=np.float16,
                                                shape=(n, *f.shape[1:])) for k, f in enumerate(feats)]
        for k, f in enumerate(feats):
            stores[k][i:i + len(f)] = f.numpy().astype(np.float16)
    for s in stores:
        s.flush()
    dt = time.perf_counter() - t0
    meta = {"backbone": backbone, "n": n, "shapes": [list(s.shape[1:]) for s in stores],
            "extract_seconds": dt, "ms_per_sample": dt / n * 1000}
    json.dump(meta, open(f"{out_dir}/meta.json", "w"), indent=2)
    print(f"  cached {n} samples in {dt:.1f}s ({dt / n * 1000:.2f} ms/sample) -> {out_dir}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["eurosat", "flood"])
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    configure_threads(6)

    if a.dataset == "eurosat":
        d = np.load(f"{PROC}/eurosat.npz")
        X = d["X"].transpose(0, 3, 1, 2)          # N,3,64,64
        cache_stream(X, a.backbone, f"{CACHE}/eurosat/{a.backbone}")
    else:
        d = np.load(f"{PROC}/flood.npz")
        S1, S2 = d["S1"], d["S2"]
        rgb = S2[:, [3, 2, 1]]                    # B4, B3, B2
        cache_stream(S1, a.backbone, f"{CACHE}/flood/sar_{a.backbone}", channels=2, tag="sar")
        cache_stream(rgb, a.backbone, f"{CACHE}/flood/opt_{a.backbone}", channels=3, tag="optical")


if __name__ == "__main__":
    main()
