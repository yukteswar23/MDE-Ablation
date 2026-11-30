"""One-time preprocessing: decode NYUv2 (sync train + labelled test) and store at 240x320.

RGB : 2x2 mean (== bilinear 0.5x, align_corners=False), rounded to uint8   -> rgb.npy   [N,240,320,3]
Depth: nearest 0.5x (== F.interpolate nearest -> pixel [2i,2j]) in mm      -> depth.npy [N,240,320] uint16
names.json keeps the rgb relative path of every row (used for the scene-grouped train/val split).
"""
import os, sys, json, argparse
import numpy as np
from PIL import Image
from multiprocessing import Pool


def resolve(root, rel, sub):
    for p in (os.path.join(root, rel), os.path.join(root, sub, rel)):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(rel)


def load_pair(args):
    root, rgb_rel, dep_rel, sub = args
    rgb = np.asarray(Image.open(resolve(root, rgb_rel, sub)).convert("RGB"), dtype=np.float32)
    rgb = rgb.reshape(240, 2, 320, 2, 3).mean(axis=(1, 3))
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    dep = np.asarray(Image.open(resolve(root, dep_rel, sub)), dtype=np.uint16)[::2, ::2].copy()
    return rgb, dep


def build(root, list_name, sub, out_dir, workers):
    pairs = []
    with open(os.path.join(root, list_name)) as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 2:
                pairs.append((p[0].lstrip("/"), p[1].lstrip("/")))
    n = len(pairs)
    os.makedirs(out_dir, exist_ok=True)
    rgb_mm = np.lib.format.open_memmap(os.path.join(out_dir, "rgb.npy"), mode="w+", dtype=np.uint8, shape=(n, 240, 320, 3))
    dep_mm = np.lib.format.open_memmap(os.path.join(out_dir, "depth.npy"), mode="w+", dtype=np.uint16, shape=(n, 240, 320))
    with Pool(workers) as pool:
        for i, (r, d) in enumerate(pool.imap(load_pair, [(root, a, b, sub) for a, b in pairs], chunksize=64)):
            rgb_mm[i] = r
            dep_mm[i] = d
            if i % 5000 == 0:
                print(f"{list_name}: {i}/{n}", flush=True)
    rgb_mm.flush(); dep_mm.flush()
    with open(os.path.join(out_dir, "names.json"), "w") as f:
        json.dump([a for a, _ in pairs], f)
    print(f"{list_name}: wrote {n} samples to {out_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    build(a.data_dir, "train.txt", "sync", os.path.join(a.cache_dir, "trainval"), a.workers)
    build(a.data_dir, "test.txt", "test", os.path.join(a.cache_dir, "test"), a.workers)
