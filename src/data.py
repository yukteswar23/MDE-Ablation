"""Cached NYUv2 loader (see prepare_cache.py).

Splits: "test" = official 654 labelled test images; "train"/"val" = scene-grouped 90/10 split of the
sync training list (split_seed 0, so validation scenes never appear in training).
Training augmentation: random 224x304 crop + horizontal flip."""
import os, json, random
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def scene_split(names, split, val_ratio=0.1, split_seed=0):
    scene_map = {}
    for i, n in enumerate(names):
        scene_map.setdefault(os.path.dirname(n), []).append(i)
    scenes = sorted(scene_map)
    random.Random(split_seed).shuffle(scenes)
    n_val = max(1, int(len(scenes) * val_ratio))
    chosen = scenes[:n_val] if split == "val" else scenes[n_val:]
    idx = []
    for sc in sorted(chosen):
        idx.extend(scene_map[sc])
    return idx


class CachedNYU(Dataset):
    """Returns uint8 RGB [3,H,W] and depth in metres [1,H,W]. Normalisation happens on GPU (see to_device)."""

    def __init__(self, cache_dir, split):
        self.split = split
        sub = "test" if split == "test" else "trainval"
        self.dir = os.path.join(cache_dir, sub)
        with open(os.path.join(self.dir, "names.json")) as f:
            names = json.load(f)
        self.indices = list(range(len(names))) if split == "test" else scene_split(names, split)
        self.rgb = None
        self.depth = None

    def _open(self):
        if self.rgb is None:
            self.rgb = np.load(os.path.join(self.dir, "rgb.npy"), mmap_mode="r")
            self.depth = np.load(os.path.join(self.dir, "depth.npy"), mmap_mode="r")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        self._open()
        j = self.indices[i]
        rgb = np.asarray(self.rgb[j])
        dep = np.asarray(self.depth[j])
        if self.split == "train":
            top = random.randint(0, 240 - 224)
            left = random.randint(0, 320 - 304)
            rgb = rgb[top:top + 224, left:left + 304]
            dep = dep[top:top + 224, left:left + 304]
            if random.random() < 0.5:
                rgb = rgb[:, ::-1]
                dep = dep[:, ::-1]
        rgb = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        dep = torch.from_numpy(np.ascontiguousarray(dep).astype(np.float32) / 1000.0).unsqueeze(0)
        return rgb, dep, i


def worker_init(wid):
    s = torch.initial_seed() % 2**32
    random.seed(s + wid)
    np.random.seed((s + wid) % 2**32)


def to_device(rgb_u8, depth, device):
    rgb = rgb_u8.to(device, non_blocking=True).float() / 255.0
    rgb_n = (rgb - MEAN.to(device)) / STD.to(device)
    return rgb_n, rgb, depth.to(device, non_blocking=True)
