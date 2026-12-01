"""Local NYUv2 data and evaluation helpers used by this experiment package.

This is an independent copy of the relevant project helpers so this experiment
can be run from the team repository without editing or importing another
experiment's training entry point.
"""
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


CFG = {
    "nyu": dict(max_d=10.0, min_d=1e-3, scale=1000.0,
                train_crop=(224, 304), resize=(240, 320)),
    "kitti": dict(max_d=80.0, min_d=1e-3, scale=256.0,
                  train_crop=(352, 704), resize=None),
}


class DepthList(Dataset):
    """Read RGB/depth path pairs from a whitespace-separated list."""
    def __init__(self, root, list_file, name, train, depth_root=None,
                 eval_protocol="native"):
        self.root = root
        self.droot = depth_root or root
        self.name = name
        self.train = train
        self.c = CFG[name]
        self.eval_protocol = eval_protocol
        self.items = []
        with open(list_file) as handle:
            for line in handle:
                parts = line.split()
                if len(parts) >= 2 and parts[1] != "None":
                    self.items.append((parts[0].lstrip("/"), parts[1].lstrip("/")))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        rgb_path, depth_path = self.items[index]
        rgb = torch.from_numpy(
            np.array(Image.open(os.path.join(self.root, rgb_path)).convert("RGB"))
        ).permute(2, 0, 1).float() / 255.0
        depth = torch.from_numpy(
            np.array(Image.open(os.path.join(self.droot, depth_path)), dtype=np.float32)
            / self.c["scale"]
        )[None]

        preserve_full_gt = (
            not self.train and self.eval_protocol == "full" and self.name == "nyu"
        )
        if self.c["resize"]:
            rgb = F.interpolate(
                rgb[None], size=self.c["resize"], mode="bilinear",
                antialias=True, align_corners=False
            )[0]
            if not preserve_full_gt:
                depth = F.interpolate(
                    depth[None], size=self.c["resize"], mode="nearest"
                )[0]

        height, width = rgb.shape[-2:]
        if self.train:
            crop_h, crop_w = self.c["train_crop"]
            y = np.random.randint(0, height - crop_h + 1)
            x = np.random.randint(0, width - crop_w + 1)
            rgb = rgb[:, y:y + crop_h, x:x + crop_w]
            depth = depth[:, y:y + crop_h, x:x + crop_w]
            if np.random.rand() < 0.5:
                rgb, depth = rgb.flip(-1), depth.flip(-1)
            brightness = np.random.uniform(0.8, 1.2)
            gamma = np.random.uniform(0.9, 1.1)
            rgb = (rgb * brightness).clamp(0, 1) ** gamma
        elif self.name == "kitti":
            crop_h, crop_w = 352, 1216
            y, x = height - crop_h, (width - crop_w) // 2
            rgb = rgb[:, y:y + crop_h, x:x + crop_w]
            depth = depth[:, y:y + crop_h, x:x + crop_w]
        return rgb, depth


def scene_key(item, dataset):
    """Return a scene/drive key so adjacent frames do not cross splits."""
    rgb_path = item[0].replace("\\", "/")
    parts = rgb_path.split("/")
    if dataset == "kitti":
        for part in parts:
            if re.match(r"\d{4}_\d{2}_\d{2}_drive_\d{4}_sync$", part):
                return part
    return "/".join(parts[:-1])


def split_train_items(items, dataset, split_seed, manifest_path):
    scenes = sorted({scene_key(item, dataset) for item in items})
    manifest_path = Path(manifest_path)
    held_out = None
    if manifest_path.exists():
        with manifest_path.open() as handle:
            saved = json.load(handle)
        held_out = set(saved.get("held_out_scenes", []))
        if not held_out.issubset(set(scenes)):
            raise ValueError(f"split manifest contains scenes absent from {manifest_path}")
    if held_out is None:
        count = max(1, int(math.ceil(len(scenes) * 0.10)))
        rng = np.random.RandomState(split_seed)
        held_out = set(rng.choice(scenes, count, replace=False).tolist())
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w") as handle:
            json.dump({
                "dataset": dataset,
                "split_seed": split_seed,
                "fraction": 0.10,
                "held_out_scenes": sorted(held_out),
            }, handle, indent=2)
    train = [item for item in items if scene_key(item, dataset) not in held_out]
    valid = [item for item in items if scene_key(item, dataset) in held_out]
    if not train or not valid:
        raise ValueError("scene split produced an empty train or validation set")
    return train, valid, sorted(held_out)


def eval_mask(name, ground_truth):
    config = CFG[name]
    valid = (ground_truth > config["min_d"]) & (ground_truth < config["max_d"])
    height, width = ground_truth.shape[-2:]
    crop = torch.zeros_like(valid)
    if name == "nyu":
        crop[..., int(0.094 * height):int(0.981 * height),
             int(0.064 * width):int(0.939 * width)] = True
    else:
        crop[..., int(0.408 * height):int(0.992 * height),
             int(0.036 * width):int(0.964 * width)] = True
    return valid & crop


def metrics(prediction, ground_truth):
    ratio = torch.maximum(prediction / ground_truth, ground_truth / prediction)
    return torch.stack([
        ((prediction - ground_truth).abs() / ground_truth).mean(),
        (prediction - ground_truth).square().mean().sqrt(),
        (prediction.log() - ground_truth.log()).square().mean().sqrt(),
        (ratio < 1.25).float().mean(),
        (ratio < 1.25 ** 2).float().mean(),
        (ratio < 1.25 ** 3).float().mean(),
    ])
