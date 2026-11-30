"""Qualitative figure: RGB, ground truth and the four models' predictions + absolute-relative-error maps for a
few test images. Writes results/figures/qualitative.png. Needs the NYUv2 cache (see src/prepare_cache.py).

    python analysis/qualitative.py --cache_dir /scratch/$USER/nyuv2_cache [--ids 12 97 215 330 471 600]
"""
import os, argparse
import numpy as np
import torch
from common import ORDER, NAME, FIG_DIR, run_dir, setup_mpl
from models import build_model
from data import CachedNYU, to_device
from metrics import valid_mask, eigen_mask

plt = setup_mpl()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--ids", type=int, nargs="+", default=[12, 97, 215, 330, 471, 600])
    a = ap.parse_args()
    ds = CachedNYU(a.cache_dir, "test")
    models = {}
    for e in ORDER:
        m = build_model(e).eval()
        m.load_state_dict(torch.load(os.path.join(run_dir(e), "best.pt"), map_location="cpu", weights_only=False)["model"])
        models[e] = m
    n, cols = len(a.ids), 2 + 2 * len(ORDER)
    fig, axs = plt.subplots(n, cols, figsize=(1.9 * cols, 1.55 * n))
    for i, idx in enumerate(a.ids):
        rgb_u8, gt, _ = ds[idx]
        x, rgb01, gt = to_device(rgb_u8[None], gt[None], torch.device("cpu"))
        m = (valid_mask(gt) & eigen_mask(gt.shape, gt.device))[0, 0].numpy()
        g = gt[0, 0].numpy()
        vmin, vmax = np.percentile(g[m], 2), np.percentile(g[m], 98)
        panels = [("RGB", rgb01[0].permute(1, 2, 0).numpy(), None), ("Ground truth", np.where(m, g, np.nan), "depth")]
        with torch.no_grad():
            for e in ORDER:
                p = models[e](x)["depth"][0, 0].numpy()
                ar = np.abs(p - g) / np.maximum(g, 1e-3)
                panels.append((NAME[e], p, "depth"))
                panels.append((f"{NAME[e]}\nAbsRel {ar[m].mean():.3f}", np.where(m, ar, np.nan), "err"))
        for j, (title, im, kind) in enumerate(panels):
            ax = axs[i, j]
            if kind == "depth":
                ax.imshow(im, cmap="viridis_r", vmin=vmin, vmax=vmax)
            elif kind == "err":
                ax.imshow(im, cmap="magma", vmin=0, vmax=0.4)
            else:
                ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0 or kind == "err":
                ax.set_title(title if (i == 0 or kind != "err") else title.split("\n")[1], fontsize=7, fontweight="normal")
    fig.suptitle("Test predictions. Depth: viridis (near = yellow); error: |pred − gt| / gt, magma, 0–0.4", y=0.93)
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "qualitative.png")); plt.close(fig)
    print("wrote results/figures/qualitative.png")


if __name__ == "__main__":
    main()
