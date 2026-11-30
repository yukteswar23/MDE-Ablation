"""Evaluate one trained run (best.pt) on the NYUv2 test split (654 images, Eigen crop).

Writes into --run_dir:
  eval_test.json       aggregate metrics (depth accuracy, boundary band, low-texture regions), params, MACs
  per_image_test.npz   per-image metrics, used for the paired statistical comparisons (analysis/compare.py)
  EVAL_DONE
and a human-readable RESULTS.md one directory up (the experiment folder).
"""
import os, sys, json, argparse, time
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import build_model, DESCRIPTIONS
from data import CachedNYU, to_device
from metrics import PER_IMAGE_KEYS, per_image_metrics


def count_macs(model, device):
    """MACs for one 240x320 image via torch FlopCounterMode (FLOPs/2), plus an analytic term for grid_sample
    bilinear interpolation (4 MACs per output element) which the counter does not see."""
    from torch.utils.flop_counter import FlopCounterMode
    from models import DySample2x
    extra = [0]
    hooks = [m.register_forward_hook(lambda m, i, o: extra.__setitem__(0, extra[0] + 4 * o.numel()))
             for m in model.modules() if isinstance(m, DySample2x)]
    x = torch.randn(1, 3, 240, 320, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    for h in hooks:
        h.remove()
    return fc.get_total_flops() / 2 + extra[0]


@torch.no_grad()
def run_split(model, loader, device):
    rows = []
    for rgb_u8, gt, _ in loader:
        x, rgb01, gt = to_device(rgb_u8, gt, device)
        rows += per_image_metrics(model(x)["depth"].float(), gt, rgb01)
    arr = {k: np.array([r[k] for r in rows], dtype=np.float64) for k in PER_IMAGE_KEYS}
    return {k: float(np.nanmean(v)) for k, v in arr.items()}, arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["E0", "E0R", "E1", "E1R"])
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt or os.path.join(a.run_dir, "best.pt"), map_location=device, weights_only=False)
    model = build_model(a.exp).to(device)
    model.load_state_dict(ck["model"]); model.eval()

    test = DataLoader(CachedNYU(a.cache_dir, "test"), batch_size=16, num_workers=a.workers)
    res = {"exp": a.exp, "description": DESCRIPTIONS.get(a.exp, ""), "best_epoch": ck.get("epoch"),
           "params": sum(p.numel() for p in model.parameters()), "macs_G": count_macs(model, device) / 1e9,
           "val_at_best": ck.get("val")}
    hist_p = os.path.join(a.run_dir, "history.json")
    if os.path.isfile(hist_p):
        h = json.load(open(hist_p))
        res["epochs_trained"] = len(h)
        res["train_gpu_hours"] = sum(r["epoch_time_s"] for r in h) / 3600
        res["mean_epoch_s"] = float(np.mean([r["train_time_s"] for r in h]))

    t0 = time.time()
    agg, arr = run_split(model, test, device)
    res["test"] = agg
    np.savez(os.path.join(a.run_dir, "per_image_test.npz"), **arr)
    print(f"[{a.exp}] test: " + " ".join(f"{k}={v:.4f}" for k, v in agg.items()), flush=True)

    res["eval_time_s"] = time.time() - t0

    with open(os.path.join(a.run_dir, "eval_test.json"), "w") as f:
        json.dump(res, f, indent=2)
    write_md(res, os.path.join(os.path.dirname(a.run_dir.rstrip("/")), "RESULTS.md"))
    open(os.path.join(a.run_dir, "EVAL_DONE"), "w").write("ok\n")
    print(f"[{a.exp}] wrote eval_test.json and RESULTS.md", flush=True)


def write_md(r, path):
    t = r["test"]
    L = [f"# {r['exp']} — {r['description']}", "",
         f"Seed 0 · best epoch {r.get('best_epoch')} of {r.get('epochs_trained', '?')} · params {r['params']:,} · "
         f"{r['macs_G']:.3f} GMACs @240×320 · training {r.get('train_gpu_hours', float('nan')):.2f} GPU-h", "",
         "## Test (NYUv2, 654 images, Eigen crop)", "",
         "| AbsRel ↓ | RMSE ↓ | RMSElog ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |", "|---|---|---|---|---|---|",
         f"| {t['absrel']:.4f} | {t['rmse']:.4f} | {t['rmse_log']:.4f} | {t['d1']:.4f} | {t['d2']:.4f} | {t['d3']:.4f} |", "",
         "| Bnd AbsRel ↓ | Bnd RMSE ↓ | Grad err ↓ | Bnd grad err ↓ | Low-tex AbsRel ↓ | Low-tex RMSE ↓ | Low-tex grad err ↓ |",
         "|---|---|---|---|---|---|---|",
         f"| {t['bnd_absrel']:.4f} | {t['bnd_rmse']:.4f} | {t['grad_err']:.4f} | {t['bnd_grad_err']:.4f} | "
         f"{t['lt_absrel']:.4f} | {t['lt_rmse']:.4f} | {t['lt_grad_err']:.4f} |", ""]
    L += ["Single seed. Compare experiments with the paired per-image tests in `analysis/compare.py`."]
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
