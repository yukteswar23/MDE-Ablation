"""Trainer for the 2x2 ablation (E0, E0R, E1, E1R).

Protocol (identical for every experiment): trained from scratch, AdamW(lr=1e-3, wd=1e-2), cosine schedule over a
300-epoch cap (eta_min 1e-6), batch 16, 224x304 random crop + h-flip, AMP, grad-clip 5, early stopping when val
AbsRel has not improved by >1e-4 for 20 epochs. The checkpoint with the best validation AbsRel is kept (best.pt).
Validation = scene-held-out 10% of the sync training list (split_seed=0).
Auto-resumes from <out_dir>/last.pt; exits with code 3 when --time_budget_h is about to run out (resumable).
"""
import os, sys, json, time, random, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import build_model, EXPERIMENTS
from data import CachedNYU, worker_init, to_device
from metrics import silog_l1_loss, eigen_mask, valid_mask, eval_boundary_band


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def compute_loss(out, gt):
    loss = silog_l1_loss(out["log_depth"], gt)
    return loss, {"depth": float(loss.detach())}


@torch.no_grad()
def fast_val(model, loader, device):
    """Vectorised per-image AbsRel / RMSE / d1 / boundary AbsRel on the validation split, averaged over images."""
    model.eval()
    acc = {"absrel": 0.0, "rmse": 0.0, "d1": 0.0, "bnd_absrel": 0.0}
    n = nb = 0
    for rgb_u8, gt, _ in loader:
        x, _, gt = to_device(rgb_u8, gt, device)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            pred = model(x)["depth"].float()
        v = (eigen_mask(gt.shape, device) & valid_mask(gt)).float()
        cnt = v.sum((1, 2, 3))
        ok = cnt > 0
        g = gt.clamp(min=1e-3)
        ar = ((pred - g).abs() / g * v).sum((1, 2, 3)) / cnt.clamp(min=1)
        rm = torch.sqrt(((pred - g) ** 2 * v).sum((1, 2, 3)) / cnt.clamp(min=1))
        d1 = ((torch.maximum(pred / g, g / pred) < 1.25).float() * v).sum((1, 2, 3)) / cnt.clamp(min=1)
        bv = v * eval_boundary_band(gt).float()
        bc = bv.sum((1, 2, 3))
        bok = bc > 10
        bar = ((pred - g).abs() / g * bv).sum((1, 2, 3)) / bc.clamp(min=1)
        acc["absrel"] += float(ar[ok].sum()); acc["rmse"] += float(rm[ok].sum()); acc["d1"] += float(d1[ok].sum())
        acc["bnd_absrel"] += float(bar[bok].sum())
        n += int(ok.sum()); nb += int(bok.sum())
    return {"absrel": acc["absrel"] / n, "rmse": acc["rmse"] / n, "d1": acc["d1"] / n, "bnd_absrel": acc["bnd_absrel"] / max(nb, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPERIMENTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--min_delta", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_steps", type=int, default=0, help="benchmark mode: stop each epoch after N steps")
    ap.add_argument("--time_budget_h", type=float, default=0, help="exit cleanly (resumable) before this many hours")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    set_seed(args.seed)
    t_start = time.time()

    train_ds = CachedNYU(args.cache_dir, "train")
    val_ds = CachedNYU(args.cache_dir, "val")
    g = torch.Generator(); g.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=True, drop_last=True, worker_init_fn=worker_init, generator=g,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=args.workers, pin_memory=True)

    model = build_model(args.exp).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    last_p, best_p = os.path.join(args.out_dir, "last.pt"), os.path.join(args.out_dir, "best.pt")
    hist_p = os.path.join(args.out_dir, "history.json")
    start_epoch, best, history, no_imp = 1, float("inf"), [], 0
    if os.path.isfile(last_p):
        ck = torch.load(last_p, map_location=device, weights_only=False)
        if ck.get("stopped"):
            print(f"[{args.exp} s{args.seed}] already finished", flush=True); return
        no_imp = ck.get("no_imp", 0)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        random.setstate(ck["rng_py"]); np.random.set_state(ck["rng_np"]); torch.set_rng_state(ck["rng_torch"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        g.manual_seed(args.seed + 1000 * start_epoch)
        print(f"[{args.exp} s{args.seed}] resumed at epoch {start_epoch} (best val AbsRel {best:.4f})", flush=True)
    else:
        print(f"[{args.exp} s{args.seed}] from scratch | params {params:,} | train {len(train_ds)} val {len(val_ds)}", flush=True)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "params": params, "arch": EXPERIMENTS[args.exp]}, f, indent=2)

    def save_last(epoch, stopped=False):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "history": history, "no_imp": no_imp,
                    "stopped": stopped,
                    "rng_py": random.getstate(), "rng_np": np.random.get_state(), "rng_torch": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None}, last_p)

    epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        sums, nsteps = {}, 0
        for step, (rgb_u8, gt, _) in enumerate(train_loader):
            if args.max_steps and step >= args.max_steps:
                break
            x, _, gt = to_device(rgb_u8, gt, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                out = model(x)
            loss, logs = compute_loss(out, gt)
            if not torch.isfinite(loss):
                print(f"non-finite loss at epoch {epoch} step {step}: {logs}", flush=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + v
            sums["total"] = sums.get("total", 0.0) + float(loss)
            nsteps += 1
        sched.step()
        t_train = time.time() - t0
        vm = fast_val(model, val_loader, device)
        t_ep = time.time() - t0
        rec = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_time_s": t_train, "epoch_time_s": t_ep,
               "loss": {k: v / max(nsteps, 1) for k, v in sums.items()}, "val": vm}
        history.append(rec)
        tag = ""
        if vm["absrel"] < best - args.min_delta:
            best = vm["absrel"]; no_imp = 0
            torch.save({"exp": args.exp, "seed": args.seed, "epoch": epoch, "params": params,
                        "model": model.state_dict(), "val": vm}, best_p)
            tag = " [BEST]"
        else:
            no_imp += 1
            tag = f" [no-improve {no_imp}/{args.patience}]"
        stop = no_imp >= args.patience
        save_last(epoch, stopped=stop)
        with open(hist_p, "w") as f:
            json.dump(history, f, indent=1)
        ls = " ".join(f"{k}={v:.4f}" for k, v in rec["loss"].items())
        print(f"[{args.exp} s{args.seed}] ep {epoch:03d}/{args.epochs} {t_train:.0f}s+{t_ep - t_train:.0f}s lr={rec['lr']:.2e} | {ls} | "
              f"val AbsRel {vm['absrel']:.4f} Bnd {vm['bnd_absrel']:.4f} RMSE {vm['rmse']:.4f} d1 {vm['d1']:.4f}{tag}", flush=True)
        if stop:
            print(f"[{args.exp} s{args.seed}] early stop at epoch {epoch}", flush=True)
            break
        if args.time_budget_h and (time.time() - t_start) + 1.5 * t_ep > args.time_budget_h * 3600 and epoch < args.epochs:
            print(f"[{args.exp} s{args.seed}] time budget reached after epoch {epoch}; resumable from last.pt", flush=True)
            sys.exit(3)

    save_last(epoch, stopped=True)
    open(os.path.join(args.out_dir, "TRAINING_DONE"), "w").write(f"best val AbsRel {best:.5f}\n")
    print(f"[{args.exp} s{args.seed}] done. best val AbsRel {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
