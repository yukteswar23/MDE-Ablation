"""Train one recurrent probabilistic NYU variant and save isolated artifacts."""
import argparse
import copy
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "code"))

from depth import CFG, DepthList, eval_mask, metrics, split_train_items  # noqa: E402
from model import RecurrentProbDepth, VARIANTS  # noqa: E402


OUT_ROOT = Path("/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic")
METRIC_NAMES = ["AbsRel", "RMSE", "RMSElog", "d1", "d2", "d3"]
OBJECTIVES = ("probabilistic_nll", "l1_depth")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, batch_size, shuffle, workers, device, seed):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=workers > 0,
    )


def probabilistic_loss(mu, log_var, ground_truth, valid):
    if not valid.any():
        return mu.sum() * 0.0
    target = ground_truth.clamp_min(1e-3).log()
    variance = log_var.clamp(-6.0, 4.0)
    residual = mu - target
    return (0.5 * variance.neg().exp() * residual.square() + 0.5 * variance)[valid].mean()


def depth_l1_loss(depth, ground_truth, valid):
    """FastDepth-style metric-depth L1 objective over valid NYU pixels."""
    if not valid.any():
        return depth.sum() * 0.0
    return F.l1_loss(depth[valid], ground_truth[valid])


@torch.no_grad()
def evaluate(model, loader, device, compute_uncertainty=True):
    model.eval()
    metric_total = torch.zeros(len(METRIC_NAMES))
    mae_total = nll_total = coverage_total = sigma_total = 0.0
    image_count = 0
    for rgb, target in loader:
        rgb = rgb.to(device, non_blocking=True)
        depth, mu, log_var = model(rgb)
        depth, mu, log_var = depth.float(), mu.float(), log_var.float()
        if depth.shape[-2:] != target.shape[-2:]:
            size = target.shape[-2:]
            depth = F.interpolate(depth, size=size, mode="bilinear", align_corners=False)
            mu = depth.clamp_min(1e-3).log()
            log_var = F.interpolate(log_var, size=size, mode="bilinear", align_corners=False)
        for prediction, mean, variance, truth in zip(depth.cpu(), mu.cpu(), log_var.cpu(), target):
            mask = eval_mask("nyu", truth)
            if not mask.any():
                continue
            metric_total += metrics(prediction[mask], truth[mask])
            mae_total += float((prediction[mask] - truth[mask]).abs().mean())
            if compute_uncertainty:
                residual = mean[mask] - truth.clamp_min(1e-3).log()[mask]
                variance = variance[mask]
                sigma = variance.exp().sqrt()
                nll = 0.5 * variance.neg().exp() * residual.square() + 0.5 * variance
                nll_total += float(nll.mean())
                coverage_total += float((residual.abs() <= 1.96 * sigma).float().mean())
                sigma_total += float(sigma.mean())
            image_count += 1
    count = max(image_count, 1)
    result = dict(zip(METRIC_NAMES, (metric_total / count).tolist()))
    result.update({
        "MAE": mae_total / count,
        "log_depth_nll": nll_total / count if compute_uncertainty else None,
        "coverage95": coverage_total / count if compute_uncertainty else None,
        "mean_sigma_log": sigma_total / count if compute_uncertainty else None,
    })
    return result


@torch.no_grad()
def benchmark(model, input_shape, threads, warmup, runs):
    torch.set_num_threads(threads)
    model = model.cpu().eval()
    inputs = torch.rand(*input_shape)
    for _ in range(warmup):
        model(inputs)
    values = []
    for _ in range(runs):
        start = time.perf_counter()
        model(inputs)
        values.append((time.perf_counter() - start) * 1000.0)
    return {"mean_ms": float(np.mean(values)), "median_ms": float(np.median(values))}


def write_run_files(stem, payload):
    json_path = stem.with_suffix(".json")
    json_path.write_text(json.dumps(payload, indent=2))
    records = [{"row_type": "epoch", **row} for row in payload["history"]]
    records.append({"row_type": "final_test", **payload["final_test"]})
    columns = sorted({key for row in records for key in row})
    with stem.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def cpu_model_name():
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def run(args):
    seed_everything(args.seed)
    if args.objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("epochs and batch size must be positive; workers cannot be negative")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    default_stem = args.variant if args.objective == "probabilistic_nll" else args.objective + "_" + args.variant
    run_name = args.run_name or f"{default_stem}_seed{args.seed}"
    run_dir = OUT_ROOT / run_name
    if run_dir.exists():
        raise FileExistsError(
            f"refusing to overwrite existing run output {run_dir}; choose a new --run-name"
        )
    run_dir.mkdir(parents=True)

    data_root = Path(args.data_root)
    train_list = Path(args.train_list) if args.train_list else data_root / "train.txt"
    test_list = Path(args.test_list) if args.test_list else data_root / "test.txt"
    manifest_name = (
        "train_val_split_seed0.json"
        if args.objective == "probabilistic_nll"
        else f"train_val_split_{args.objective}_seed0.json"
    )
    manifest = OUT_ROOT / manifest_name
    all_train = DepthList(str(data_root), str(train_list), "nyu", True)
    train_items, valid_items, held_out = split_train_items(
        all_train.items, "nyu", 0, str(manifest)
    )
    train_set = copy.copy(all_train)
    train_set.items = train_items
    valid_set = copy.copy(all_train)
    valid_set.items = valid_items
    valid_set.train = False
    test_set = DepthList(str(data_root), str(test_list), "nyu", False)

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    train_loader = make_loader(train_set, args.batch_size, True, args.workers, device, args.seed)
    valid_loader = make_loader(valid_set, args.eval_batch_size, False, args.workers, device, args.seed + 1)
    test_loader = make_loader(test_set, args.eval_batch_size, False, args.workers, device, args.seed + 2)

    cfg = CFG["nyu"]
    model = RecurrentProbDepth(
        variant=args.variant, max_depth=cfg["max_d"], min_depth=cfg["min_d"]
    ).to(device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.1
    )
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    checkpoint = run_dir / "best.pt"
    history = []
    best_absrel = float("inf")
    best_epoch = None

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        started = time.time()
        for rgb, target in train_loader:
            rgb = rgb.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            valid = (target > cfg["min_d"]) & (target < cfg["max_d"])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                depth, mu, log_var = model(rgb)
            if args.objective == "l1_depth":
                loss = depth_l1_loss(depth.float(), target, valid)
            else:
                loss = probabilistic_loss(mu.float(), log_var.float(), target, valid)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if not amp_enabled or scaler.get_scale() >= scale_before:
                scheduler.step()
            total_loss += float(loss.item())

        validation = evaluate(
            model, valid_loader, device,
            compute_uncertainty=args.objective == "probabilistic_nll",
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": total_loss / max(len(train_loader), 1),
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
            **validation,
        }
        history.append(row)
        coverage_text = (
            f"coverage95 {row['coverage95']:.3f}"
            if row["coverage95"] is not None else "coverage95 n/a"
        )
        print(
            f"{args.variant} [{args.objective}] ep {epoch + 1}/{args.epochs} "
            f"train {row['train_loss']:.4f} val AbsRel {row['AbsRel']:.4f} "
            f"{coverage_text}", flush=True,
        )
        if row["AbsRel"] < best_absrel:
            best_absrel = row["AbsRel"]
            best_epoch = epoch + 1
            torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    final_test = evaluate(
        model, test_loader, device,
        compute_uncertainty=args.objective == "probabilistic_nll",
    )
    input_shape = (1, 3, *cfg["resize"])
    cpu_model = model.cpu().eval()
    latency = {
        str(threads): benchmark(cpu_model, input_shape, threads, args.latency_warmup, args.latency_runs)
        for threads in (1, 4)
    }
    payload = {
        "run_name": run_name,
        "variant": args.variant,
        "objective": args.objective,
        "dataset": "nyu",
        "held_out_scenes": held_out,
        "best_epoch": best_epoch,
        "history": history,
        "final_test": final_test,
        "parameters": parameter_count,
        "params_M": parameter_count / 1e6,
        "steps": model.steps,
        "cpu_latency_ms": latency,
        "cpu_model": cpu_model_name(),
        "config": {
            "seed": args.seed,
            "split_seed": 0,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "optimizer": "AdamW",
            "weight_decay": 1e-2,
            "scheduler": "OneCycleLR",
            "eval_protocol": "native",
            "flip_tta": False,
            "steps": model.steps,
            "input_size": list(cfg["resize"]),
        },
    }
    write_run_files(run_dir / run_name, payload)
    print(f"final test: {final_test}", flush=True)
    print(f"saved checkpoint and logs under {run_dir}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--objective", choices=OBJECTIVES, default="probabilistic_nll")
    parser.add_argument("--data-root", default="/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/nyu")
    parser.add_argument("--train-list", default="")
    parser.add_argument("--test-list", default="")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latency-warmup", type=int, default=20)
    parser.add_argument("--latency-runs", type=int, default=100)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
