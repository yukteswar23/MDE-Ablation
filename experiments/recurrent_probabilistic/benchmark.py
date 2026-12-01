"""Measure saved NYU checkpoints on the allocated Plaksha CPU and GPU."""
import argparse
import csv
import json
import os
import platform
import socket
import time
from pathlib import Path

import numpy as np
import torch

from model import RecurrentProbDepth, VARIANTS


OUT_ROOT = Path("/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic")
INPUT_SHAPE = (1, 3, 240, 320)
OBJECTIVES = ("probabilistic_nll", "l1_depth")


def cpu_model_name():
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def summarize(samples):
    values = np.asarray(samples, dtype=np.float64)
    median = float(np.median(values))
    return {
        "mean_ms": float(values.mean()),
        "median_ms": median,
        "p90_ms": float(np.percentile(values, 90)),
        "fps_at_median": 1000.0 / median if median > 0 else None,
    }


@torch.inference_mode()
def benchmark_cpu(model, threads, warmup, runs):
    torch.set_num_threads(threads)
    model = model.cpu().eval()
    inputs = torch.rand(INPUT_SHAPE)
    for _ in range(warmup):
        model(inputs)
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        model(inputs)
        samples.append((time.perf_counter() - start) * 1000.0)
    return summarize(samples)


@torch.inference_mode()
def benchmark_gpu(model, warmup, runs):
    device = torch.device("cuda")
    model = model.to(device).eval()
    device_input = torch.rand(INPUT_SHAPE, device=device)
    host_input = torch.rand(INPUT_SHAPE, pin_memory=True)

    for _ in range(warmup):
        model(device_input)
    torch.cuda.synchronize(device)

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
    for start, end in zip(starts, ends):
        start.record()
        model(device_input)
        end.record()
    torch.cuda.synchronize(device)
    device_only = summarize([start.elapsed_time(end) for start, end in zip(starts, ends)])

    # Include host-to-device input transfer and synchronization for a simple
    # end-to-end batch-1 estimate; paper and device-only runtimes remain a
    # separate comparison because their transfer conventions may differ.
    transfer_samples = []
    for _ in range(runs):
        start = time.perf_counter()
        transferred = host_input.to(device, non_blocking=True)
        model(transferred)
        torch.cuda.synchronize(device)
        transfer_samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "device_only_cuda_event": device_only,
        "host_to_device_plus_model": summarize(transfer_samples),
    }


def gpu_metadata():
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return {
        "name": torch.cuda.get_device_name(0),
        "total_memory_bytes_visible_to_process": int(props.total_memory),
        "compute_capability": f"{props.major}.{props.minor}",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_job_gpus": os.environ.get("SLURM_JOB_GPUS"),
        "slurm_gres": os.environ.get("SLURM_JOB_GRES"),
    }


def optional_macs(model):
    example = torch.rand(INPUT_SHAPE)
    try:
        from thop import profile
        macs, _ = profile(model.cpu().eval(), inputs=(example,), verbose=False)
        return {"macs": float(macs), "tool": "thop"}
    except Exception:
        return {"macs": None, "tool": None}


def unique_output_dir():
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    host = "".join(c if c.isalnum() or c in "-_" else "_" for c in socket.gethostname())
    parent = OUT_ROOT / "benchmarks"
    parent.mkdir(parents=True, exist_ok=True)
    candidate = parent / f"{stamp}_{host}"
    suffix = 1
    while candidate.exists():
        candidate = parent / f"{stamp}_{host}_{suffix}"
        suffix += 1
    candidate.mkdir()
    return candidate


def save_runtime_plot(records, output_dir, cpu_threads):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; timing JSON/CSV are still saved", flush=True)
        return

    variants = [name for name in VARIANTS if any(r["variant"] == name for r in records)]
    colors = {"control": "#2878B5", "recurrent": "#D95319"}
    panels = 2 if any(record["gpu"] for record in records) else 1
    fig, axes = plt.subplots(1, panels, figsize=(6 * panels, 4.5), squeeze=False)
    cpu_axis = axes[0, 0]
    positions = np.arange(len(variants))
    width = 0.75 / max(len(cpu_threads), 1)
    for index, threads in enumerate(cpu_threads):
        means, stds = [], []
        for variant in variants:
            values = [r["cpu"][str(threads)]["median_ms"] for r in records if r["variant"] == variant]
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values)))
        offset = (index - (len(cpu_threads) - 1) / 2) * width
        cpu_axis.bar(
            positions + offset, means, width, yerr=stds, capsize=3,
            color=[colors[v] for v in variants], alpha=0.5 + 0.45 * (index + 1) / len(cpu_threads),
            label=f"{threads} thread(s)",
        )
    cpu_axis.set_xticks(positions, variants)
    cpu_axis.set_ylabel("Median latency (ms)")
    cpu_axis.set_title("CPU batch-1 inference")
    cpu_axis.grid(axis="y", alpha=0.25)
    cpu_axis.set_axisbelow(True)
    cpu_axis.legend()

    if panels == 2:
        gpu_axis = axes[0, 1]
        gpu_measures = (
            ("device_only_cuda_event", "GPU model only"),
            ("host_to_device_plus_model", "Host→GPU + model"),
        )
        width = 0.75 / len(gpu_measures)
        for index, (measure, label) in enumerate(gpu_measures):
            means, stds = [], []
            for variant in variants:
                values = [
                    r["gpu"][measure]["median_ms"] for r in records
                    if r["variant"] == variant and r["gpu"] and r["gpu"].get(measure)
                ]
                means.append(float(np.mean(values)) if values else 0.0)
                stds.append(float(np.std(values)) if values else 0.0)
            offset = (index - (len(gpu_measures) - 1) / 2) * width
            gpu_axis.bar(
                positions + offset, means, width, yerr=stds, capsize=3,
                color=[colors[v] for v in variants], alpha=0.55 + 0.4 * index,
                label=label,
            )
        gpu_axis.set_xticks(positions, variants)
        gpu_axis.set_ylabel("Median latency (ms)")
        gpu_axis.set_title("GPU batch-1 inference")
        gpu_axis.grid(axis="y", alpha=0.25)
        gpu_axis.set_axisbelow(True)
        gpu_axis.legend()

    fig.suptitle("Runtime by model (error bars: seed-to-seed standard deviation)")
    fig.tight_layout()
    fig.savefig(output_dir / "latency_by_variant.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", choices=OBJECTIVES, default="probabilistic_nll")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--cpu-threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=150)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0 or any(t < 1 for t in args.cpu_threads):
        raise ValueError("runs and CPU threads must be positive; warmup cannot be negative")
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False

    if not args.cpu_only and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device is visible. Submit this script with a GPU allocation or use --cpu-only.")

    records = []
    for variant in VARIANTS:
        for seed in args.seeds:
            run_stem = variant if args.objective == "probabilistic_nll" else f"{args.objective}_{variant}"
            run_name = f"{run_stem}_seed{seed}"
            run_dir = OUT_ROOT / run_name
            checkpoint = run_dir / "best.pt"
            run_json = run_dir / f"{run_name}.json"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
            if not run_json.is_file():
                raise FileNotFoundError(f"missing completed-run record: {run_json}")

            model = RecurrentProbDepth(variant=variant).eval()
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            run_metrics = json.loads(run_json.read_text())
            record = {
                "run_name": run_name,
                "variant": variant,
                "seed": seed,
                "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
                "test_metrics": run_metrics.get("final_test", {}),
                "objective": run_metrics.get("objective", args.objective),
                "loss_used_for_training": (
                    "L1 absolute error in metric depth"
                    if args.objective == "l1_depth"
                    else "Gaussian NLL in log-depth space"
                ),
                "test_log_depth_nll": run_metrics.get("final_test", {}).get("log_depth_nll"),
                "cpu": {},
                "gpu": None,
            }
            for threads in args.cpu_threads:
                record["cpu"][str(threads)] = benchmark_cpu(model, threads, args.warmup, args.runs)
            if not args.cpu_only:
                record["gpu"] = benchmark_gpu(model, args.warmup, args.runs)
            record["complexity"] = optional_macs(model)
            records.append(record)
            print(
                f"{run_name}: CPU " + ", ".join(
                    f"{threads}T={record['cpu'][str(threads)]['median_ms']:.2f}ms"
                    for threads in args.cpu_threads
                ) + (f", GPU={record['gpu']['device_only_cuda_event']['median_ms']:.2f}ms" if record["gpu"] else ""),
                flush=True,
            )

    metadata = {
        "objective": args.objective,
        "host": socket.gethostname(),
        "cpu": cpu_model_name(),
        "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "gpu": gpu_metadata(),
        "input_shape": list(INPUT_SHAPE),
        "batch_size": 1,
        "precision": "float32",
        "warmup": args.warmup,
        "measured_runs": args.runs,
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
    }
    output_dir = unique_output_dir()
    result = {"metadata": metadata, "models": records}
    (output_dir / "benchmark.json").write_text(json.dumps(result, indent=2))

    fields = ["run_name", "variant", "seed", "params_M", "test_AbsRel", "test_RMSE", "test_d1", "test_log_depth_nll"]
    for thread in args.cpu_threads:
        fields.extend([f"cpu_{thread}T_median_ms", f"cpu_{thread}T_p90_ms"])
    fields.extend(["gpu_name", "gpu_median_ms", "gpu_p90_ms", "gpu_transfer_median_ms", "macs"])
    with (output_dir / "benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            row = {
                "run_name": rec["run_name"], "variant": rec["variant"], "seed": rec["seed"],
                "params_M": rec["params_M"],
                "test_AbsRel": rec["test_metrics"].get("AbsRel"),
                "test_RMSE": rec["test_metrics"].get("RMSE"),
                "test_d1": rec["test_metrics"].get("d1"),
                "test_log_depth_nll": rec["test_log_depth_nll"],
                "gpu_name": (metadata["gpu"] or {}).get("name"),
                "gpu_median_ms": (rec["gpu"] or {}).get("device_only_cuda_event", {}).get("median_ms"),
                "gpu_p90_ms": (rec["gpu"] or {}).get("device_only_cuda_event", {}).get("p90_ms"),
                "gpu_transfer_median_ms": (rec["gpu"] or {}).get("host_to_device_plus_model", {}).get("median_ms"),
                "macs": rec["complexity"].get("macs"),
            }
            for thread in args.cpu_threads:
                row[f"cpu_{thread}T_median_ms"] = rec["cpu"][str(thread)]["median_ms"]
                row[f"cpu_{thread}T_p90_ms"] = rec["cpu"][str(thread)]["p90_ms"]
            writer.writerow(row)

    save_runtime_plot(records, output_dir, args.cpu_threads)

    lines = [
        f"# Plaksha runtime benchmark — {metadata['host']}",
        "",
        f"- CPU: {metadata['cpu']}",
        f"- GPU: {(metadata['gpu'] or {}).get('name', 'not measured')}",
        f"- Visible GPU memory: {((metadata['gpu'] or {}).get('total_memory_bytes_visible_to_process', 0) / 1e9):.1f} GB" if metadata["gpu"] else "- GPU memory: not measured",
        f"- Input: 1×3×{INPUT_SHAPE[2]}×{INPUT_SHAPE[3]}, FP32; model forward only unless labeled H2D+model",
        f"- Warmup / timed runs: {args.warmup} / {args.runs}",
        "",
        "| run | params (M) | AbsRel | RMSE (m) | δ1 | test log-depth NLL | " + " | ".join(f"CPU {t}T median (ms)" for t in args.cpu_threads) + " | GPU model-only median (ms) | GPU H2D+model median (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | " + " | ".join("---:" for _ in args.cpu_threads) + " | ---: | ---: |",
    ]
    for rec in records:
        metrics = rec["test_metrics"]
        cpu_values = " | ".join(f"{rec['cpu'][str(t)]['median_ms']:.2f}" for t in args.cpu_threads)
        gpu_values = rec["gpu"] or {}
        model_ms = gpu_values.get("device_only_cuda_event", {}).get("median_ms")
        transfer_ms = gpu_values.get("host_to_device_plus_model", {}).get("median_ms")
        lines.append(
            f"| {rec['run_name']} | {rec['params_M']:.3f} | {metrics.get('AbsRel', float('nan')):.4f} | "
            f"{metrics.get('RMSE', float('nan')):.4f} | {metrics.get('d1', float('nan')):.4f} | "
            f"{rec['test_log_depth_nll'] if rec['test_log_depth_nll'] is not None else '—'} | {cpu_values} | "
            f"{model_ms:.2f}" if model_ms is not None else
            f"| {rec['run_name']} | {rec['params_M']:.3f} | {metrics.get('AbsRel', float('nan')):.4f} | "
            f"{metrics.get('RMSE', float('nan')):.4f} | {metrics.get('d1', float('nan')):.4f} | "
            f"{rec['test_log_depth_nll'] if rec['test_log_depth_nll'] is not None else '—'} | {cpu_values} | —"
        )
        # Append the transfer column, preserving an em dash for CPU-only jobs.
        lines[-1] += f" | {transfer_ms:.2f}" if transfer_ms is not None else " | —"
    (output_dir / "benchmark.md").write_text("\n".join(lines) + "\n")
    print(f"benchmark artifacts: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
