"""Aggregate completed recurrent probabilistic runs from their fixed scratch root."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import time

import numpy as np


OUT_ROOT = Path("/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic")
METRICS = ("AbsRel", "RMSE", "RMSElog", "d1", "d2", "d3", "MAE", "log_depth_nll", "coverage95", "mean_sigma_log")
PAPER_METHODS = (
    {"name": "Eigen et al. (2014)", "input": "228×304", "params_M": None, "macs": 2.06, "RMSE": 0.907, "d1": 0.611, "cpu": 307, "gpu": 23, "objective": "Scale-invariant log-depth error"},
    {"name": "Eigen et al. (2015), AlexNet", "input": "228×304", "params_M": None, "macs": 8.39, "RMSE": 0.753, "d1": 0.697, "cpu": 1391, "gpu": 96, "objective": "Scale-invariant log-depth + gradient loss"},
    {"name": "Eigen et al. (2015), VGG", "input": "228×304", "params_M": None, "macs": 23.4, "RMSE": 0.641, "d1": 0.769, "cpu": 2797, "gpu": 195, "objective": "Scale-invariant log-depth + gradient loss"},
    {"name": "Laina et al. (2016), UpConv", "input": "228×304", "params_M": None, "macs": 22.9, "RMSE": 0.604, "d1": 0.789, "cpu": 2384, "gpu": 237, "objective": "Reverse Huber (berHu)"},
    {"name": "Laina et al. (2016), UpProj", "input": "228×304", "params_M": None, "macs": 42.7, "RMSE": 0.573, "d1": 0.811, "cpu": 3928, "gpu": 319, "objective": "Reverse Huber (berHu)"},
    {"name": "Xian et al. (2018)", "input": "384×384", "params_M": None, "macs": 61.8, "RMSE": 0.660, "d1": 0.781, "cpu": 4429, "gpu": 283, "objective": "Pairwise ranking for relative-depth learning; NYU objective not stated in FastDepth Table I"},
    {"name": "FastDepth", "input": "224×224", "params_M": 1.34, "macs": 0.37, "RMSE": 0.604, "d1": 0.771, "cpu": 37, "gpu": 5.6, "objective": "Metric-depth L1 (MAE)"},
)
def load_runs(objective="probabilistic_nll"):
    runs = []
    available_objectives = set()
    for path in sorted(OUT_ROOT.glob("*/*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        record_objective = record.get("objective", "probabilistic_nll")
        if record.get("final_test") and record.get("history"):
            available_objectives.add(record_objective)
        if record.get("final_test") and record.get("history") and record_objective == objective:
            runs.append(record)
    if not runs:
        available = ", ".join(sorted(available_objectives)) or "none"
        hint = (
            " Run the report with --objective probabilistic_nll to compare the existing NLL runs."
            if "probabilistic_nll" in available_objectives
            else " Complete training runs for this objective before generating its report."
        )
        raise FileNotFoundError(
            f"no completed {objective} run JSON files under {OUT_ROOT}. "
            f"Completed objectives found: {available}.{hint}"
        )
    return runs


def load_benchmarks(objective="probabilistic_nll"):
    """Load the newest batch-1 benchmark per host/GPU, if one has been run."""
    newest = {}
    for path in OUT_ROOT.glob("benchmarks/*/benchmark.json"):
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        metadata = payload.get("metadata", {})
        if metadata.get("objective", "probabilistic_nll") != objective:
            continue
        gpu_name = (metadata.get("gpu") or {}).get("name", "CPU-only")
        key = (metadata.get("host", "unknown"), gpu_name)
        if key not in newest or path.parent.name > newest[key][0].parent.name:
            newest[key] = (path, payload)
    return list(newest.values())


def mean_std(values, digits=3):
    values = np.asarray([value for value in values if value is not None], dtype=float)
    return "—" if not values.size else f"{values.mean():.{digits}f} ± {values.std(ddof=0):.{digits}f}"


def numeric_mean_std(values):
    values = np.asarray([value for value in values if value is not None], dtype=float)
    if not values.size:
        return None, None
    return float(values.mean()), float(values.std(ddof=0))


def save_plots(runs, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped = defaultdict(list)
    for run in runs:
        grouped[run["variant"]].append(run)
    variants = [name for name in ("control", "recurrent") if name in grouped]
    colors = {"control": "#2878B5", "recurrent": "#D95319"}

    # Mean validation curve over seeds, with one standard-deviation band.
    fig, axis = plt.subplots(figsize=(8, 5))
    for variant in variants:
        by_epoch = defaultdict(list)
        for run in grouped[variant]:
            for row in run.get("history", []):
                if row.get("AbsRel") is not None:
                    by_epoch[row["epoch"]].append(row["AbsRel"])
        epochs = sorted(by_epoch)
        means = np.asarray([np.mean(by_epoch[e]) for e in epochs])
        stds = np.asarray([np.std(by_epoch[e]) for e in epochs])
        axis.plot(epochs, means, marker="o", markersize=3, label=variant, color=colors[variant])
        axis.fill_between(epochs, means - stds, means + stds, alpha=0.18, color=colors[variant])
    axis.set(xlabel="Epoch", ylabel="Validation AbsRel", title="Validation convergence across seeds")
    axis.grid(alpha=0.25)
    axis.legend(title="Variant")
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_validation_absrel.png", dpi=180)
    plt.close(fig)

    # Separate panels keep metrics with different scales readable.
    metric_names = ("AbsRel", "RMSE", "RMSElog", "d1", "d2", "d3")
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for axis, metric in zip(axes.flat, metric_names):
        means, stds = [], []
        for variant in variants:
            values = [r.get("final_test", {}).get(metric) for r in grouped[variant]]
            values = np.asarray([v for v in values if v is not None], dtype=float)
            means.append(float(values.mean()) if values.size else 0.0)
            stds.append(float(values.std()) if values.size else 0.0)
        positions = np.arange(len(variants))
        axis.bar(positions, means, yerr=stds, capsize=4, color=[colors[v] for v in variants])
        axis.set_xticks(positions, variants)
        axis.set_title(metric)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    fig.suptitle("Test metrics across seeds (bars: mean; error bars: standard deviation)")
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_test_metrics.png", dpi=180)
    plt.close(fig)

    # Show empirical 95% interval coverage beside its nominal target.
    fig, axis = plt.subplots(figsize=(6, 4.5))
    means, stds = [], []
    for variant in variants:
        values = np.asarray([
            r.get("final_test", {}).get("coverage95")
            for r in grouped[variant]
            if r.get("final_test", {}).get("coverage95") is not None
        ], dtype=float)
        means.append(float(values.mean()) if values.size else 0.0)
        stds.append(float(values.std()) if values.size else 0.0)
    if any(r.get("final_test", {}).get("coverage95") is not None for r in runs):
        positions = np.arange(len(variants))
        axis.bar(positions, means, yerr=stds, capsize=4, color=[colors[v] for v in variants])
        axis.axhline(0.95, color="#555555", linestyle="--", label="Nominal 95%")
        axis.set_xticks(positions, variants)
        axis.set_ylim(0, 1.05)
        axis.set(ylabel="Empirical coverage", title="Uncertainty interval coverage")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "comparison_uncertainty_coverage.png", dpi=180)
    plt.close(fig)

    # Historical FastDepth Table I values are shown as context, not a matched
    # benchmark: their input resolutions and protocol differ from this project.
    paper_rows = [
        ("Eigen '14", 0.907, 0.611),
        ("Eigen '15 AlexNet", 0.753, 0.697),
        ("Eigen '15 VGG", 0.641, 0.769),
        ("Laina UpConv", 0.604, 0.789),
        ("Laina UpProj", 0.573, 0.811),
        ("Xian '18", 0.660, 0.781),
        ("FastDepth", 0.604, 0.771),
    ]
    labels = [row[0] for row in paper_rows] + variants
    rmse_values = [row[1] for row in paper_rows]
    d1_values = [row[2] for row in paper_rows]
    for variant in variants:
        rmse_values.append(float(np.mean([r["final_test"]["RMSE"] for r in grouped[variant]])))
        d1_values.append(float(np.mean([r["final_test"]["d1"] for r in grouped[variant]])))
    colors_all = ["#8A8A8A"] * len(paper_rows) + [colors[v] for v in variants]
    positions = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].bar(positions, rmse_values, color=colors_all)
    axes[0].set_ylabel("RMSE (m), lower is better")
    axes[1].bar(positions, d1_values, color=colors_all)
    axes[1].set_ylabel("δ1, higher is better")
    for axis in axes:
        axis.set_xticks(positions, labels, rotation=55, ha="right")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    fig.suptitle("NYU Depth v2 results: literature context, protocols differ")
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_with_papers.png", dpi=180)
    plt.close(fig)


def _local_paper_rows(runs, benchmarks):
    train_by_variant = defaultdict(list)
    for run in runs:
        train_by_variant[run["variant"]].append(run)

    rows = []
    for path, payload in benchmarks:
        metadata = payload.get("metadata", {})
        gpu = metadata.get("gpu") or {}
        hardware = metadata.get("host", "unknown")
        if gpu.get("name"):
            hardware += " / " + gpu["name"]
        else:
            hardware += " / CPU-only benchmark"
        by_variant = defaultdict(list)
        for item in payload.get("models", []):
            by_variant[item.get("variant")].append(item)
        for variant, records in by_variant.items():
            test_records = [r.get("test_metrics", {}) for r in records]
            if not any(metrics for metrics in test_records):
                test_records = [r.get("final_test", {}) for r in train_by_variant.get(variant, [])]

            def values(metric):
                return [record.get(metric) for record in test_records]

            cpu1 = [r.get("cpu", {}).get("1", {}).get("median_ms") for r in records]
            cpu4 = [r.get("cpu", {}).get("4", {}).get("median_ms") for r in records]
            gpu_model = [
                r.get("gpu", {}).get("device_only_cuda_event", {}).get("median_ms")
                for r in records if r.get("gpu")
            ]
            gpu_h2d = [
                r.get("gpu", {}).get("host_to_device_plus_model", {}).get("median_ms")
                for r in records if r.get("gpu")
            ]
            macs = [r.get("complexity", {}).get("macs") for r in records]
            objective = payload.get("metadata", {}).get("objective", "probabilistic_nll")
            loss_values = values("log_depth_nll" if objective == "probabilistic_nll" else "MAE")
            rows.append({
                "name": f"{variant} ({hardware})",
                "variant": variant,
                "hardware": hardware,
                "input": "240×320",
                "objective": objective,
                "loss": mean_std(loss_values),
                "macs": mean_std([v / 1e9 if v is not None else None for v in macs], 3),
                "macs_value": numeric_mean_std([v / 1e9 if v is not None else None for v in macs])[0],
                "params": mean_std([r.get("params_M") for r in records]),
                "params_value": numeric_mean_std([r.get("params_M") for r in records])[0],
                "RMSE": mean_std(values("RMSE")),
                "d1": mean_std(values("d1")),
                "RMSE_value": numeric_mean_std(values("RMSE"))[0],
                "d1_value": numeric_mean_std(values("d1"))[0],
                "cpu1": mean_std(cpu1, 2),
                "cpu4": mean_std(cpu4, 2),
                "gpu": mean_std(gpu_model, 2),
                "gpu_h2d": mean_std(gpu_h2d, 2),
                "cpu4_value": numeric_mean_std(cpu4)[0],
                "gpu_value": numeric_mean_std(gpu_model)[0],
            })

    if not rows:
        for variant, records in train_by_variant.items():
            objective = records[0].get("objective", "probabilistic_nll")
            test_records = [r.get("final_test", {}) for r in records]
            loss_key = "log_depth_nll" if objective == "probabilistic_nll" else "MAE"
            rows.append({
                "name": f"{variant} (training CPU benchmark)",
                "variant": variant,
                "hardware": "CPU timing saved with training runs",
                "input": "240×320",
                "objective": objective,
                "loss": mean_std([r.get(loss_key) for r in test_records]),
                "macs": "—",
                "macs_value": None,
                "params": mean_std([r.get("params_M") for r in records]),
                "params_value": numeric_mean_std([r.get("params_M") for r in records])[0],
                "RMSE": mean_std([r.get("RMSE") for r in test_records]),
                "d1": mean_std([r.get("d1") for r in test_records]),
                "RMSE_value": numeric_mean_std([r.get("RMSE") for r in test_records])[0],
                "d1_value": numeric_mean_std([r.get("d1") for r in test_records])[0],
                "cpu1": mean_std([r.get("cpu_latency_ms", {}).get("1", {}).get("median_ms") for r in records], 2),
                "cpu4": mean_std([r.get("cpu_latency_ms", {}).get("4", {}).get("median_ms") for r in records], 2),
                "gpu": "—",
                "gpu_h2d": "—",
                "cpu4_value": numeric_mean_std([r.get("cpu_latency_ms", {}).get("4", {}).get("median_ms") for r in records])[0],
                "gpu_value": None,
            })
    return rows


def write_paper_comparison(runs, benchmarks, objective, output_dir):
    local_rows = _local_paper_rows(runs, benchmarks)
    lines = [
        f"# NYU Depth v2 paper comparison — {objective}",
        "",
        "Paper values below are the rows from FastDepth Table I. Local accuracy comes from the saved NYU test-set records; local latency and MACs come from the newest matching `benchmark.json` per host/GPU. CPU and GPU timings are hardware-dependent, so TX2 and Plaksha values are displayed side by side as context, not as a same-device speed test.",
        "",
        "Training objectives are named where identified. The supplied literature table does not report a common numeric test-loss column; local test loss is shown only for our model, using its own objective (log-depth NLL for probabilistic runs or depth MAE for L1 runs). Compare RMSE and δ1 as the shared accuracy metrics.",
        "",
        "| Method / machine | Input | Training objective | Local test loss | Parameters (M) | MACs (G) | RMSE (m) ↓ | δ1 ↑ | CPU 1T (ms) | CPU 4T (ms) | GPU model (ms) | GPU + input transfer (ms) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for paper in PAPER_METHODS:
        lines.append(
            f"| {paper['name']} (TX2) | {paper['input']} | {paper['objective']} | — | "
            f"{paper['params_M']:.2f}" if paper.get("params_M") is not None else
            f"| {paper['name']} (TX2) | {paper['input']} | {paper['objective']} | — | —"
        )
        lines[-1] += f" | {paper['macs']:.2f} | {paper['RMSE']:.3f} | {paper['d1']:.3f} | {paper['cpu']} | — | {paper['gpu']} | — |"
    for row in local_rows:
        obj_label = (
            "Gaussian NLL in log-depth"
            if row["objective"] == "probabilistic_nll"
            else "L1 absolute error in metric depth"
        )
        lines.append(
            f"| {row['name']} | {row['input']} | {obj_label} | {row['loss']} | {row['params']} | {row['macs']} | "
            f"{row['RMSE']} | {row['d1']} | {row['cpu1']} | {row['cpu4']} | {row['gpu']} | {row['gpu_h2d']} |"
        )
    lines.extend([
        "",
        "",
        "`GPU model` is CUDA-event timing around the forward pass. `GPU + input transfer` includes host-to-device copy and synchronization. The TX2 paper timings use its own setup and do not include an identical transfer convention.",
        "",
        "The report keeps the original test metrics even when training objectives differ: RMSE and δ1 are common outcome metrics. The objective and local test loss are shown separately; numeric training-loss values from different formulas/scales are not treated as a shared ranking.",
        "",
        "Sources: Wofk et al., [FastDepth Table I](https://fastdepth.mit.edu/2019_icra_fastdepth.pdf); the [FastDepth author thesis](https://dwofk.github.io/docs/dwofk_meng_thesis_final.pdf) for its L1 recipe; Laina et al., [FCRN paper](https://arxiv.org/abs/1606.00373) for reverse Huber; Eigen et al., [2014 paper](https://arxiv.org/abs/1406.2283) and [2015 paper](https://openaccess.thecvf.com/content_iccv_2015/papers/Eigen_Predicting_Depth_Surface_ICCV_2015_paper.pdf) for the scale-invariant log-depth terms (the 2015 model also matches depth gradients). The Xian objective is not stated in FastDepth Table I.",
        "",
    ])
    (output_dir / "paper_comparison.md").write_text("\n".join(lines))
    return local_rows


def save_paper_runtime_plot(local_rows, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper_cpu = [(f"{p['name']} (TX2)", p["cpu"]) for p in PAPER_METHODS]
    local_cpu = [(r["name"], r["cpu4_value"]) for r in local_rows if r["cpu4_value"] is not None]
    paper_gpu = [(f"{p['name']} (TX2)", p["gpu"]) for p in PAPER_METHODS]
    local_gpu = [(r["name"], r["gpu_value"]) for r in local_rows if r["gpu_value"] is not None]

    fig, axes = plt.subplots(1, 2, figsize=(15, max(6, 0.45 * max(len(paper_cpu + local_cpu), len(paper_gpu + local_gpu)))), squeeze=False)
    for axis, papers, locals_, title in (
        (axes[0, 0], paper_cpu, local_cpu, "CPU (paper TX2 vs local 4-thread median)"),
        (axes[0, 1], paper_gpu, local_gpu, "GPU model-only (paper TX2 vs local allocated GPU)"),
    ):
        entries = [(name, value, "paper") for name, value in papers]
        entries += [(name, value, "local") for name, value in locals_]
        if not entries:
            axis.set_visible(False)
            continue
        labels = [entry[0] for entry in entries]
        values = [entry[1] for entry in entries]
        colors = ["#888888" if entry[2] == "paper" else ("#2878B5" if "control" in entry[0] else "#D95319") for entry in entries]
        positions = np.arange(len(entries))
        axis.barh(positions, values, color=colors)
        axis.set_yticks(positions, labels, fontsize=8)
        axis.invert_yaxis()
        axis.set_xscale("log")
        axis.set_xlabel("Median latency (ms, log scale)")
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
    fig.suptitle("NYU depth inference latency: hardware differs across sources")
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_paper_runtime.png", dpi=180)
    plt.close(fig)


def write_relative_paper_table(runs, output_dir):
    references = {paper["name"]: paper for paper in PAPER_METHODS}
    grouped = defaultdict(list)
    for run in runs:
        grouped[run["variant"]].append(run)
    lines = [
        "# Relative test-set comparison with published NYU values",
        "",
        "RMSE relative change is `(ours - paper) / paper × 100`; positive means higher RMSE. "
        "δ1 is shown as an absolute percentage-point difference and a relative percent change; "
        "negative means lower δ1.",
        "",
        "| Variant | Paper reference | Test RMSE (m), mean ± SD | RMSE relative change | Test δ1, mean ± SD | δ1 difference (pp) | δ1 relative change |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in sorted(grouped):
        rmse_values = [r.get("final_test", {}).get("RMSE") for r in grouped[variant]]
        d1_values = [r.get("final_test", {}).get("d1") for r in grouped[variant]]
        rmse_mean, _ = numeric_mean_std(rmse_values)
        d1_mean, _ = numeric_mean_std(d1_values)
        if rmse_mean is None or d1_mean is None:
            continue
        for ref_name, ref in references.items():
            rmse_pct = (rmse_mean - ref["RMSE"]) / ref["RMSE"] * 100.0
            d1_pp = (d1_mean - ref["d1"]) * 100.0
            d1_pct = (d1_mean - ref["d1"]) / ref["d1"] * 100.0
            lines.append(
                f"| {variant} | {ref_name} | {mean_std(rmse_values)} | {rmse_pct:+.1f}% | "
                f"{mean_std(d1_values)} | {d1_pp:+.1f} | {d1_pct:+.1f}% |"
            )
    lines.extend([
        "",
        f"These compare shared test metrics for objective `{runs[0].get('objective', 'probabilistic_nll')}` against every row in the supplied NYU table. Different training objectives do not prevent comparing RMSE and δ1, though this remains a comparison of published results rather than a controlled re-evaluation. See `paper_comparison.md` for objective and runtime details.",
        "",
    ])
    (output_dir / "relative_paper_comparison.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="recurrent_probabilistic_report.md")
    parser.add_argument("--objective", choices=("probabilistic_nll", "l1_depth"), default="probabilistic_nll")
    args = parser.parse_args()
    if Path(args.out).name != args.out:
        raise ValueError("--out must be a filename, not a path")
    runs = load_runs(args.objective)
    benchmarks = load_benchmarks(args.objective)
    grouped = defaultdict(list)
    for run in runs:
        grouped[run["variant"]].append(run)
    columns = ["objective", "variant", "runs", *METRICS, "params (M)", "CPU ms (1T)", "CPU ms (4T)"]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for variant in sorted(grouped):
        group = grouped[variant]
        row = [args.objective, variant, str(len(group))]
        row.extend(mean_std([r["final_test"].get(name) for r in group]) for name in METRICS)
        row.append(mean_std([r.get("params_M") for r in group]))
        for threads in ("1", "4"):
            row.append(mean_std([r.get("cpu_latency_ms", {}).get(threads, {}).get("mean_ms") for r in group], 2))
        lines.append("| " + " | ".join(row) + " |")
    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    report_dir = OUT_ROOT / "reports" / f"report_{timestamp}"
    suffix = 1
    while report_dir.exists():
        report_dir = OUT_ROOT / "reports" / f"report_{timestamp}_{suffix}"
        suffix += 1
    report_dir.mkdir(parents=True)
    output = report_dir / args.out
    output.write_text("\n".join(lines) + "\n")
    write_relative_paper_table(runs, report_dir)
    local_rows = write_paper_comparison(runs, benchmarks, args.objective, report_dir)
    save_plots(runs, report_dir)
    save_paper_runtime_plot(local_rows, report_dir)
    print(
        f"processed {len(runs)} completed {args.objective} runs and "
        f"{len(benchmarks)} benchmark device group(s); report and comparison plots are under {report_dir}"
    )


if __name__ == "__main__":
    main()
