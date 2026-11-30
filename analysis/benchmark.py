"""Efficiency benchmark: parameters, MACs and CPU latency for one 240x320 image, all four models back-to-back
on the same machine so the latencies are comparable. Writes results/efficiency.json.

    python analysis/benchmark.py [--threads 4] [--runs 40]
"""
import os, json, time, argparse
import numpy as np
import torch
from common import ORDER, RES_DIR, run_dir
from models import build_model, DySample2x


def count_macs(model):
    """FlopCounterMode FLOPs / 2, plus 4 MACs per output element of grid_sample (not seen by the counter)."""
    from torch.utils.flop_counter import FlopCounterMode
    extra = [0]
    hooks = [m.register_forward_hook(lambda m, i, o: extra.__setitem__(0, extra[0] + 4 * o.numel()))
             for m in model.modules() if isinstance(m, DySample2x)]
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(torch.randn(1, 3, 240, 320))
    for h in hooks:
        h.remove()
    return fc.get_total_flops() / 2 + extra[0]


@torch.no_grad()
def cpu_latency(model, runs, threads):
    torch.set_num_threads(threads)
    x = torch.randn(1, 3, 240, 320)
    for _ in range(8):
        model(x)
    ts = []
    for _ in range(runs):
        t = time.perf_counter(); model(x); ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000), float(np.percentile(ts, 90) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--runs", type=int, default=40)
    a = ap.parse_args()
    out = {"device": "cpu", "threads": a.threads, "runs": a.runs, "input": [1, 3, 240, 320], "models": {}}
    for e in ORDER:
        m = build_model(e).eval()
        m.load_state_dict(torch.load(os.path.join(run_dir(e), "best.pt"), map_location="cpu", weights_only=False)["model"])
        med, p90 = cpu_latency(m, a.runs, a.threads)
        out["models"][e] = {"params": sum(p.numel() for p in m.parameters()), "macs_G": count_macs(m) / 1e9,
                            "latency_ms_median": med, "latency_ms_p90": p90}
        print(e, out["models"][e], flush=True)
    os.makedirs(RES_DIR, exist_ok=True)
    json.dump(out, open(os.path.join(RES_DIR, "efficiency.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
