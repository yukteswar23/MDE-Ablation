"""Shared paths, names, colours, data loading and paired statistics for the analysis scripts."""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
EXP_DIR = os.path.join(ROOT, "experiments")
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(RES_DIR, "figures")

ORDER = ["E0", "E0R", "E1", "E1R"]
FOLDER = {"E0": "E0_baseline", "E0R": "E0R_rnn_bilinear", "E1": "E1_dysample", "E1R": "E1R_rnn_dysample"}
NAME = {"E0": "E0 (baseline)", "E0R": "E0 + RNN", "E1": "E1 (DySample)", "E1R": "E1 + RNN"}
# fixed categorical order (validated reference palette, slots 1-4); colour follows the experiment everywhere
COLOR = {"E0": "#257de0", "E0R": "#f47230", "E1": "#00b894", "E1R": "#f2a600"}
METRICS = [("absrel", "AbsRel", "lower"), ("rmse", "RMSE (m)", "lower"), ("d1", "δ1", "higher")]


def run_dir(e):
    return os.path.join(EXP_DIR, FOLDER[e], "seed0")


def load_eval(e):
    return json.load(open(os.path.join(run_dir(e), "eval_test.json")))


def load_per_image(e):
    return dict(np.load(os.path.join(run_dir(e), "per_image_test.npz")))


def load_history(e):
    return json.load(open(os.path.join(run_dir(e), "history.json")))


def paired(a, b, n=10000, seed=0):
    """Paired comparison of per-image metric b vs a over the same test images (difference b - a).
    Returns mean difference, bootstrap 95% CI, two-sided sign-flip permutation p-value, relative change."""
    m = np.isfinite(a) & np.isfinite(b)
    d = b[m] - a[m]
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    perm = np.abs((rng.choice([-1.0, 1.0], (n, len(d))) * d).mean(1))
    p = float((np.sum(perm >= abs(d.mean())) + 1) / (n + 1))
    return {"diff": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "p": p, "rel": float(d.mean() / a[m].mean()), "n": int(m.sum())}


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 2,
    })
    return plt
