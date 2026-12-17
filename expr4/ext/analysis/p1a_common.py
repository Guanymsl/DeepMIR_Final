"""Shared helpers for P1a (existing-data analysis). Reads only the frozen Expr4 result files."""
import os, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve()
BASE = Path(os.environ.get("EXPR4_ROOT", HERE.parents[4]))        # folder holding the repo worktree and private copies
PUB = BASE / "deepmir_local_research_wt" / "expr4" / "results"
PRIV = BASE / "expr4_private" / "results_cluster"
PRIV_DATA = BASE / "expr4_private" / "data"
OUT = HERE.parents[1] / "results" / "P1a"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261217
METHODS = ["ddpo", "diffusion_nft"]
LABEL = {"ddpo": "DDPO (A1)", "diffusion_nft": "DiffusionNFT (A3)", "baseline": "Base"}
COL = {"ddpo": "#1b6ca8", "diffusion_nft": "#d1495b", "baseline": "#555555"}
ROUNDS = [0, 50, 100, 150, 200]
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})

def rng(k=0):
    return np.random.default_rng(SEED + k)

def train_log(m):
    return pd.read_csv(PRIV / "runs" / m / "training_log.csv")

def val_m3(m):
    return pd.read_csv(PRIV / "runs" / m / "val_m3.csv")[["round", "sample_id", "seed", "m3"]]

def status(m):
    return json.load(open(PRIV / "runs" / m / "STATUS.json"))

def spectral():
    return pd.read_csv(PUB / "spectral_diagnostics.csv")

def val_clap():
    return pd.read_csv(PUB / "val_clap.csv")

def per_sample():
    return pd.read_csv(PUB / "per_sample_metrics.csv")

def boot_ci(x, stat=np.mean, n=10000, k=1, alpha=0.05):
    """percentile bootstrap over rows of x (1-D or 2-D)."""
    x = np.asarray(x); g = rng(k); N = len(x)
    idx = g.integers(0, N, size=(n, N))
    v = np.array([stat(x[i]) for i in idx]) if x.ndim > 1 else stat(x[idx], axis=1)
    return float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))

def block_idx(N, L, g):
    nb = int(np.ceil(N / L)); st = g.integers(0, N - L + 1, size=nb)
    return np.concatenate([np.arange(s, s + L) for s in st])[:N]

def ols(x, y):
    X = np.column_stack([np.ones_like(x, dtype=float), x]); b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b, y - X @ b

def slope_ci(t, y, L=10, n=5000, k=2):
    """OLS slope per round with (a) classical CI and (b) moving-block bootstrap CI of residuals (block L)."""
    from scipy import stats
    t = np.asarray(t, float); y = np.asarray(y, float); N = len(y)
    b, res = ols(t, y)
    s2 = (res @ res) / (N - 2); se = np.sqrt(s2 / ((t - t.mean()) ** 2).sum())
    tc = stats.t.ppf(0.975, N - 2)
    g = rng(k); sl = []
    fit = b[0] + b[1] * t
    for _ in range(n):
        yb = fit + res[block_idx(N, L, g)]
        sl.append(ols(t, yb)[0][1])
    return dict(slope=float(b[1]), ci_ols=[float(b[1] - tc * se), float(b[1] + tc * se)],
                ci_block=[float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))],
                p_ols=float(2 * (1 - stats.t.cdf(abs(b[1] / se), N - 2))))

def jdump(obj, name):
    def c(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    with open(OUT / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=c, ensure_ascii=False)

def savefig(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight"); plt.close(fig)
