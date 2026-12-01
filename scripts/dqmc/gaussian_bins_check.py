"""Is a miss on a DQMC run a matter of the method or of the bins?

The bins of a DQMC run of an exactly solvable cluster are replaced by Gaussian
bins: drawn around the exact G(tau) of the cluster with the covariance of the
run's own bins.  Such bins have the error bars and the correlations along tau
of the run, no Trotter error and no heavy tails.  Subsets of them go through
the report exactly as the subsets of the real bins did
(`bin_count_judge.py`), and the two are set side by side.

    python scripts/dqmc/gaussian_bins_check.py OUT FLOW SIM_DIR U BIN_COUNT_JSON [SETS=6]

Writes OUT/gaussian_bins_<run>.{json,png}.
"""
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/dqmc")
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from bin_count_judge import WG, load, score, subset

COUNTS = (100, 200)
REAL, GAUSS, INK = "#eb6834", "#2a78d6", "#0b0b0b"
TOL = 1e-6


def gaussian_bins(mg, exact, n, seed):
    """``n`` Gaussian bins around the exact G(tau) with the covariance of the bins of ``mg``."""
    b = mg.bins.double().numpy()
    g = exact.greens(mg.x.double().numpy())
    sign = 1.0 if np.abs(b.mean(0) - g).max() < np.abs(b.mean(0) + g).max() else -1.0
    cov = np.cov(b, rowvar=False)
    lam, V = np.linalg.eigh(cov)
    root = V * np.sqrt(np.clip(lam, 0.0, None))
    z = np.random.default_rng(seed).standard_normal((n, b.shape[1]))
    out = sign * g + z @ root.T
    return subset_like(mg, torch.tensor(out, dtype=mg.bins.dtype)), float(np.abs(b.mean(0) - sign * g).max())


def subset_like(mg, bins):
    from poleflow.data.real import MeasuredGreens
    return MeasuredGreens(bins=bins, tau=mg.tau, beta=mg.beta, label=mg.label,
                          includes_endpoints=mg.includes_endpoints, meta=dict(mg.meta))


def tally(rows, key="resolved"):
    q50 = q90 = n = rng = nr = 0
    miss = []
    for a in rows:
        for w in a[key]:
            e, q = w["exact"], w["q"]
            n += 1
            q50 += q[1] - TOL <= e <= q[2] + TOL
            ok = q[0] - TOL <= e <= q[3] + TOL
            q90 += ok
            if not ok:
                miss.append(max(q[0] - e, e - q[3]))
            lo, hi = w["data"]
            if lo is not None and np.isfinite([lo, hi]).all():
                nr += 1
                rng += lo - TOL <= e <= hi + TOL
    return {"windows": n, "held_50": q50 / max(n, 1), "held_90": q90 / max(n, 1),
            "largest_miss": float(max(miss)) if miss else 0.0, "data_alone": [int(rng), int(nr)],
            "error_of_mean": float(np.mean([abs(w["mean"] - w["exact"]) for a in rows for w in a[key]]))
            if key == "resolved" else None,
            "width_90": float(np.mean([w["q"][3] - w["q"][0] for a in rows for w in a[key]]))}


def main(out, flow_path, sim, U, real_json, k=6):
    from poleflow.models.flow import load_flow
    from poleflow.posterior import continue_measured
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    flow = load_flow(flow_path).eval()
    mg, exact, tag = load(sim, float(U))
    real = json.load(open(real_json))
    rows = []
    for n in COUNTS:
        for s in range(int(k)):
            sub, off = gaussian_bins(mg, exact, n, 1000 * n + s)
            t0 = time.time()
            rep = continue_measured(flow, sub, omega=WG, generator=torch.Generator().manual_seed(9))
            a = score(rep, exact)
            rows.append({"bins": n, "seed": s, "default": a, "seconds": time.time() - t0})
            hs = sum(w["q"][0] - TOL <= w["exact"] <= w["q"][3] + TOL for w in a["resolved"])
            print(f"{tag} Gaussian bins {n:3d} set {s}: resolved {hs} of {len(a['resolved'])} inside 90%, "
                  f"accepted {a['accepted']:.0%}, {len(a['warnings'])} warnings | {time.time() - t0:.0f}s", flush=True)
    res = {"run": tag, "largest_distance_of_the_run_mean_from_exact_G": off, "counts": {}}
    for n in COUNTS:
        res["counts"][str(n)] = {
            "gaussian": tally([r["default"] for r in rows if r["bins"] == n]),
            "gaussian_sharp": tally([r["default"] for r in rows if r["bins"] == n], "windows"),
            "real": tally([r["default"] for r in real["rows"] if r["bins"] == n]),
            "real_sharp": tally([r["default"] for r in real["rows"] if r["bins"] == n], "windows")}
    with open(out / f"gaussian_bins_{tag}.json", "w") as fh:
        json.dump({"flow": flow_path, "sim": sim, "summary": res, "rows": rows}, fh, indent=1, default=float)

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    x = np.arange(len(COUNTS))
    for j, (key, title, line) in enumerate((("held_90", "90% intervals that hold the exact weight", 0.9),
                                            ("held_50", "50% intervals that hold the exact weight", 0.5),
                                            ("largest_miss", "largest miss of a 90% interval", None))):
        for i, (arm, col, name) in enumerate((("real", REAL, "bins of the DQMC run"),
                                              ("gaussian", GAUSS, "Gaussian bins, same covariance, exact G"))):
            ax[j].bar(x + (i - 0.5) * 0.38, [res["counts"][str(n)][arm][key] for n in COUNTS], 0.35,
                      color=col, label=name)
        ax[j].set_xticks(x)
        ax[j].set_xticklabels([f"{n} bins" for n in COUNTS])
        ax[j].set_title(title, fontsize=10)
        if line is not None:
            ax[j].axhline(line, color=INK, lw=0.8, ls=":")
            ax[j].set_ylim(0, 1.25)
            ax[j].set_yticks(np.arange(0, 1.01, 0.2))
        for sp in ("top", "right"):
            ax[j].spines[sp].set_visible(False)
    ax[0].legend(fontsize=8, frameon=False, loc="upper left")
    ax[2].set_ylabel("share of the total weight")
    fig.suptitle(f"{tag}: windows the data resolve, defaults, six sets of bins per count", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / f"gaussian_bins_{tag}.png", dpi=150)
    for n in COUNTS:
        c = res["counts"][str(n)]
        print(f"{tag} {n} bins: real {c['real']['held_50']:.2f} / {c['real']['held_90']:.2f} "
              f"(largest miss {c['real']['largest_miss']:.4f}), Gaussian {c['gaussian']['held_50']:.2f} / "
              f"{c['gaussian']['held_90']:.2f} (largest miss {c['gaussian']['largest_miss']:.4f}, "
              f"data-alone {c['gaussian']['data_alone'][0]} of {c['gaussian']['data_alone'][1]}); sharp: real "
              f"{c['real_sharp']['held_90']:.2f}, Gaussian {c['gaussian_sharp']['held_90']:.2f}")
    print(f"-> {out}/gaussian_bins_{tag}.json, .png")


if __name__ == "__main__":
    main(*sys.argv[1:])
