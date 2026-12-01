"""Exact window weights of the lattice spectra, with the weight beyond the frequency grid counted.

Until 2026-11-28 the judges normalised the cumulative weight of a continuous
truth by its weight inside the grid (|omega| <= 30).  The lattice spectra are
broadened by a Lorentzian whose width grows as 1/beta, so 0.2% (beta = 8) to
5% (beta = 1) of their weight lies beyond the grid, and the "exact" window
weights were shifted by up to that share.  This script recomputes the exact
weights (`floor_option_judge.true_windows`, which now counts the tails) for
the stored rows of the known-answer judges and counts how often the stated
intervals hold them, before and after.  The stated intervals are cut to the
possible range as the report does now (`interval_cut_recount.cut`).  No model
is run.

    python scripts/step3/truth_recount.py OUT JUDGE_DIR [JUDGE_DIR ...]

Writes OUT/truth_recount.{json,png}.
"""
import glob
import json
import os
import sys
import warnings

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/step3")
sys.path.insert(0, "scripts/eval")
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import exact_models_judge as J
import floor_option_judge as F
from interval_cut_recount import cut

OLD, NEW, INK = "#9aa0a6", "#2a78d6", "#0b0b0b"


def recount(dirs, arm="auto"):
    from poleflow.posterior import DEFAULT_WINDOWS
    truths, out = {}, []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "floor_option_b*.json"))):
            run = json.load(open(f))
            beta = run["beta"]
            if beta not in truths:
                truths[beta] = [it for it in J.make_truths(beta) if it["kind"] == "continuum"]
            rows = [r for r in run["rows"] if r["kind"] == "continuum"]
            assert len(rows) == len(truths[beta]) and all(r["family"] == it["family"]
                                                          for r, it in zip(rows, truths[beta]))
            g = dict(dir=os.path.basename(os.path.normpath(d)), beta=beta, noise=run["noise"], dtau=run.get("dtau", 0.125),
                     windows=0, hit50=[0, 0], hit90=[0, 0], shift=[], miss_old=[], miss_new=[], width90=[])
            for r, it in zip(rows, truths[beta]):
                fit = r[arm]
                new = [t for t, _ in F.true_windows(it, DEFAULT_WINDOWS)]
                br = fit.get("bracket") or [[None, None]] * len(new)
                for q, t_old, t_new, (lo, hi) in zip(fit["reported"], fit["truth"], new, br):
                    c = cut(q, lo, hi)
                    g["windows"] += 1
                    g["shift"].append(abs(t_new - t_old))
                    g["width90"].append(c[3] - c[0])
                    for i, t in enumerate((t_old, t_new)):
                        g["hit50"][i] += c[1] <= t <= c[2]
                        g["hit90"][i] += c[0] <= t <= c[3]
                        if not c[0] <= t <= c[3]:
                            g["miss_old" if i == 0 else "miss_new"].append(max(c[0] - t, t - c[3]))
            n = g["windows"]
            g.update(held50=[h / n for h in g["hit50"]], held90=[h / n for h in g["hit90"]],
                     shift_max=float(np.max(g["shift"])), shift_median=float(np.median(g["shift"])),
                     width90=float(np.mean(g["width90"])),
                     miss_old_median=float(np.median(g["miss_old"])) if g["miss_old"] else 0.0,
                     miss_new_median=float(np.median(g["miss_new"])) if g["miss_new"] else 0.0)
            for k in ("shift", "miss_old", "miss_new"):
                g.pop(k)
            out.append(g)
    return sorted(out, key=lambda g: (g["dir"], g["beta"], g["noise"], g["dtau"]))


def main():
    out, dirs = sys.argv[1], sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    res = recount(dirs)
    n = sum(g["windows"] for g in res)
    pooled = {k: [sum(g[k][i] for g in res) / n for i in (0, 1)] for k in ("hit50", "hit90")}
    json.dump({"settings": res, "pooled": pooled, "windows": n}, open(os.path.join(out, "truth_recount.json"), "w"), default=float,
              indent=1)
    for g in res:
        print(f"{g['dir'][:34]:34s} beta {g['beta']:4g} error bar {g['noise']:7.0e} dtau {g['dtau']:5g}: "
              f"50% {g['held50'][0]:.2f} -> {g['held50'][1]:.2f}   90% {g['held90'][0]:.2f} -> {g['held90'][1]:.2f}   "
              f"interval width {g['width90']:.4f}, truth moved by up to {g['shift_max']:.4f} "
              f"(median {g['shift_median']:.4f})")
    print(f"pooled over {n} windows: 50% {pooled['hit50'][0]:.3f} -> {pooled['hit50'][1]:.3f}   "
          f"90% {pooled['hit90'][0]:.3f} -> {pooled['hit90'][1]:.3f}")
    f, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(res) + 1.8), sharey=True)
    y = np.arange(len(res))
    for ax, key, lvl in ((axes[0], "held50", 0.5), (axes[1], "held90", 0.9)):
        ax.barh(y + 0.2, [g[key][0] for g in res], 0.38, color=OLD, label="exact weights as the judges had them")
        ax.barh(y - 0.2, [g[key][1] for g in res], 0.38, color=NEW, label="with the weight beyond the grid counted")
        ax.axvline(lvl, color=INK, lw=0.8, ls="--")
        ax.set_title(f"lattice spectra: exact weight inside the stated {int(lvl * 100)}% interval", fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(y, [f"beta {g['beta']:g}, error bar {g['noise']:g}, dtau {g['dtau']:g}" for g in res],
                       fontsize=8.5)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower left")
    f.tight_layout()
    f.savefig(os.path.join(out, "truth_recount.png"), dpi=150)


if __name__ == "__main__":
    main()
