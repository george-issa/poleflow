"""Arm test: a restraint on negative spectral weight in the fit stage.

The fit of each sample to the data gets one more residual, (negative spectral
weight / norm) / tolerance (``poleflow.models.flow.NEGATIVE_WEIGHT_TOLERANCE``).
The network and its training are not touched.  This script compares runs of
``resolved_judge.py`` made with and without it on the same spectra, seeds and
noise draws (``run_positivity_arm.sh``).

    python scripts/step3/positivity_arm.py OUT TITLE NAME=DIR[,DIR...] NAME=DIR ...

DIR is a directory of judge files, one file, or a glob.

A later DIR of an arm replaces the rows of an earlier one, and a group of spectra is
compared over the arms that ran it.  Writes ``OUT/positivity_arm.{json,png}``.
"""
import glob
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

import numpy as np
import torch

TOL = 1e-6
INK, PALE = "#0b0b0b", "#b9b8b2"
COLOURS = ["#8a8a86", "#2a78d6", "#eb6834", "#3a9d5d"]


def load(dirs):
    """Rows of every judge file under ``dirs`` (shards merged), keyed by (suite, index)."""
    from poleflow.models.flow import negative_weight
    from poleflow.physics.poles import PoleSet
    rows = {}
    for d in dirs:
        for f in sorted(glob.glob(d if "*" in d or d.endswith(".json") else f"{d}/*.json")):
            if "positivity_arm" in Path(f).name:
                continue
            doc = json.load(open(f))
            z = np.load(f[:-5] + ".poles.npz")
            for r in doc["rows"]:
                e, g, a, b = (torch.tensor(v, dtype=torch.float64) for v in z[f"p{r['index']}"])
                nw = negative_weight(PoleSet(e, g, a, b)) / a.sum(-1).clamp_min(1e-300)
                r["negative"] = nw.numpy()
                on = (g > 0) & (a > 1e-4 * a.sum(-1, keepdim=True))
                r["ratio"] = (b.abs() / a.clamp_min(1e-300))[on].numpy()
                if "curve" in r:
                    om, m = np.array(r["curve"]["omega"]), np.array(r["curve"]["mean"])
                    dw = np.gradient(om)
                    r["curve_negative"] = float(-(np.minimum(m, 0) * dw).sum() / max((m * dw).sum(), 1e-300))
                rows[(r["suite"], r["index"])] = r
    return rows


def group_of(r):
    if r["suite"].startswith("density"):
        return "bands of lines"
    if r["suite"] == "known":
        return "exact bands" if r["kind"] == "continuum" else "sharp lines"
    fam = r["family"]
    return "Gaussians" if "aussian" in fam else "Lorentzians and pole sets"


def tally(rows):
    """Numbers of one arm over a list of rows."""
    held = {50: [], 90: []}
    sharp = {50: [], 90: []}
    err, err_me, in_range, width = [], [], [], []
    for r in rows:
        t, q = np.array(r["resolved"]["truth"]), np.array(r["resolved"]["reported"])
        rg = np.array(r["resolved"]["range"], dtype=float)
        held[50] += list((q[:, 1] - TOL <= t) & (t <= q[:, 2] + TOL))
        held[90] += list((q[:, 0] - TOL <= t) & (t <= q[:, 3] + TOL))
        ok = np.isfinite(rg).all(-1)
        in_range += list((rg[ok, 0] - TOL <= t[ok]) & (t[ok] <= rg[ok, 1] + TOL))
        width += list(q[:, 3] - q[:, 0])
        err.append(float(np.abs(np.array(r["resolved"]["mean"]) - t).mean()))
        err_me.append(float(np.abs(np.array(r["resolved"]["maxent"]) - t).mean()))
        ts, qs = np.array(r["sharp"]["truth"]), np.array(r["sharp"]["reported"])
        sharp[50] += list((qs[:, 1] - TOL <= ts) & (ts <= qs[:, 2] + TOL))
        sharp[90] += list((qs[:, 0] - TOL <= ts) & (ts <= qs[:, 3] + TOL))
    neg = np.concatenate([r["negative"] for r in rows])
    ratio = np.concatenate([r["ratio"] for r in rows])
    per = np.array([np.median(r["negative"]) for r in rows])
    chi = np.array([r["chi2"] / r["chi2_target"] for r in rows if r.get("chi2")])
    cn = [r["curve_negative"] for r in rows if "curve_negative" in r]
    return {
        "spectra": len(rows),
        "negative_weight": {"median": float(np.median(neg)), "q90": float(np.quantile(neg, 0.9)),
                            "max": float(neg.max()), "samples_above_0.5%": float((neg > 5e-3).mean()),
                            "samples_above_5%": float((neg > 5e-2).mean()),
                            "spectra_with_median_above_0.5%": int((per > 5e-3).sum())},
        "curve_negative_max": float(max(cn)) if cn else None,
        "ratio_b_over_a_q99": float(np.quantile(ratio, 0.99)),
        "accepted_mean": float(np.mean([r["accepted"] for r in rows])),
        "accepted_below_half": int(sum(r["accepted"] < 0.5 for r in rows)),
        "chi2_over_target_median": float(np.median(chi)) if len(chi) else None,
        "held_50": float(np.mean(held[50])), "held_90": float(np.mean(held[90])), "windows": len(held[90]),
        "sharp_held_50": float(np.mean(sharp[50])), "sharp_held_90": float(np.mean(sharp[90])),
        "interval_width_mean": float(np.mean(width)),
        "window_error": float(np.mean(err)), "window_error_maxent": float(np.mean(err_me)),
        "in_data_range": [int(np.sum(in_range)), len(in_range)],
        "flagged": int(sum(bool(r["line_shape"] or r["line_fit"]) for r in rows)),
        "seconds_median": float(np.median([r["seconds"] for r in rows])),
        "per_spectrum": {"negative_median": per.tolist(), "window_error": err,
                         "accepted": [r["accepted"] for r in rows]},
    }


def main(out, title, specs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    arms = [(s.split("=")[0], load(s.split("=")[1].split(","))) for s in specs]
    groups = ["exact bands", "sharp lines", "bands of lines", "Gaussians", "Lorentzians and pole sets"]
    res = {}
    for g in groups:
        keys, have = None, []
        for name, rows in arms:                    # the spectra shared by the arms that ran this group
            k = {key for key, r in rows.items() if group_of(r) == g}
            if k:
                have.append(name)
                keys = k if keys is None else keys & k
        keys = sorted(keys or [])
        if not keys:
            continue
        res[g] = {name: tally([rows[k] for k in keys]) for name, rows in arms if name in have}
    with open(out / "positivity_arm.json", "w") as fh:
        json.dump({"arms": [n for n, _ in arms], "groups": res}, fh, indent=1, default=float)

    for g, by in res.items():
        print(f"\n{g} ({next(iter(by.values()))['spectra']} spectra)")
        for name, t in by.items():
            nw = t["negative_weight"]
            chi = "  n/a" if t["chi2_over_target_median"] is None else f"{t['chi2_over_target_median']:5.2f}"
            cn = " n/a " if t["curve_negative_max"] is None else f"{t['curve_negative_max']:.4f}"
            print(f"  {name:10s} negative weight of samples: median {nw['median']:.4f}, 90% {nw['q90']:.4f}, max {nw['max']:.3f}, "
                  f"above 0.5%: {nw['samples_above_0.5%']:.0%} | curve at most {cn} | |b|/a 99%: {t['ratio_b_over_a_q99']:.1f} | "
                  f"accepted {t['accepted_mean']:.2f} ({t['accepted_below_half']} below half), chi2/target {chi} | "
                  f"intervals hold {t['held_50']:.2f}/{t['held_90']:.2f} ({t['windows']} windows, mean width {t['interval_width_mean']:.4f}), "
                  f"sharp {t['sharp_held_50']:.2f}/{t['sharp_held_90']:.2f} | window error {t['window_error']:.4f} "
                  f"(MaxEnt {t['window_error_maxent']:.4f}) | data-alone {t['in_data_range'][0]}/{t['in_data_range'][1]} | "
                  f"flagged {t['flagged']} | {t['seconds_median']:.0f} s")

    names = [n for n, _ in arms]
    gs = list(res)
    fig, ax = plt.subplots(2, 3, figsize=(15.5, 8.6))
    x = np.arange(len(gs))
    wd = 0.8 / len(names)

    def bars(a, value, title, ylabel, log=False, line=None):
        for i, n in enumerate(names):
            v = [value(res[g][n]) if n in res[g] else np.nan for g in gs]
            a.bar(x + (i - (len(names) - 1) / 2) * wd, v, wd * 0.92, color=COLOURS[i % 4], label=n)
        a.set_xticks(x)
        a.set_xticklabels([g.replace(" and ", "\nand ") for g in gs], fontsize=8.5)
        a.set_title(title, fontsize=10)
        a.set_ylabel(ylabel, fontsize=9)
        if log:
            a.set_yscale("log")
        if line is not None:
            a.axhline(line, color=INK, lw=0.8, ls=":")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)

    bars(ax[0, 0], lambda t: max(t["negative_weight"]["q90"], 1e-5),
         "negative weight of a sample, 90% level", "share of the norm", log=True, line=5e-3)
    ax[0, 0].text(len(gs) - 0.5, 5.6e-3, "bound on the training labels", fontsize=7.5, ha="right", color=INK)
    ax[0, 0].legend(fontsize=8, frameon=False)
    bars(ax[0, 1], lambda t: t["negative_weight"]["samples_above_0.5%"],
         "samples with more than 0.5% negative weight", "share of samples")
    bars(ax[0, 2], lambda t: t["accepted_mean"], "samples that fit the data", "share of samples")
    bars(ax[1, 0], lambda t: t["held_90"], "90% intervals that hold the exact weight", "share of windows", line=0.9)
    ax[1, 0].set_ylim(0.7, 1.0)
    bars(ax[1, 1], lambda t: t["held_50"], "50% intervals that hold the exact weight", "share of windows", line=0.5)
    ax[1, 1].set_ylim(0.3, 0.8)
    bars(ax[1, 2], lambda t: t["window_error"], "error of the window weights", "mean |weight - exact|")
    for j, g in enumerate(gs):
        me = next(iter(res[g].values()))["window_error_maxent"]
        ax[1, 2].plot([j - 0.4, j + 0.4], [me, me], color=INK, lw=1.0, ls="--")
    ax[1, 2].plot([], [], color=INK, lw=1.0, ls="--", label="MaxEnt")
    ax[1, 2].legend(fontsize=8, frameon=False)
    fig.suptitle(f"A restraint on negative spectral weight in the fit stage ({title}; "
                 "same spectra, seeds and noise in every arm)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "positivity_arm.png", dpi=150)
    print(f"\n-> {out / 'positivity_arm.json'}, {out / 'positivity_arm.png'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
