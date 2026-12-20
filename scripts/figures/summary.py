"""The two summary figures of `figures/`: accuracy next to other methods, and how often the intervals hold.

    python scripts/figures/summary.py accuracy  ACT_1E3 ACT_1E4 EXACT_1E3 EXACT_1E4  OUT
    python scripts/figures/summary.py intervals JUDGE ACT100 PRIOR_CAL               OUT

`accuracy`   W1, the error of the window weights and the time per test for poleflow, StochSK and
             MaxEnt of ACFlow, at relative error bars of 1e-3 and 1e-4.  ACT_* are the score files
             of `scripts/acflow/score.py` (ACT100, beta = 20), EXACT_* those of
             `scripts/acflow/exact_spectra.py` (lattice and line spectra, beta = 8).
`intervals`  how often the stated 50% and 90% intervals, and the range allowed by the data alone,
             hold the exact weight in the windows the data resolve.  JUDGE is a folder of
             `scripts/judges/resolved_judge.py` (it holds resolved.json), ACT100 the actest.json of
             `scripts/actest/benchmark.py`, PRIOR_CAL a folder of `scripts/train/calibration.py`.

Both are written as OUT/<name>.pdf and OUT/<name>.png in the theme of `reconstructions.py`.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
import numpy as np
from matplotlib.lines import Line2D

import reconstructions as T

plt = T.plt
MUTED, RULE, SHADE = "#666666", "#d9d9d9", "#f3f3f3"
DARK, LIGHT = "#1a5fb0", "#8fbdf0"
MARK = {"this": dict(marker="o", color=T.BLUE), "stoch": dict(marker="s", color=T.ORANGE),
        "maxent": dict(marker="^", color=T.AQUA)}
NAMES = {"this": "PoleFlow", "stoch": "StochSK (ACFlow)", "maxent": "MaxEnt (ACFlow)"}


def accuracy(act_1e3, act_1e4, exact_1e3, exact_1e4, out):
    groups = []
    for n, path in (("1e-3", act_1e3), ("1e-4", act_1e4)):
        s = json.load(open(path))["summary"]
        for c, label in (("FG", "Gaussian peaks"), ("FD", "narrow peaks")):
            groups.append((f"ACT100, {label}", n, {"this": s[c]["poleflow"], "stoch": s[c]["StochSK"],
                                                   "maxent": s[c]["MaxEnt"]}))
    for n, path in (("1e-3", exact_1e3), ("1e-4", exact_1e4)):
        s = json.load(open(path))["summary"]
        for c, label in (("continuum", "lattice spectra"), ("discrete", "line spectra")):
            groups.append((f"exact {label}", n, {"this": s[c]["poleflow"], "stoch": s[c]["StochSK"],
                                                 "maxent": s[c]["MaxEnt"]}))
    groups = [groups[i] for i in (0, 2, 1, 3, 4, 6, 5, 7)]      # the two error bars of one kind of test together
    get = {"w1": lambda d: d.get("w1_geomean", d.get("w1")), "window_error": lambda d: d["window_error"],
           "seconds": lambda d: d.get("seconds_median", d.get("seconds"))}
    labels = [r"error $W_1$ of the spectrum", r"error of the window weights ($10^{-3}$)", "time per test (s)"]
    ticks = {"w1": ([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"]),
             "window_error": ([2e-4, 5e-4, 1e-3, 2e-3, 5e-3], ["0.2", "0.5", "1", "2", "5"])}
    fig, axes = plt.subplots(1, 3, figsize=(T.WIDTH, 2.9), sharey=True, gridspec_kw=dict(wspace=0.10))
    for ax, key, lab in zip(axes, ("w1", "window_error", "seconds"), labels):
        for y, (_, _, d) in enumerate(groups):
            v = {k: get[key](d[k]) for k in ("this", "stoch", "maxent")}
            ax.axhspan(y - 0.37, y + 0.37, color=SHADE, lw=0, zorder=0)
            for k, dy in (("maxent", 0.2), ("stoch", 0.0), ("this", -0.2)):   # one line each: close values stay apart
                ax.plot([v[k]], [y + dy], ls="", ms=5.0, mec="white", mew=0.7, zorder=3 + (k == "this"), **MARK[k])
        ax.set_xscale("log")
        ax.set_xlabel(lab)
        if key in ticks:
            ax.set_xticks(ticks[key][0], ticks[key][1])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlim(ticks[key][0][0] / 1.45, ticks[key][0][-1] * 1.45)
        else:
            lo, hi = ax.get_xlim()
            ax.set_xlim(lo / 1.5, hi * 1.5)
        ax.set_ylim(len(groups) - 0.4, -0.6)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=RULE, lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        for y in (1.5, 3.5, 5.5):
            ax.axhline(y, color=RULE, lw=0.5 if y != 3.5 else 0.9, zorder=0)
    axes[0].set_yticks(range(len(groups)), [f"{g}, $10^{{-{n[-1]}}}$" for g, n, _ in groups])
    axes[-1].text(1.0, 1.02, "lower is better", transform=axes[-1].transAxes, fontsize=7.5, color=MUTED,
                  va="bottom", ha="right")
    axes[0].text(-0.03, 1.02, "test set, relative error bar", transform=axes[0].transAxes, fontsize=7.5,
                 color=MUTED, va="bottom", ha="right")
    handles = [Line2D([], [], ls="", ms=5.2, mec="white", mew=0.7, **MARK[k]) for k in NAMES]
    fig.legend(handles, list(NAMES.values()), loc="upper center", ncol=3, bbox_to_anchor=(0.62, 1.03),
               columnspacing=1.8, handletextpad=0.3)
    fig.subplots_adjust(left=0.27, right=0.985, bottom=0.15, top=0.88)
    T.save(fig, out, "accuracy")
    for g, n, d in groups:
        print(f"{g:32s} {n}: " + "  ".join(f"{k} W1 {get['w1'](d[k]):.3f} err {get['window_error'](d[k]):.4f} "
                                             f"{get['seconds'](d[k]):.0f}s" for k in d))


def intervals(judge, act100, prior_cal, out):
    pooled = json.load(open(Path(judge) / "resolved.json"))["pooled"]
    rows = [(p["group"], p["spectra"], p["windows"], p["resolved_50"], p["resolved_90"],
             p["data_alone_inside"] / p["data_alone_solved"]) for p in pooled]
    # ACT100, pooled over the two kinds of peaks and the two error bars
    cls = [c for r in json.load(open(act100)) for c in r["classes"].values()]
    n = np.array([c["data_alone_solved"] for c in cls], float)
    rows.append(("ACT100", int(sum(c["tests"] for c in cls)), int(n.sum()),
                 float((n * [c["held_50"] for c in cls]).sum() / n.sum()),
                 float((n * [c["held_90"] for c in cls]).sum() / n.sum()),
                 float(sum(c["data_alone_inside"] for c in cls) / n.sum())))
    # held-out draws of the training prior: the intervals as the report states them
    h50, h90, k = [], [], 0
    for p in sorted(Path(prior_cal).glob("calibration.shard*.json")):
        for r in json.load(open(p)):
            for a in r["arms"]["posterior"]:
                k += 1
                if "resolved" in a and "reported" in a["resolved"]:
                    q, t = np.array(a["resolved"]["reported"]), np.array(a["resolved"]["truth"])
                    h50 += list((q[:, 1] <= t + 1e-12) & (t <= q[:, 2] + 1e-12))
                    h90 += list((q[:, 0] <= t + 1e-12) & (t <= q[:, 3] + 1e-12))
    rows.append(("held-out draws of the prior", k, len(h90), float(np.mean(h50)), float(np.mean(h90)), None))
    short = {"exactly diagonalised lines": "exactly diagonalised clusters", "bands of lines": "bands of 4 to 512 lines"}
    fig, ax = plt.subplots(figsize=(T.WIDTH, 2.9))
    dot = dict(ls="", marker="o", ms=6.2, mec="white", mew=0.7)
    for y, (g, ns, nw, a50, a90, alone) in enumerate(rows):
        ax.plot([a50], [y], color=LIGHT, zorder=3, **dot)
        ax.plot([a90], [y], color=DARK, zorder=4, **dot)
        if alone is not None:
            ax.plot([alone], [y], ls="", marker="D", ms=4.6, color=MUTED, mec="white", mew=0.7, zorder=5)
        ax.text(1.045, y, f"{ns} spectra, {nw} windows", va="center", fontsize=7.5, color=MUTED)
    for x, c in ((0.5, LIGHT), (0.9, DARK)):
        ax.axvline(x, color=c, lw=0.9, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks(range(len(rows)), [short.get(g, g) for g, *_ in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0.4, 1.03)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color=RULE, lw=0.4)
    ax.set_axisbelow(True)
    ax.set_xlabel("share of windows whose interval holds the exact weight")
    h = [Line2D([], [], color=LIGHT, **dot), Line2D([], [], color=DARK, **dot),
         Line2D([], [], ls="", marker="D", ms=4.6, color=MUTED, mec="white", mew=0.7),
         Line2D([], [], color=T.INK, lw=0.9, ls=(0, (2, 2)))]
    fig.legend(h, [f"50{T.PCT} interval", f"90{T.PCT} interval", "range allowed by the data alone", "stated level"],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), columnspacing=1.4, handletextpad=0.4)
    fig.subplots_adjust(left=0.31, right=0.76, bottom=0.17, top=0.88)
    T.save(fig, out, "intervals")
    for g, ns, nw, a50, a90, alone in rows:
        print(f"{g:36s} {ns:5d} spectra {nw:6d} windows  {a50:.3f} / {a90:.3f}  data alone "
              + ("-" if alone is None else f"{alone:.3f}"))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "accuracy":
        accuracy(*a[2:7])
    elif a[1] == "intervals":
        intervals(*a[2:6])
    else:
        raise SystemExit(__doc__)
