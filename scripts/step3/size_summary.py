"""Two models through the report, scored against each other.

NEW and OLD were trained on the same recipe and seed and differ in one thing
(the size of the network, the training targets).  Both were given the same known answers with the same noise draws
and the same samples, so every comparison is paired:

  - the known answers (`scripts/figures/known_answers.py`): lattice and line
    spectra at five settings, error of the mean of the samples (W1);
  - the basic spectra (`basic_spectra_judge.py`): Lorentzians, Gaussians and
    pole sets at four settings, W1, the error of the weight in seven windows,
    and how often the exact weight lies inside the central 50% / 90% of the
    samples.  OLD carries a table for its stated intervals and NEW does not, so
    the like-for-like comparison is the central quantiles.

    python scripts/step3/size_summary.py OUT NEW OLD [WHAT]

NEW / OLD are checkpoint names (out/figures/<name>/, out/step3/basic_spectra_<name>/).
WHAT says in a few words what differs; it goes into the title.  Writes OUT.{json,png}.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/step3")
sys.path.insert(0, "scripts/eval")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import floor_option_judge as F

BLUE, GREY, INK, RED = "#2a78d6", "#8a8f98", "#0b0b0b", "#b3261e"


def known(new, old):
    out = []
    for p in sorted(Path(f"out/figures/{old}").glob("known_b*_n*.json")):
        q = Path(f"out/figures/{new}") / p.name
        if not q.exists():
            continue
        a, b = json.load(open(q)), json.load(open(p))
        for kind in ("continuum", "discrete"):
            ra = [r for r in a["rows"] if r["kind"] == kind]
            rb = [r for r in b["rows"] if r["kind"] == kind]
            wa, wb = [r["w1"]["model"] for r in ra], [r["w1"]["model"] for r in rb]
            me = [r["w1"]["maxent"] for r in rb]
            mid, lo, hi = F.ratio_ci(wa, wb)
            g = lambda v: float(np.exp(np.mean(np.log(v))))
            out.append({"beta": b["beta"], "noise": b["noise"], "kind": kind, "n": len(wa), "new": g(wa), "old": g(wb),
                        "maxent": g(me), "new_over_old": [mid, lo, hi],
                        "new_lower_than_old": int(sum(x < y for x, y in zip(wa, wb))),
                        "new_lower_than_maxent": int(sum(x <= y for x, y in zip(wa, me))),
                        "old_lower_than_maxent": int(sum(x <= y for x, y in zip(wb, me))),
                        "accepted_new": float(np.mean([r["accepted"] for r in ra])),
                        "accepted_old": float(np.mean([r["accepted"] for r in rb])),
                        "flagged_new": int(sum(r["narrow_lines_flagged"] for r in ra)),
                        "flagged_old": int(sum(r["narrow_lines_flagged"] for r in rb)),
                        "seconds_new": float(np.median([r["seconds"] for r in ra])),
                        "seconds_old": float(np.median([r["seconds"] for r in rb]))})
    return out


def plain(rows):
    """Window weights: error of the mean of the samples, and the central 50% / 90% of the samples."""
    t = np.array([r["fit"]["truth"] for r in rows])
    w = [np.array(r["fit"]["w"]) for r in rows]
    err = float(np.mean([np.abs(x.mean(0) - y).mean() for x, y in zip(w, t)]))
    q = np.array([np.quantile(x, [0.05, 0.25, 0.75, 0.95], axis=0).T for x in w])        # (spectra, windows, 4)
    return {"window_error": err, "held50": float(((q[..., 1] <= t) & (t <= q[..., 2])).mean()),
            "held90": float(((q[..., 0] <= t) & (t <= q[..., 3])).mean()),
            "width90": float((q[..., 3] - q[..., 0]).mean())}


def basic(new, old):
    out = []
    for p in sorted(Path(f"out/step3/basic_spectra_{old}").glob("basic_b*_n*.json")):
        q = Path(f"out/step3/basic_spectra_{new}") / p.name
        if not q.exists():
            continue
        a, b = json.load(open(q)), json.load(open(p))
        for fam in sorted({r["family"] for r in b["rows"]}):
            ra = [r for r in a["rows"] if r["family"] == fam]
            rb = [r for r in b["rows"] if r["family"] == fam]
            wa, wb = [r["fit"]["w1"] for r in ra], [r["fit"]["w1"] for r in rb]
            me = [r["maxent_w1"] for r in rb]
            mid, lo, hi = F.ratio_ci(wa, wb)
            m_new, m_old = F.ratio_ci(wa, me), F.ratio_ci(wb, me)
            t = np.array([r["fit"]["truth"] for r in rb])
            me_err = float(np.abs(np.array([r["maxent_windows"] for r in rb]) - t).mean())
            out.append({"beta": b["beta"], "noise": b["noise"], "family": fam, "n": len(wa),
                        "new_over_old": [mid, lo, hi], "new_over_maxent": list(m_new), "old_over_maxent": list(m_old),
                        "new": plain(ra), "old": plain(rb), "maxent_window_error": me_err,
                        "flagged_new": int(sum(r["fit"]["line_shape_readings"] for r in ra)),
                        "flagged_old": int(sum(r["fit"]["line_shape_readings"] for r in rb))})
    return out


def main(out, new, old, what="the network differs in size"):
    k, b = known(new, old), basic(new, old)
    res = {"new": new, "old": old, "known_answers": k, "basic_spectra": b}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(f"{out}.json", "w"), indent=1)
    for r in k:
        print(f"beta {r['beta']:g} noise {r['noise']:g} {r['kind']:9s} W1 new {r['new']:.3f} old {r['old']:.3f} MaxEnt "
              f"{r['maxent']:.3f} | new/old {r['new_over_old'][0]:.2f} [{r['new_over_old'][1]:.2f}, {r['new_over_old'][2]:.2f}] "
              f"lower on {r['new_lower_than_old']}/{r['n']} | below MaxEnt new {r['new_lower_than_maxent']} old "
              f"{r['old_lower_than_maxent']} | accepted {r['accepted_new']:.2f} / {r['accepted_old']:.2f} | flagged "
              f"{r['flagged_new']} / {r['flagged_old']} | s {r['seconds_new']:.0f} / {r['seconds_old']:.0f}")
    for r in b:
        print(f"beta {r['beta']:g} noise {r['noise']:g} {r['family']:14s} new/old {r['new_over_old'][0]:.2f} "
              f"[{r['new_over_old'][1]:.2f}, {r['new_over_old'][2]:.2f}] | over MaxEnt new {r['new_over_maxent'][0]:.2f} old "
              f"{r['old_over_maxent'][0]:.2f} | window error new {r['new']['window_error']:.4f} old "
              f"{r['old']['window_error']:.4f} MaxEnt {r['maxent_window_error']:.4f} | central 50/90 new "
              f"{r['new']['held50']:.2f}/{r['new']['held90']:.2f} old {r['old']['held50']:.2f}/{r['old']['held90']:.2f} | "
              f"width new {r['new']['width90']:.3f} old {r['old']['width90']:.3f} | flagged {r['flagged_new']}/{r['flagged_old']}")

    f, ax = plt.subplots(1, 3, figsize=(19, 6.2), constrained_layout=True)
    lab = [f"{'lattice' if r['kind'] == 'continuum' else 'lines'}, beta {r['beta']:g}, {r['noise']:g}" for r in k]
    lab += [f"{r['family']}, beta {r['beta']:g}, {r['noise']:g}" for r in b]
    rat = [r["new_over_old"] for r in k] + [r["new_over_old"] for r in b]
    y = np.arange(len(rat))
    col = [INK] * len(k) + [BLUE] * len(b)
    for yi, (m, lo, hi), c in zip(y, rat, col):
        ax[0].plot([lo, hi], [yi, yi], color=c, lw=1.4)
        ax[0].plot([m], [yi], "o", color=c, ms=4)
    ax[0].axvline(1.0, color=RED, lw=0.9)
    ax[0].set_yticks(y, lab, fontsize=6.5)
    ax[0].invert_yaxis()
    ax[0].set_xscale("log")
    ax[0].set_xlabel(f"error of {new} over {old} (per spectrum, geometric mean, 95% interval)")
    ax[0].set_title(f"Error (W1): below 1 {new} is better")
    o = [r["old_over_maxent"][0] for r in b]
    n = [r["new_over_maxent"][0] for r in b]
    g = [("Gaussian" in r["family"]) for r in b]
    ax[1].scatter(o, n, c=[RED if q else GREY for q in g], s=22)
    lim = [min(o + n) * 0.8, max(o + n) * 1.25]
    ax[1].plot(lim, lim, color=INK, lw=0.8)
    ax[1].axhline(1.0, color=INK, lw=0.5, ls=":")
    ax[1].axvline(1.0, color=INK, lw=0.5, ls=":")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel(f"{old}: error over MaxEnt's")
    ax[1].set_ylabel(f"{new}: error over MaxEnt's")
    ax[1].set_title(f"Basic spectra against MaxEnt (red: Gaussians);\nbelow the diagonal {new} is better")
    x = np.arange(len(b))
    ax[2].plot(x, [r["old"]["held90"] for r in b], "o", color=GREY, label=f"{old}, central 90%")
    ax[2].plot(x, [r["new"]["held90"] for r in b], "o", color=BLUE, label=f"{new}, central 90%")
    ax[2].plot(x, [r["old"]["held50"] for r in b], "s", color=GREY, mfc="none", label=f"{old}, central 50%")
    ax[2].plot(x, [r["new"]["held50"] for r in b], "s", color=BLUE, mfc="none", label=f"{new}, central 50%")
    ax[2].axhline(0.9, color=INK, lw=0.6)
    ax[2].axhline(0.5, color=INK, lw=0.6)
    ax[2].set_xticks(x, [f"{r['family']}\n{r['beta']:g}, {r['noise']:g}" for r in b], rotation=90, fontsize=5.5)
    ax[2].set_ylabel("share of windows with the exact weight inside")
    ax[2].set_title("Central quantiles of the samples, no table (basic spectra)")
    ax[2].legend(fontsize=7, frameon=False)
    for a_ in ax:
        a_.grid(alpha=0.3)
    f.suptitle(f"{new} against {old}: same recipe, seed, data and samples; {what}", fontsize=11)
    f.savefig(f"{out}.png", dpi=130)
    print(f"-> {out}.json, {out}.png")


if __name__ == "__main__":
    main(*sys.argv[1:5])
