"""The rings of `judge_ring_k.py` over ring sizes, momenta and independent runs.

    python scripts/dqmc/rings_summary.py JUDGE

JUDGE holds one folder per run and system, s<run>_ring<L> or s<run>_dimer, each with the
ring_k.json of `judge_ring_k.py run`.  For every ring size and momentum this
gives, over the runs: the error W1 of every method against the exact spectrum,
on how many runs the report is the lowest, how often the exact weight of a window
is inside the stated 50% and 90% intervals and inside the range the data alone
allow, and the errors of the weight below zero and of the first moment.
Writes JUDGE/rings.json and JUDGE/rings.png.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BLUE, GREEN, ORANGE, INK, PURPLE = "#2a78d6", "#2e8b57", "#eb6834", "#0b0b0b", "#7b4fb3"
NAMES = {"report": ("poleflow", BLUE), "maxent": ("MaxEnt (ana_cont)", GREEN), "acflow": ("MaxEnt (ACFlow)", PURPLE),
         "deac": ("SmoQyDEAC", ORANGE)}


def collect(judge):
    cells = defaultdict(list)
    for f in sorted(Path(judge).glob("s*_*/ring_k.json")):
        run = int(re.match(r"s(\d+)_", f.parent.name).group(1))
        for r in json.load(open(f))["rows"]:
            cells[r["L"], r["m"]].append(dict(r, run=run))
    return cells


def summarise(judge):
    out = []
    for (L, m), rows in sorted(collect(judge).items()):
        methods = sorted({n for r in rows for n in r["w1"]}, key=list(NAMES).index)
        w1 = {n: [r["w1"][n] for r in rows if np.isfinite(r["w1"].get(n, np.nan))] for n in methods}  # nan: the method failed
        row = {"L": L, "m": m, "runs": len(rows), "run_ids": [r["run"] for r in rows],
               "stated_discrete": rows[0]["stated_discrete"], "gaussian_bins": rows[0].get("gaussian_bins", False), "U": rows[0]["U"], "mu": rows[0].get("mu", 0.0),
               "holstein": rows[0].get("holstein"), "disorder": rows[0].get("disorder"), "beta": rows[0]["beta"],
               "slices_above_2_sigma": float(np.mean([r["slices_above_2_sigma"] for r in rows])),
               "n_tau": rows[0]["n_tau"], "z_rms": float(np.mean([r["z_rms"] for r in rows])),
               "fit": float(np.mean([r["chi2"] for r in rows if r["chi2"] is not None])),
               "w1": {n: {"mean": float(np.mean(v)), "sem": float(np.std(v, ddof=1) / np.sqrt(len(v)))
                          if len(v) > 1 else None, "values": v} for n, v in w1.items()},
               "report_lower_than": {n: [int(sum(r["w1"]["report"] < r["w1"][n] for r in rows if n in r["w1"]
                                                 and np.isfinite(r["w1"][n]))),
                                         len(w1[n])] for n in methods if n != "report"}}
        for table in ("resolved", "sharp"):
            for key in ("inside_50", "inside_90", "inside_data_alone"):
                hit = sum(r[f"hits_{table}"][key][0] for r in rows)
                of = sum(r[f"hits_{table}"][key][1] for r in rows)
                row[f"{table}_{key}"] = [int(hit), int(of)]
        mom = [r["below_zero_and_first_moment"] for r in rows if "below_zero_and_first_moment" in r]
        if mom:
            row["below_zero_error"] = {n: float(np.mean([abs(q[n][0] - q["exact"][0]) for q in mom if n in q]))
                                       for n in methods}
            row["first_moment_error"] = {n: float(np.mean([abs(q[n][1] - q["exact"][1]) for q in mom if n in q]))
                                         for n in methods}
        out.append(row)
    return out


def show(rows):
    for r in rows:
        w = ", ".join(f"{NAMES[n][0]} {v['mean']:.3f}" + (f" ± {v['sem']:.3f}" if v["sem"] is not None else "")
                      + f" ({len(v['values'])})" for n, v in r["w1"].items())
        low = ", ".join(f"lower than {NAMES[n][0]} on {a} of {b}" for n, (a, b) in r["report_lower_than"].items())
        c = r["resolved_inside_50"], r["resolved_inside_90"], r["resolved_inside_data_alone"]
        print(f"L = {r['L']}, k = 2 pi {r['m']}/{r['L']}, {r['runs']} runs: W1 {w} | {low} | exact weight inside "
              f"50% {c[0][0]}/{c[0][1]}, 90% {c[1][0]}/{c[1][1]}, data alone {c[2][0]}/{c[2][1]}; sharp edges 90% "
              f"{r['sharp_inside_90'][0]}/{r['sharp_inside_90'][1]}")


def fig(judge, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = sorted({r["L"] for r in rows})
    f, axes = plt.subplots(2, len(sizes), figsize=(5.2 * len(sizes), 7.2), constrained_layout=True, squeeze=False)
    for j, L in enumerate(sizes):
        sub = [r for r in rows if r["L"] == L]
        a0, a1 = axes[0, j], axes[1, j]
        methods = [n for n in NAMES if any(n in r["w1"] for r in sub)]
        for i, n in enumerate(methods):
            off = (i - (len(methods) - 1) / 2) * 0.16
            for r in sub:
                if n not in r["w1"]:
                    continue
                v = r["w1"][n]["values"]
                a0.plot(np.full(len(v), r["m"] + off), v, "o", color=NAMES[n][1], ms=3.5, alpha=0.45, mew=0)
                a0.plot([r["m"] + off - 0.07, r["m"] + off + 0.07], [np.mean(v)] * 2, color=NAMES[n][1], lw=2.2,
                        label=NAMES[n][0] if r is sub[0] else None)
        a0.set_ylim(0, None)
        a0.set_ylabel(r"$W_1$ to the exact spectrum" if j == 0 else "")
        a0.set_title(("Holstein dimer" if sub[0].get("holstein") else f"ring of {L} sites")
                     + ": every run a dot, the bar their mean", fontsize=9.5)
        a0.legend(fontsize=8, frameon=False)
        ms = np.array([r["m"] for r in sub])
        for key, off, alpha, lab in (("resolved_inside_50", -0.13, 0.45, "50% intervals"),
                                     ("resolved_inside_90", 0.13, 1.0, "90% intervals")):
            a1.bar(ms + off, [r[key][0] / max(r[key][1], 1) for r in sub], 0.24, color=BLUE, alpha=alpha, label=lab)
        for lvl in (0.5, 0.9):
            a1.axhline(lvl, color=INK, lw=0.8, ls=":")
        a1.set_ylim(0, 1.22)
        a1.set_yticks(np.arange(0, 1.01, 0.2))
        a1.set_ylabel("share of windows whose exact weight is inside" if j == 0 else "")
        a1.set_title(f"poleflow's stated intervals, {sub[0]['resolved_inside_90'][1] // len(sub[0]['run_ids'])} "
                     f"windows a run, {sub[0]['runs']} runs", fontsize=9.5)
        a1.legend(fontsize=8, frameon=False, loc="upper right", ncol=2)
        for ax in (a0, a1):
            ax.set_xticks(ms)
            ax.set_xticklabels([{0: "0", L // 2: r"$\pi$"}.get(m, rf"${2 * m}\pi/{L}$") for m in ms])
            ax.set_xlabel("momentum $k$")
            ax.grid(color="#e4e3df", lw=0.6)
            ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
    r = rows[0]
    what = (f"the Holstein dimer (Omega = {r['holstein'][0]:g}, alpha = {r['holstein'][1]:g}, mu = {r['mu']:g}, "
            if r.get("holstein") else f"Hubbard rings (U = {r['U']:g}, mu = {r['mu']:g}, ")
    head = "DQMC bins of"
    if (dis := r.get("disorder")):
        head = "Sampled bins of" if dis.get("draws_per_bin") else "Exact G with simulated noise of"
        what = (f"a ring in random site energies (Gaussian of width {dis['W']:g}"
                + (f", plus or minus {dis['D']:g}" if dis["D"] else "") + f"; mu = {r['mu']:g}, ")
    import textwrap
    wrap = lambda t: "\n".join(textwrap.wrap(t, 62 * len(sizes)))      # one panel is narrow: break the line
    f.suptitle(wrap(f"{head} {what}beta = {r['beta']:g}) against the exact spectrum at every momentum"
               + (" (spectrum stated to be discrete)" if r["stated_discrete"] else "")
               + (" (Gaussian bins around the exact G, covariance of the run)" if r.get("gaussian_bins") else "")),
               fontsize=10.5)
    f.savefig(Path(judge) / "rings.png", dpi=150)
    print(f"-> {judge}/rings.png")


if __name__ == "__main__":
    judge = sys.argv[1]
    rows = summarise(judge)
    json.dump({"rows": rows}, open(Path(judge) / "rings.json", "w"), indent=1)
    show(rows)
    fig(judge, rows)
