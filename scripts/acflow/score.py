"""poleflow against the solvers of ACFlow on the fermionic spectra of ACT100, same data.

`solve.jl` runs MaxEnt, StochAC, StochSK and StochOM of ACFlow (L. Huang) on the
imaginary-time data of `scripts/actest/export.jl`, with the settings of the
package and the noise as the error bar.  poleflow and the MaxEnt of ana_cont
were scored on the same files by `scripts/actest/benchmark.py`.  Here every
method gets the same two scores per test:

  - W1: the area between the reconstructed and the exact cumulative weight;
  - the error of the weight in the report's resolution-matched windows.

For the solvers of ACFlow the measure of ACTest itself is added: the area
between the reconstructed and the exact spectrum over the area of the exact one.

    python scripts/acflow/score.py OUT DATA MODEL_RUN ACFLOW_RUN

DATA is the exported set, MODEL_RUN the directory of benchmark.py, ACFLOW_RUN
the output of solve.jl.  Writes OUT.{json,png}.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/actest")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import benchmark as B
from poleflow.resolution import data_resolution

SOLVERS = ("MaxEnt", "StochAC", "StochSK", "StochOM")
NAMES = {"poleflow": "poleflow", "maxent": "MaxEnt (ana_cont)", "MaxEnt": "MaxEnt (ACFlow)",
         "StochAC": "StochAC (ACFlow)", "StochSK": "StochSK (ACFlow)", "StochOM": "StochOM (ACFlow)"}
COLORS = {"poleflow": "#2a78d6", "maxent": "#7d7c78", "MaxEnt": "#b9b8b3", "StochAC": "#c8862a",
          "StochSK": "#8a5fb5", "StochOM": "#3d9970"}
CLASSES = {"FG": "Gaussian peaks (FG)", "FD": "narrow peaks (FD)"}


def main(out, data, model_run, acflow_run):
    data, acflow_run = Path(data), Path(acflow_run)
    rows = []
    for f in sorted(Path(model_run).glob("actest_rows*.json")):
        rows += json.load(open(f))["rows"]
    rows.sort(key=lambda r: r["name"])
    scored, worst = [], 0.0
    for r in rows:
        tau, G, _, _ = np.loadtxt(data / r["name"] / "green.txt", unpack=True)
        om, A = np.loadtxt(data / r["name"] / "spectrum.txt", unpack=True)
        reso = data_resolution(tau / r["beta"], r["beta"], np.full_like(G, r["noise"]), norm=float(G[0] + G[-1]))
        e = r["edges"]
        wins = list(zip([-np.inf] + e, e + [np.inf]))
        tw = np.array(r["truth"])
        worst = max(worst, float(np.abs(reso.weights_of_density(om, A, wins) - tw).max()))
        tc = B.cumulative(om, A)
        s = {"name": r["name"], "class": r["class"], "n_peaks": r["n_peaks"],
             "poleflow": {"w1": r["w1"], "window_error": float(np.abs(np.array(r["mean"]) - tw).mean()),
                          "seconds": r["seconds"]},
             "maxent": {"w1": r["w1_maxent"], "window_error": float(np.abs(np.array(r["maxent"]) - tw).mean()),
                        "seconds": r["seconds_maxent"]}}
        for sv in SOLVERS:
            d = acflow_run / sv / r["name"]
            if not (d / "time.txt").exists():
                continue
            lines = open(d / "time.txt").read().split("\n")
            if not (d / "spectrum.txt").exists():
                s[sv] = {"failed": lines[1], "seconds": float(lines[0])}
                continue
            w, As = np.loadtxt(d / "spectrum.txt", unpack=True)
            s[sv] = {"w1": float(np.abs(B.cumulative(w, As) - tc).sum() * B.DW),
                     "window_error": float(np.abs(reso.weights_of_density(w, As, wins) - tw).mean()),
                     "actest_error": float(np.trapezoid(np.abs(np.interp(w, om, A) - As), w) / np.trapezoid(np.abs(A), om)),
                     "negative": float(-np.trapezoid(np.minimum(As, 0.0), w)), "seconds": float(lines[0])}
        scored.append(s)
    print(f"exact window weights rebuilt here against those of the model run: largest difference {worst:.1e}")
    methods = ["poleflow", "maxent"] + [sv for sv in SOLVERS if any(sv in s for s in scored)]
    summary = {}
    for cls in CLASSES:
        sel = [s for s in scored if s["class"] == cls]
        summary[cls] = {}
        for m in methods:
            ok = [s for s in sel if m in s and "w1" in s[m]]
            if not ok:
                continue
            pf = np.array([s["poleflow"]["w1"] for s in ok])
            w1 = np.array([s[m]["w1"] for s in ok])
            summary[cls][m] = {"tests": len(ok), "failed": len([s for s in sel if m in s and "failed" in s[m]]),
                               "w1_geomean": float(np.exp(np.log(w1).mean())),
                               "window_error": float(np.mean([s[m]["window_error"] for s in ok])),
                               "poleflow_w1_geomean_same_tests": float(np.exp(np.log(pf).mean())),
                               "poleflow_lower_w1": int((pf < w1).sum()),
                               "poleflow_lower_window_error": int(sum(s["poleflow"]["window_error"] < s[m]["window_error"]
                                                                      for s in ok)),
                               "seconds_median": float(np.median([s[m]["seconds"] for s in ok]))}
            c = summary[cls][m]
            print(f"{CLASSES[cls]:20s} {NAMES[m]:18s} {c['tests']:2d} tests ({c['failed']} failed): W1 {c['w1_geomean']:.4f}  "
                  f"window error {c['window_error']:.4f}  poleflow lower on {c['poleflow_lower_w1']} (W1) / "
                  f"{c['poleflow_lower_window_error']} (windows)  {c['seconds_median']:.0f} s per test")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}.json", "w") as fh:
        json.dump({"data": str(data), "model_run": str(model_run), "acflow_run": str(acflow_run),
                   "noise": rows[0]["noise"], "summary": summary, "tests": scored}, fh, indent=1)

    f, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for row_ax, key, lab in ((axes[0], "w1", "area between cumulative weights (W1)"),
                             (axes[1], "window_error", "error of the weight per resolution-matched window")):
        for ax, cls in zip(row_ax, CLASSES):
            sel = [s for s in scored if s["class"] == cls]
            for k, m in enumerate(methods):
                v = np.array([s[m][key] for s in sel if m in s and key in s[m]])
                if not v.size:
                    continue
                x = k + np.linspace(-0.22, 0.22, v.size)
                ax.semilogy(x, v, "o", color=COLORS[m], ms=4, alpha=0.75)
                gm = np.exp(np.log(np.maximum(v, 1e-12)).mean()) if key == "w1" else v.mean()
                ax.plot([k - 0.3, k + 0.3], [gm, gm], color="#0b0b0b", lw=1.6)
            ax.set_xticks(range(len(methods)), [NAMES[m].replace(" (", "\n(") for m in methods], fontsize=8.5)
            ax.set_title(f"{CLASSES[cls]}: {lab}", fontsize=10)
            ax.grid(alpha=0.3, axis="y")
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
    f.suptitle(f"ACT100, fermionic, imaginary time, noise {rows[0]['noise']:g}: one dot per test, the bar is the "
               f"{'geometric ' if True else ''}mean (W1) or the mean (windows); lower is better", fontsize=11)
    f.savefig(f"{out}.png", dpi=140)
    print(f"-> {out}.json, {out}.png")


if __name__ == "__main__":
    main(*sys.argv[1:5])
