"""poleflow and MaxEnt on the fermionic spectra of ACT100 (ACTest, L. Huang), in imaginary time.

ACT100 is a fixed set of 100 spectra; 40 of them are fermionic, positive and
normalised: 20 with one to three Gaussian peaks (FG) and 20 with one to six
narrow peaks (FD; Gaussians of standard deviation 0.02, which ACTest calls
delta-like).  `export.jl` writes their G(tau) with ACTest's own functions.
The data here are exact G plus white noise of a stated standard deviation;
that standard deviation is used as the error bar (the error-bar column
ACTest writes is not the noise it adds).

    julia --project=scripts/actest scripts/actest/export.jl --out out/actest/data_n1e-3 --noise 1e-3 --ngrid 201
    python scripts/actest/benchmark.py run out/actest/data_n1e-3 out/actest/F3L_60k_s1_n1e-3 out/step3/F3L_60k_s1.pt
    python scripts/actest/benchmark.py run DATA OUT FLOW SHARD NSHARDS positive      (with --positive)
    python scripts/actest/benchmark.py fig out/actest/F3L_60k_s1_n1e-3 [more run directories]

Scored per test: the area between the reconstructed and the exact cumulative
weight (W1), the error of the weight in the report's resolution-matched
windows for the posterior mean and for MaxEnt, and whether the exact weight
is inside the posterior intervals and inside the range the data alone allow.
`fig` writes actest.{json,png} into the first directory.
"""
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

import numpy as np
import torch

WG = np.linspace(-12.0, 12.0, 24001)
DW = WG[1] - WG[0]
S = 64
TOL = 1e-6          # a weight this close to an interval counts as inside (the other judges' rule)
BLUE, GREY, INK = "#2a78d6", "#9aa0a6", "#0b0b0b"


def cumulative(omega, A):
    c = np.concatenate([[0.0], np.cumsum(0.5 * (A[1:] + A[:-1]) * np.diff(omega))])
    return np.interp(WG, omega, c / c[-1], left=0.0, right=1.0)


def run(data, out, flow_path, shard=0, nshards=1, positive=None):
    from poleflow.evaluation.methods import _ana_cont_maxent
    from poleflow.models.flow import load_flow
    from poleflow.posterior import continue_posterior
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = json.load(open(data / "index.json"))
    flow = load_flow(flow_path).eval()
    rows = []
    tests = [t for t in index["tests"] if t["positive"] and t["normalized"]]
    for i, t in enumerate(tests):
        if i % nshards != shard:
            continue
        tau, G, _, _ = np.loadtxt(data / t["files"]["green"], unpack=True)
        om, A = np.loadtxt(data / t["files"]["spectrum"], unpack=True)
        beta, sigma = t["beta"], np.full_like(G, t["noise"])
        t0 = time.time()
        rep = continue_posterior(flow, torch.tensor(G), torch.tensor(tau / beta), beta, torch.tensor(sigma),
                                 n_samples=S, omega=WG, generator=torch.Generator().manual_seed(9), positive=positive)
        t_flow = time.time() - t0
        t0 = time.time()
        om_me, A_me, _ = _ana_cont_maxent(tau, G, beta, cov=np.diag(sigma ** 2))
        t_me = time.time() - t0
        truth_c = cumulative(om, A)
        mean_c = np.cumsum(rep.band["mean"]) * DW
        reso, wins = rep.resolution, [tuple(r["window"]) for r in rep.resolved]
        truth_w = reso.weights_of_density(om, A, wins)
        row = {"name": t["name"], "class": t["class"], "n_peaks": t["n_peaks"], "beta": beta,
               "n_tau": t["n_tau"], "noise": t["noise"],
               "w1": float(np.abs(mean_c / mean_c[-1] - truth_c).sum() * DW),
               "w1_curve": float(np.abs(np.cumsum(rep.curve()["mean"]) * DW / mean_c[-1] - truth_c).sum() * DW),
               "positive_fit": bool(rep.diagnostics.get("positive_fit", False)),
               "firm_fit": bool(rep.diagnostics.get("firm_fit", False)),
               "negative_weight": rep.diagnostics.get("negative_weight"),
               "w1_maxent": float(np.abs(cumulative(om_me, A_me) - truth_c).sum() * DW),
               "edges": [hi for _, hi in wins[:-1]], "truth": truth_w.tolist(),
               "mean": [r["mean"] for r in rep.resolved],
               "maxent": reso.weights_of_density(om_me, A_me, wins).tolist(),
               "reported": [[r["q05"], r["q25"], r["q75"], r["q95"]] for r in rep.resolved],
               "range": [[r["lo"], r["hi"]] for r in rep.resolved],
               "accepted": rep.diagnostics["accepted_fraction"], "warnings": list(rep.warnings),
               "seconds": t_flow, "seconds_maxent": t_me}
        rows.append(row)
        tw, q, rg = truth_w, np.array(row["reported"]), np.array(row["range"])
        print(f"{t['name']} {t['class']} {t['n_peaks']} peaks: W1 {row['w1']:.4f} (MaxEnt {row['w1_maxent']:.4f})  "
              f"window error {np.abs(np.array(row['mean']) - tw).mean():.4f} "
              f"(MaxEnt {np.abs(np.array(row['maxent']) - tw).mean():.4f})  "
              f"{int(((q[:, 0] - TOL <= tw) & (tw <= q[:, 3] + TOL)).sum())}/{len(tw)} in the 90% interval, "
              f"{int(((rg[:, 0] - 1e-6 <= tw) & (tw <= rg[:, 1] + 1e-6)).sum())}/{len(tw)} in the data-alone range, "
              f"accepted {row['accepted']:.0%}, {len(rep.warnings)} warnings, {t_flow:.0f}s", flush=True)
        with open(out / ("actest_rows" + (f".shard{shard}" if nshards > 1 else "") + ".json"), "w") as fh:
            json.dump({"flow": flow_path, "data": str(data), "settings": index["settings"],
                       "actest_commit": index["actest_commit"], "rows": rows}, fh, indent=1)


def summarise(d):
    rows = []
    for f in sorted(Path(d).glob("actest_rows*.json")):
        run_ = json.load(open(f))
        rows += run_["rows"]
    res = {"noise": rows[0]["noise"], "n_tau": rows[0]["n_tau"], "beta": rows[0]["beta"], "classes": {}}
    for cls in ("FG", "FD"):
        sel = [r for r in rows if r["class"] == cls]
        if not sel:
            continue
        t = [np.array(r["truth"]) for r in sel]
        q = [np.array(r["reported"]) for r in sel]
        rg = [np.array(r["range"]) for r in sel]
        err = np.array([np.abs(np.array(r["mean"]) - t_).mean() for r, t_ in zip(sel, t)])
        err_me = np.array([np.abs(np.array(r["maxent"]) - t_).mean() for r, t_ in zip(sel, t)])
        w1, w1_me = np.array([r["w1"] for r in sel]), np.array([r["w1_maxent"] for r in sel])
        ok = [np.isfinite(g).all(1) for g in rg]
        miss = np.concatenate([np.maximum(q_[:, 0] - t_, t_ - q_[:, 3]) for q_, t_ in zip(q, t)])
        miss = miss[miss > TOL]
        res["classes"][cls] = {
            "tests": len(sel), "w1_geomean": float(np.exp(np.log(w1).mean())),
            "w1_maxent_geomean": float(np.exp(np.log(w1_me).mean())), "w1_lower_than_maxent": int((w1 < w1_me).sum()),
            "window_error": float(err.mean()), "window_error_maxent": float(err_me.mean()),
            "window_error_lower_than_maxent": int((err < err_me).sum()),
            "held_50": float(np.mean(np.concatenate([(q_[:, 1] - TOL <= t_) & (t_ <= q_[:, 2] + TOL)
                                                      for q_, t_ in zip(q, t)]))),
            "held_90": float(np.mean(np.concatenate([(q_[:, 0] - TOL <= t_) & (t_ <= q_[:, 3] + TOL)
                                                      for q_, t_ in zip(q, t)]))),
            "misses_90": int(miss.size), "miss_median": float(np.median(miss)) if miss.size else 0.0,
            "miss_largest": float(miss.max()) if miss.size else 0.0,
            # at the three decimals the report prints
            "held_90_as_printed": float(np.mean(np.concatenate([(q_[:, 0] - 5e-4 <= t_) & (t_ <= q_[:, 3] + 5e-4)
                                                                 for q_, t_ in zip(q, t)]))),
            "no_spectrum_fits": int(sum(any("no non-negative spectrum" in w for w in r["warnings"]) for r in sel)),
            "data_alone_inside": int(sum(((g[o, 0] - 1e-6 <= t_[o]) & (t_[o] <= g[o, 1] + 1e-6)).sum()
                                         for g, t_, o in zip(rg, t, ok))),
            "data_alone_solved": int(sum(o.sum() for o in ok)),
            "accepted_median": float(np.median([r["accepted"] for r in sel])),
            "tests_with_warnings": int(sum(bool(r["warnings"]) for r in sel)),
            "w1": w1.tolist(), "w1_maxent": w1_me.tolist(), "err": err.tolist(), "err_maxent": err_me.tolist()}
    return res


def fig(dirs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [summarise(d) for d in dirs]
    names = {"FG": "Gaussian peaks (FG)", "FD": "narrow peaks (FD)"}
    f, axes = plt.subplots(len(runs), 2, figsize=(11.5, 4.6 * len(runs)), squeeze=False, constrained_layout=True)
    for row_ax, r in zip(axes, runs):
        print(f"error bar {r['noise']:g}, {r['n_tau']} time points, beta {r['beta']:g}")
        for ax, key, lab in ((row_ax[0], "w1", "area between cumulative weights (W1)"),
                             (row_ax[1], "err", "error of the weight per resolution-matched window")):
            for cls, col in (("FG", BLUE), ("FD", INK)):
                c = r["classes"].get(cls)
                if c:
                    ax.loglog(c[f"{key}_maxent"], c[key], "o", color=col, ms=5, alpha=0.8, label=names[cls])
            lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
            ax.plot(lim, lim, color=GREY, lw=0.9)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_xlabel("MaxEnt")
            ax.set_ylabel("poleflow (posterior mean)")
            ax.set_title(f"{lab}\nerror bar {r['noise']:g}, {r['n_tau']} time points; below the line: poleflow closer",
                         fontsize=9.5)
            ax.legend(frameon=False, fontsize=8.5)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
        for cls, c in r["classes"].items():
            print(f"  {names[cls]:22s} {c['tests']} tests: W1 {c['w1_geomean']:.4f} vs MaxEnt {c['w1_maxent_geomean']:.4f} "
                  f"(lower on {c['w1_lower_than_maxent']}); window error {c['window_error']:.4f} vs "
                  f"{c['window_error_maxent']:.4f} (lower on {c['window_error_lower_than_maxent']}); posterior intervals "
                  f"hold {c['held_50']:.2f} / {c['held_90']:.2f} ({c['held_90_as_printed']:.2f} at the three decimals "
                  f"printed; median miss {c['miss_median']:.5f}, largest {c['miss_largest']:.4f}); data-alone range {c['data_alone_inside']} of "
                  f"{c['data_alone_solved']}; accepted {c['accepted_median']:.0%}; warnings on "
                  f"{c['tests_with_warnings']}")
    f.savefig(Path(dirs[0]) / "actest.png", dpi=150)
    with open(Path(dirs[0]) / "actest.json", "w") as fh:
        json.dump(runs, fh, indent=1)
    print(f"-> {Path(dirs[0]) / 'actest.png'}")


if __name__ == "__main__":
    if sys.argv[1] == "fig":
        fig(sys.argv[2:])
    else:
        run(sys.argv[2], sys.argv[3], sys.argv[4], *(int(v) for v in sys.argv[5:7]),
            positive=True if "positive" in sys.argv[7:] else None)
