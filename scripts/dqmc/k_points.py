"""Measured G(k, tau) at the momenta of one DQMC run through the report, next to MaxEnt and SmoQyDEAC.

The run is a Holstein model on a square lattice away from half filling, beta = 20,
dtau = 0.1, 400 bins at 21 momenta along Gamma - X - M - Gamma (k = 1 Gamma, 8 X,
15 M) and the local G(tau).  DATA is the folder that came with it:

    DATA/data_files/AC_data.jld2                       "G_k" (bins, tau, k), "G_r" (bins, tau)
    DATA/ana_cont/results/julia_ana_cont_spec_k<k>.jld2   MaxEnt (ana_cont, chi2 kink), every k
    DATA/ana_cont/results/julia_ana_cont_DOS.jld2
    DATA/DEAC/results/DEAC_spec_<k>.jld2                  SmoQyDEAC, k = 15 and 16
    DATA/DEAC/results/DEAC_DOS_cov.jld2

SmoQyDEAC at the other momenta is run by `k_points_deac.jl` into OUT/deac.  None of
these spectra has a known answer, so nothing here is an error: for every momentum
this records how well each spectrum fits the bins, the weight each puts in the
report's windows, whether that weight is inside the range the data alone allow and
inside the report's intervals, and the distance between the methods.

    python scripts/dqmc/k_points.py run   DATA OUT FLOW [SHARD NSHARDS]
    python scripts/dqmc/k_points.py score DATA OUT
    python scripts/dqmc/k_points.py fig   DATA OUT

`run` writes OUT/k<k>.json and .npz per momentum (k = 0 is the local G) and the
report itself as OUT/report_k<k>.npz; `score` reads the spectra of the other
methods that are there and writes OUT/k_points.json; `fig` draws
OUT/k_points_spectra.pdf, OUT/k_points_map.pdf and OUT/k_points_fit.pdf in the
theme of `scripts/figures/reconstructions.py`.
"""
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import numpy as np
import torch

from holstein_dataset_judge import DW, WG, comb, cumulative, fit_of, fit_of_samples

S = int(os.environ.get("JUDGE_SAMPLES", 64))
BETA = 20.0
POINTS = {1: r"$\Gamma$", 8: "X", 15: "M"}
BLUE, GREEN, ORANGE, GREY, INK = "#2a78d6", "#2e8b57", "#eb6834", "#9aa0a6", "#0b0b0b"


def read_bins(data, k):
    """Bins `(n_bins, n_tau)` of momentum `k` (1-based as in the data's own scripts; 0 = local)."""
    import h5py
    from poleflow.data.real import from_bins
    with h5py.File(Path(data) / "data_files" / "AC_data.jld2", "r") as f:      # h5py reads Julia's
        b = f["G_r"][:].T if k == 0 else f["G_k"][k - 1].T                     # axes in reverse
    return from_bins(b, BETA, includes_endpoints=True, label="local" if k == 0 else f"k{k}",
                     dtype=torch.float64)


def n_momenta(data):
    import h5py
    with h5py.File(Path(data) / "data_files" / "AC_data.jld2", "r") as f:
        return f["G_k"].shape[0]


def _jld(path, *keys):
    import h5py
    with h5py.File(path, "r") as f:
        return [np.asarray(f[k][()], float) for k in keys]


def others(data, out, k):
    """Spectra of the other methods for momentum `k` that are on disk: name -> (omega, A)."""
    data, res = Path(data), {}
    f = data / "ana_cont" / "results" / ("julia_ana_cont_DOS.jld2" if k == 0 else f"julia_ana_cont_spec_k{k}.jld2")
    if f.exists():
        A, w = _jld(f, "sol", "ws")
        res["anacont"] = (w, A)
    if k == 0:
        f = data / "DEAC" / "results" / "DEAC_DOS_cov.jld2"
        if f.exists():
            A, w, fit = _jld(f, "A", "ωs", "fitness")
            res["deac"] = (w, A[int(np.argmin(np.abs(fit - 1.0)))])
    else:
        for f in (data / "DEAC" / "results" / f"DEAC_spec_{k}.jld2", Path(out) / "deac" / f"DEAC_spec_{k}.jld2"):
            if f.exists():
                A, w = _jld(f, "A", "ωs")
                res["deac"] = (w, A.reshape(-1, w.size)[0])
                break
    return res


def run(data, out, flow_path, shard=0, nshards=1):
    from dataclasses import asdict
    from poleflow.benchmark import run_maxent
    from poleflow.models.flow import load_flow
    from poleflow.physics.poles import cumulative_from_poles
    from poleflow.posterior import continue_measured
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    flow = load_flow(flow_path).eval()
    for k in range(n_momenta(data) + 1):
        if k % nshards != shard or (out / f"k{k}.json").exists():
            continue
        mg = read_bins(data, k)
        m, sem = mg.mean.double().numpy(), (mg.sigma.double() / math.sqrt(mg.n_bins)).numpy()
        row = {"k": k, "n_bins": mg.n_bins, "n_tau": int(mg.n_tau), "G0": float(m[0]), "Gbeta": float(m[-1]),
               "slices_above_2_sigma": int((np.abs(m) > 2 * sem).sum())}
        t0 = time.time()
        try:
            rep = continue_measured(flow, mg, omega=WG, n_samples=S, generator=torch.Generator().manual_seed(9))
        except Exception as e:                                   # a failure is a result too
            row["error"] = f"{type(e).__name__}: {e}"
            print(f"k {k:2d}: {row['error'][:200]}", flush=True)
            json.dump(row, open(out / f"k{k}.json", "w"), default=float)
            continue
        row["seconds"] = time.time() - t0
        cov = mg.covariance(1e-10, method="structured")
        arrays = {}
        try:                                                     # MaxEnt does not always converge here
            me = run_maxent(mg, min_eigenvalue=1e-10)
            if not np.isfinite(me.A).all() or me.A.sum() <= 0:
                raise RuntimeError("MaxEnt returned a spectrum that is not finite")
            arrays["maxent_omega"], arrays["maxent_A"] = np.asarray(me.omega, float), np.asarray(me.A, float)
        except Exception as e:
            row["maxent_error"] = f"{type(e).__name__}: {e}"[:200]
        p = rep.poles
        cdf = cumulative_from_poles(p.eps.double(), p.gamma.double(), p.a.double(), p.b.double(), torch.tensor(WG))
        arrays["cdf"] = (cdf / p.a.double().sum(-1, keepdim=True)).mean(0).numpy()
        cv, d = rep.curve(), rep.diagnostics
        arrays.update(q05=cv["q05"], mean=cv["mean"], q95=cv["q95"])
        arrays.update({f"reso_{n}": np.asarray(v) for n, v in asdict(rep.resolution).items()})
        try:
            chi_s, plain_s, z_s = fit_of_samples(p, mg, cov)
        except Exception as e:
            chi_s = plain_s = z_s = None
            print(f"   (fit of the samples not recomputed: {type(e).__name__}: {e})"[:160], flush=True)
        row.update({"accepted": d["accepted_fraction"], "relative_error_bar": d.get("relative_error_bar"),
                    "bins": d.get("bins"), "line_fit": bool(d.get("line_fit")),
                    "warnings": list(rep.warnings), "resolution": rep.resolution.describe(),
                    "chi2": float(np.median(rep.chi2) / rep.chi2_target) if len(rep.chi2) else None,
                    "chi2_recomputed": chi_s, "chi2_plain": plain_s, "largest_residual": z_s,
                    "resolved": [dict(r) for r in rep.resolved], "sharp": [dict(r) for r in rep.windows]})
        np.savez_compressed(out / f"k{k}.npz", **arrays)
        rep.save(out / f"report_k{k}.npz")
        json.dump(row, open(out / f"k{k}.json", "w"), default=float)
        fit = row["chi2"]
        print(f"k {k:2d}: G(0) {m[0]:.3f}, {row['slices_above_2_sigma']} of {mg.n_tau} slices above 2 sigma | "
              f"fit {fit if fit is None else round(fit, 2)} | accepted {row['accepted']:.0%}, "
              f"{len(rep.warnings)} warnings | {row['seconds']:.0f}s", flush=True)


def load(out):
    rows, arrays = {}, {}
    for f in sorted(Path(out).glob("k[0-9]*.json")):
        r = json.load(open(f))
        rows[r["k"]] = r
        if (z := Path(str(f)[:-5] + ".npz")).exists():
            with np.load(z) as a:
                arrays[r["k"]] = {n: a[n] for n in a.files}
    return rows, arrays


def score(data, out):
    from poleflow.resolution import Resolution
    rows, arrays = load(out)
    res = []
    for k in sorted(rows):
        row, a = rows[k], arrays.get(k)
        if a is None:
            res.append(row)
            continue
        mg = read_bins(data, k)
        cov = mg.covariance(1e-10, method="structured")
        reso = Resolution(**{n[5:]: (v if v.ndim else float(v)) for n, v in a.items() if n.startswith("reso_")})
        spectra = others(data, out, k)
        if "maxent_A" in a:
            spectra["maxent"] = (a["maxent_omega"], a["maxent_A"])
        wins = [(float(r["window"][0]), float(r["window"][1])) for r in row["resolved"]]
        q = np.array([[r["q05"], r["q25"], r["q75"], r["q95"]] for r in row["resolved"]], float)
        rg = np.array([[np.nan if r.get(n) is None else r[n] for n in ("lo", "hi")] for r in row["resolved"]], float)
        row["methods"], cums = {}, {"report": a["cdf"]}
        for name, (w, A) in spectra.items():
            e, wt = comb(w, np.clip(A, 0.0, None))
            chi, plain, z = fit_of(e, wt, mg, cov)
            ww = reso.weights_of_lines(e, wt, wins)
            cums[name] = cumulative(e, wt)
            ok = np.isfinite(rg).all(1)
            row["methods"][name] = {
                "chi2": chi, "chi2_plain": plain, "largest_residual": z, "window_weights": ww.tolist(),
                "inside_range": int(((rg[ok, 0] - 1e-6 <= ww[ok]) & (ww[ok] <= rg[ok, 1] + 1e-6)).sum()),
                "of_range": int(ok.sum()),
                "inside_50": int(((q[:, 1] - 1e-6 <= ww) & (ww <= q[:, 2] + 1e-6)).sum()),
                "inside_90": int(((q[:, 0] - 1e-6 <= ww) & (ww <= q[:, 3] + 1e-6)).sum()), "of": len(q)}
        names = list(cums)
        row["w1"] = {f"{x}_{y}": float(np.abs(cums[x] - cums[y]).sum() * DW)
                     for i, x in enumerate(names) for y in names[i + 1:]}
        res.append(row)
        ms = row["methods"]
        print(f"k {k:2d}: fit report {row['chi2']:.2f}" if row["chi2"] is not None else f"k {k:2d}: no sample fits",
              *(f"| {n} fit {v['chi2']:.2f}, in range {v['inside_range']}/{v['of_range']}, in 90% "
                f"{v['inside_90']}/{v['of']}" for n, v in ms.items()),
              "| W1", {n: round(v, 3) for n, v in row["w1"].items() if n.startswith("report")}, flush=True)
    json.dump({"rows": res}, open(Path(out) / "k_points.json", "w"), default=float)
    print(f"-> {out}/k_points.json")


def fig(data, out):
    """The three figures, as PDF in the theme of `scripts/figures/reconstructions.py`: 6.75 in wide,
    text set by LaTeX in Times, poleflow the thick blue line over its 90% band, SmoQyDEAC the thin
    orange line, MaxEnt the dashed green one."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
    import matplotlib
    import reconstructions as T
    from matplotlib.lines import Line2D
    plt = T.plt
    out = Path(out)
    rows = {r["k"]: r for r in json.load(open(out / "k_points.json"))["rows"]}
    _, arrays = load(out)
    ks = [k for k in sorted(rows) if k in arrays]
    lo, hi = -8.0, 11.0
    m = (WG >= lo) & (WG <= hi)
    st = slice(None, None, 5)
    w = WG[m][st]
    us = r"\_" if T.TEX else "_"
    stored, deac = f"MaxEnt (ana{us}cont)", "SmoQyDEAC"
    name = lambda k: "Local" if k == 0 else f"$k = {k}$" + (f" ({POINTS[k]})" if k in POINTS else "")
    path = r"momentum along $\Gamma$--X--M--$\Gamma$" if T.TEX else "momentum along $\\Gamma$–X–M–$\\Gamma$"
    ticks = dict(ticks=sorted(POINTS), labels=[POINTS[q] for q in sorted(POINTS)])

    # 1. every momentum: the report next to SmoQyDEAC and the stored MaxEnt; the numbers are the fits.
    # Three wide panels a row, a full page high.  Where the three curves lie on each other the thin
    # lines are drawn over the thick blue one, so that each can be followed.
    ncol = 3
    nrow = math.ceil(len(ks) / ncol)
    fig_, axes = plt.subplots(nrow, ncol, figsize=(T.WIDTH, 1.11 * nrow + 0.25), sharex=True, squeeze=False)
    fig_.subplots_adjust(left=0.065, right=0.99, bottom=0.047, top=0.98, wspace=0.2, hspace=0.38)
    over = {"this": {**T.STYLE["this"], "lw": 1.6, "zorder": 3},
            "stoch": {**T.STYLE["stoch"], "lw": 0.7, "zorder": 5},
            "maxent": {**T.STYLE["maxent"], "lw": 1.0, "zorder": 4}}
    for i, (ax, k) in enumerate(zip(axes.flat, ks)):
        a, row = arrays[k], rows[k]
        sp = others(data, out, k)
        mean, q05, q95 = (a[n][m][st] for n in ("mean", "q05", "q95"))
        drawn, scores = [(w, mean)], []
        if row.get("chi2") is not None:
            scores.append(("this", row["chi2"]))
        ax.fill_between(w, q05, q95, zorder=2, **T.BAND)
        for key, n in (("stoch", "deac"), ("maxent", "anacont")):
            if n in sp:
                x, y = sp[n]
                sel = (x >= lo) & (x <= hi)
                ax.plot(x[sel], y[sel], **over[key])
                drawn.append((x[sel], y[sel]))
                scores.append((key, row["methods"][n]["chi2"]))
        ax.plot(w, mean, **over["this"])
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(4))
        ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, min_n_ticks=2))
        ax.set_title(name(k))
        curves = max(float(y.max()) for _, y in drawn)
        # a band that towers over the curves is not followed to its top
        T.panel(ax, i, drawn, 1.12 * max(curves, min(float(q95.max()), 1.5 * curves)), scores, fmt="{:.2f}",
                mark_best=False, side="auto")
        if i % ncol == 0:
            ax.set_ylabel(r"$A(k,\omega)$")
        if i >= len(ks) - ncol:
            ax.set_xlabel(T.W_LABEL)
            ax.tick_params(labelbottom=True)
    for ax in axes.flat[len(ks):]:
        ax.axis("off")
    free = matplotlib.transforms.Bbox.union([a.get_position() for a in axes.flat[len(ks):]])
    T.legend(fig_, ["this", ("stoch", deac), ("maxent", stored)], loc="center", ncol=1, labelspacing=0.7,
             note=r"numbers: fit to the bins, $\chi^2/$target", bbox_to_anchor=(free.x0 + 0.5 * free.width,
                                                                                free.y0 + 0.42 * free.height))
    T.save(fig_, out, "k_points_spectra")

    # 2. the three methods as maps along the path; a momentum that is not there stays blank
    kk = list(range(1, n_momenta(data) + 1))
    blank = np.full(w.shape, np.nan)
    maps = {"poleflow (mean)": np.stack([arrays[k]["mean"][m][st] if k in arrays else blank for k in kk])}
    for key, title in (("deac", deac), ("anacont", stored)):
        sp = [others(data, out, k).get(key) for k in kk]
        if any(v is not None for v in sp):
            maps[title] = np.stack([blank if v is None else np.interp(w, *v) for v in sp])
    fig_, axes = plt.subplots(1, len(maps), figsize=(T.WIDTH, 2.45), sharey=True, squeeze=False)
    fig_.subplots_adjust(left=0.065, right=0.905, bottom=0.165, top=0.91, wspace=0.07)
    vmax = float(np.nanpercentile(np.concatenate([v.ravel() for v in maps.values()]), 99.5))
    for i, (ax, (title, img)) in enumerate(zip(axes[0], maps.items())):
        im = ax.pcolormesh(kk, w, img.T, shading="nearest", cmap="magma", vmin=0, vmax=vmax, rasterized=True)
        ax.set_xticks(**ticks)
        ax.set_title(title)
        ax.set_xlabel(path)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(4))
        ax.text(0.03, 0.965, T.bold(f"({'abc'[i]})"), transform=ax.transAxes, fontsize=9, va="top", color="white")
    axes[0, 0].set_ylabel(T.W_LABEL)
    box = axes[0, -1].get_position()
    cb = fig_.colorbar(im, cax=fig_.add_axes([box.x1 + 0.012, box.y0, 0.013, box.height]))
    cb.set_label(r"$A(k,\omega)$")
    cb.outline.set_linewidth(0.5)
    fig_.savefig(out / "k_points_map.pdf", dpi=400)
    plt.close(fig_)
    print(f"-> {out / 'k_points_map'}.pdf")

    # 3. fit of each method to the bins, and the distances between the methods, by momentum
    kk = [k for k in ks if k > 0]
    package = dict(color="#8a8f98", lw=1.0, ls=(0, (1, 1.4)))
    mark = dict(marker="o", ms=2.2, mew=0)
    style = {"report": {**T.STYLE["this"], "lw": 1.3}, "deac": T.STYLE["stoch"], "anacont": T.STYLE["maxent"],
             "maxent": package}
    label = {"report": "poleflow (median sample)", "deac": deac, "anacont": stored + ", as stored with the data",
             "maxent": stored + ", settings of this package"}
    fig_, (a0, a1, a2) = plt.subplots(1, 3, figsize=(T.WIDTH, 2.6))
    fig_.subplots_adjust(left=0.07, right=0.99, bottom=0.155, top=0.745, wspace=0.3)
    shown = []
    for key, ax, what in (("chi2", a0, r"$\chi^2/$target, covariance of the bins"),
                          ("chi2_plain", a1, "Mean squared residual, plain error bars")):
        for n in ("maxent", "anacont", "deac", "report"):
            v = np.array([(rows[k].get(key) if n == "report" else rows[k]["methods"].get(n, {}).get(key)) or np.nan
                          for k in kk], float)
            if np.isfinite(v).any():
                ax.plot(kk, v, **style[n], **mark)
                shown.append(n)
        ax.axhline(1.0, color=T.INK, lw=0.5, zorder=1)
        ax.set_yscale("log")
        ax.set_title(what)
    order = [n for n in ("report", "deac", "anacont", "maxent") if n in shown]
    fig_.legend([Line2D([], [], **{q: v for q, v in style[n].items() if q != "zorder"}, **mark) for n in order],
                [label[n] for n in order], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    pairs = (("report_deac", "poleflow to " + deac, {**T.STYLE["stoch"], "lw": 1.1}),
             ("report_anacont", "poleflow to MaxEnt, stored", T.STYLE["maxent"]),
             ("report_maxent", "poleflow to MaxEnt, package", package),
             ("anacont_deac", "MaxEnt, stored, to " + deac, dict(color=T.INK, lw=0.8, ls=(0, (3, 1, 1, 1)))))
    for key, lab_, sty in pairs:
        v = np.array([rows[k]["w1"].get(key, np.nan) for k in kk], float)
        if np.isfinite(v).any():
            a2.plot(kk, v, label=lab_, **sty, **mark)
    a2.set_title(r"Distance between methods, $W_1$")
    a2.set_ylim(0, 1.75 * a2.get_ylim()[1])
    a2.legend(loc="upper left", bbox_to_anchor=(0.1, 1.0), fontsize=7, labelspacing=0.15, borderaxespad=0.2)
    for i, ax in enumerate((a0, a1, a2)):
        ax.set_xticks(**ticks)
        ax.set_xlabel(path)
        ax.text(0.03, 0.965, T.bold(f"({'abc'[i]})"), transform=ax.transAxes, fontsize=9, va="top")
    T.save(fig_, out, "k_points_fit")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "run":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3)))
        run(a[2], a[3], a[4], *(int(v) for v in a[5:7]))
    elif a[1] == "score":
        score(a[2], a[3])
    elif a[1] == "fig":
        fig(a[2], a[3])
