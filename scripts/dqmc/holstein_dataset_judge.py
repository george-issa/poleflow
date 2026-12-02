"""The Holstein DQMC dataset through the report, next to the SmoQyDEAC spectra that come with it.

The dataset (`for_george_ac.jld2`, `george_DOS.jld2`, `key.txt` beside them)
holds 400 bins of the local G(tau) of the Holstein model for 6 couplings, 20
fillings, 4 phonon frequencies and 16 temperatures (beta = 5 to 20,
dtau = 0.1), and a SmoQyDEAC continuation of the 384 cells at half filling.
None of these spectra has a known answer: the SmoQyDEAC spectrum is another
continuation of the same bins, not the truth.  So this judge does not score
an error.  For every cell with a SmoQyDEAC spectrum it records

  - how well each of the three spectra (the report's samples, SmoQyDEAC,
    MaxEnt) fits the bins, in the report's own measure;
  - the weight each puts in the report's windows, and whether the weights of
    SmoQyDEAC and MaxEnt are inside the range the data alone allow (a
    spectrum outside it does not fit the bins within the error bars) and
    inside the report's posterior intervals;
  - the distance between the three (area between cumulative weights);
  - the warnings of the report.

    python scripts/dqmc/holstein_dataset_judge.py run OUT FLOW [SHARD NSHARDS]
    python scripts/dqmc/holstein_dataset_judge.py shown OUT FLOW
    python scripts/dqmc/holstein_dataset_judge.py fig OUT

`run` writes OUT/cells[.shardK].json and .npz (the curves); `fig` writes
OUT/holstein_dataset.{json,png} and OUT/holstein_dataset_spectra.png.
`shown` recomputes the curves of the cells that the grid of spectra draws
(same bins, same samples) into OUT/shown.npz, which `fig` prefers.  The curve
drawn for the report is `PosteriorReport.curve`, the mean of the samples: it
carries the whole weight, and the median at each frequency does not.
A spectrum given on a grid is read as its own solver reads it: weight
A(omega_j) d omega at every grid point.
"""
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

import numpy as np
import torch

S = int(os.environ.get("JUDGE_SAMPLES", 64))
WG = np.linspace(-15.0, 15.0, 3001)
DW = WG[1] - WG[0]
BLUE, GREY, INK, ORANGE = "#2a78d6", "#9aa0a6", "#0b0b0b", "#eb6834"


def paths():
    from poleflow.paths import data_path
    d = data_path("datasets", "real", "gIssa")
    return str(d / "for_george_ac.jld2"), str(d / "george_DOS.jld2")


def cells():
    """The 384 cells with a SmoQyDEAC spectrum (half filling), in a fixed shuffled order."""
    from poleflow.data.readers import gissa_cube_axes
    ax = gissa_cube_axes()
    all_ = [(lam, om, b) for lam in ax["lam"] for om in ax["omega"] for b in ax["beta"]]
    order = np.random.default_rng(0).permutation(len(all_))
    return [all_[i] for i in order]


def comb(omega, A):
    """Grid spectrum as lines: positions and weights, normalised."""
    w = np.asarray(A, float) * np.gradient(np.asarray(omega, float))
    return np.asarray(omega, float), w / w.sum()


def cumulative(e, w):
    return np.concatenate([[0.0], np.cumsum(w)])[np.searchsorted(e, WG, side="right")]


def fit_of_G(Gm, mg, cov):
    """Fit of G(tau) on the fitted time slices, ``(..., n)``: chi2 / target in the report's measure
    (residuals whitened with the covariance of the bins), the mean squared residual in plain
    error bars (no covariance; 1 = at the noise), and the largest whitened residual."""
    sl = cov["slices"]
    d = (Gm - mg.mean.double()[sl]) / (cov["sigma"].double() / math.sqrt(mg.n_bins))
    r = d @ cov["inv_sqrt_R"].double().T
    target = mg.calibration(cov["min_eigenvalue"], method=cov["method"])["chi2_target"]
    return ((r ** 2).mean(-1) / target).numpy(), (d ** 2).mean(-1).numpy(), r.abs().amax(-1).numpy()


def fit_of(e, w, mg, cov):
    """:func:`fit_of_G` for a line spectrum (positions, weights)."""
    from poleflow.physics.kernel import fermi_kernel
    x = mg.x.double()[cov["slices"]]
    K = fermi_kernel(x.reshape(1, -1), torch.tensor(e * mg.beta).reshape(-1, 1))       # (lines, tau)
    Gm = float(mg.mean[0] + mg.mean[-1]) * (torch.tensor(w).reshape(1, -1) @ K)[0]
    return tuple(float(v) for v in fit_of_G(Gm, mg, cov))


def fit_of_samples(p, mg, cov):
    """Medians of :func:`fit_of_G` over the accepted pole sets (physical units)."""
    from poleflow.physics import PoleGreens, SpectralQuadrature
    from poleflow.physics.poles import PoleSet
    b = mg.beta
    g = p.gamma.double() * b
    kw = {"gamma_min": float(g[g > 0].min())} if (g > 0).any() else {}
    quad = SpectralQuadrature.for_beta(float(b), dtype=torch.float64, **kw)
    Gm = PoleGreens(quad).forward(PoleSet(p.eps.double() * b, g, p.a.double(), p.b.double()),
                                  mg.x.double()[cov["slices"]])
    Gm = Gm * float(mg.mean[0] + mg.mean[-1]) / p.a.double().sum(-1, keepdim=True)
    return tuple(float(np.median(v)) for v in fit_of_G(Gm, mg, cov))


def run(out, flow_path, shard=0, nshards=1):
    from poleflow.benchmark import run_maxent
    from poleflow.data.readers import read_gissa_cube
    from poleflow.models.flow import load_flow
    from poleflow.physics.poles import cumulative_from_poles
    from poleflow.posterior import continue_measured
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ac, dos = paths()
    flow = load_flow(flow_path).eval()
    tag = "cells" + (f".shard{shard}" if nshards > 1 else "")
    rows, curves = [], {}
    if (out / f"{tag}.json").exists():                           # go on from an interrupted run
        rows = json.load(open(out / f"{tag}.json"))["rows"]
        with np.load(out / f"{tag}.npz") as z:
            curves = {k: z[k] for k in z.files}
    done = {r["index"] for r in rows}
    for i, (lam, om, beta) in enumerate(cells()):
        if i % nshards != shard or i in done:
            continue
        mg = read_gissa_cube(ac, beta=beta, omega=om, n=1.0, lam=lam, dos_path=dos)
        if mg.reference is None:
            continue
        t0 = time.time()
        try:
            rep = continue_measured(flow, mg, omega=WG, n_samples=S, generator=torch.Generator().manual_seed(9))
        except Exception as e:                                   # a failure is a result too
            rows.append({"index": i, "lam": lam, "omega": om, "beta": beta, "error": f"{type(e).__name__}: {e}"})
            print(f"#{i:3d} lambda {lam:g} Omega {om:g} beta {beta:g}: {rows[-1]['error'][:90]}", flush=True)
            continue
        seconds = time.time() - t0
        cov = mg.covariance(1e-10, method="structured")
        ref = comb(*(t.double().numpy() for t in mg.reference))
        try:                                                     # MaxEnt does not always converge here
            me = run_maxent(mg, min_eigenvalue=1e-10)
            if not np.isfinite(me.A).all() or me.A.sum() <= 0:
                raise RuntimeError("MaxEnt returned a spectrum that is not finite")
            mxe, me_error = comb(me.omega, me.A), None
        except Exception as e:
            me, mxe, me_error = None, None, f"{type(e).__name__}: {e}"[:200]
        p = rep.poles
        cdf = cumulative_from_poles(p.eps.double(), p.gamma.double(), p.a.double(), p.b.double(), torch.tensor(WG))
        cdf = (cdf / p.a.double().sum(-1, keepdim=True)).mean(0).numpy()
        c_ref, c_me = cumulative(*ref), (cumulative(*mxe) if mxe else None)
        reso, wins = rep.resolution, [tuple(r["window"]) for r in rep.resolved]
        sharp = [tuple(r["window"]) for r in rep.windows]
        in_sharp = lambda e, w: [float(w[(e >= lo) & (e < hi)].sum()) for lo, hi in sharp]
        d = rep.diagnostics
        chi_ref, plain_ref, z_ref = fit_of(*ref, mg, cov)
        chi_me, plain_me, z_me = fit_of(*mxe, mg, cov) if mxe else (None, None, None)
        try:
            chi_s, plain_s, z_s = fit_of_samples(p, mg, cov)
        except Exception as e:
            chi_s = plain_s = z_s = None
            print(f"   (fit of the samples not recomputed: {type(e).__name__}: {e})"[:160], flush=True)
        row = {"index": i, "lam": lam, "omega": om, "beta": beta, "n_bins": mg.n_bins, "n_tau": int(mg.n_tau),
               "seconds": seconds, "accepted": d["accepted_fraction"],
               "relative_error_bar": d.get("relative_error_bar"), "bins": d.get("bins"),
               "line_shape": bool(d.get("line_shape_readings")), "line_fit": bool(d.get("line_fit")),
               "warnings": list(rep.warnings), "resolution": reso.describe(),
               "chi2": {"samples_median": float(np.median(rep.chi2) / rep.chi2_target) if len(rep.chi2) else None,
                        "deac": chi_ref, "maxent": chi_me,
                        "maxent_own": float(me.meta.get("internal_chi2", float("nan"))) if me else None},
               "maxent_error": me_error,
               "chi2_plain": {"samples_median": plain_s, "deac": plain_ref, "maxent": plain_me},
               "chi2_recomputed_samples": chi_s,
               "largest_residual": {"samples_median": z_s, "deac": z_ref, "maxent": z_me},
               "resolved": {"edges": [hi for _, hi in wins[:-1]],
                            "reported": [[r["q05"], r["q25"], r["q75"], r["q95"]] for r in rep.resolved],
                            "range": [[r["lo"], r["hi"]] for r in rep.resolved],
                            "mean": [r["mean"] for r in rep.resolved],
                            "deac": reso.weights_of_lines(*ref, wins).tolist(),
                            "maxent": reso.weights_of_lines(*mxe, wins).tolist() if mxe else None},
               "sharp": {"reported": [[r["q05"], r["q25"], r["q75"], r["q95"]] for r in rep.windows],
                         "range": [[r["lo"], r["hi"]] for r in rep.windows],
                         "mean": [r["mean"] for r in rep.windows],
                         "deac": in_sharp(*ref), "maxent": in_sharp(*mxe) if mxe else None},
               "w1": {"report_deac": float(np.abs(cdf - c_ref).sum() * DW),
                      "report_maxent": float(np.abs(cdf - c_me).sum() * DW) if mxe else None,
                      "maxent_deac": float(np.abs(c_me - c_ref).sum() * DW) if mxe else None}}
        rows.append(row)
        st = slice(None, None, 5)
        cv = rep.curve()
        curves[f"c{i}"] = np.stack([cv["q05"][st], cv["mean"][st], cv["q95"][st],
                                    np.interp(WG[st], mg.reference[0].double().numpy(), mg.reference[1].double().numpy()),
                                    np.interp(WG[st], me.omega, me.A) if mxe else np.full(WG[st].shape, np.nan)]
                                   ).astype(np.float32)
        r_, q, rg = row["resolved"], np.array(row["resolved"]["reported"]), np.array(row["resolved"]["range"])
        ok = np.isfinite(rg).all(1)
        ins = lambda v, lo, hi: int(((lo - 1e-6 <= np.array(v)) & (np.array(v) <= hi + 1e-6)).sum())
        fit = row["chi2"]["samples_median"]
        print(f"#{i:3d} lambda {lam:g} Omega {om:g} beta {beta:g}: fit {fit if fit is None else round(fit, 2)} "
              f"(DEAC {chi_ref:.2f}, MaxEnt {chi_me if chi_me is None else round(chi_me, 2)}) | DEAC inside the "
              f"data-alone range {ins(np.array(r_['deac'])[ok], rg[ok, 0], rg[ok, 1])}/{int(ok.sum())}, inside the "
              f"90% interval {ins(r_['deac'], q[:, 0], q[:, 3])}/{len(q)} | W1 to DEAC {row['w1']['report_deac']:.3f} "
              f"| accepted {row['accepted']:.0%}, {len(rep.warnings)} warnings"
              + (" | MaxEnt failed" if mxe is None else "") + f" | {seconds:.0f}s", flush=True)
        with open(out / f"{tag}.json", "w") as fh:
            json.dump({"flow": flow_path, "samples": S, "rows": rows}, fh, default=float)
        np.savez_compressed(out / f"{tag}.npz", **curves)
    print(f"-> {out / tag}.json")


def load(out):
    rows, curves = [], {}
    for f in sorted(Path(out).glob("cells*.json")):
        rows += json.load(open(f))["rows"]
        with np.load(str(f)[:-5] + ".npz") as z:
            curves.update({k: z[k] for k in z.files})
    if (Path(out) / "shown.npz").exists():                       # the drawn cells, recomputed
        with np.load(Path(out) / "shown.npz") as z:
            curves.update({k: z[k] for k in z.files})
    return rows, curves


SHOW_L, SHOW_B, SHOW_OM = (0.125, 0.3, 0.35, 0.375), (5.0, 10.0, 15.0, 20.0), 1.0


def shown(out, flow_path):
    """The curves of the cells the grid of spectra draws, again, as `PosteriorReport.curve`."""
    from poleflow.data.readers import read_gissa_cube
    from poleflow.models.flow import load_flow
    from poleflow.posterior import continue_measured
    out = Path(out)
    ac, dos = paths()
    flow = load_flow(flow_path).eval()
    rows, old = load(out)
    done = {r["index"] for r in rows if "error" not in r}
    new = {}
    for i, (lam, om, beta) in enumerate(cells()):
        if om != SHOW_OM or lam not in SHOW_L or beta not in SHOW_B or i not in done:
            continue
        mg = read_gissa_cube(ac, beta=beta, omega=om, n=1.0, lam=lam, dos_path=dos)
        rep = continue_measured(flow, mg, omega=WG, n_samples=S, generator=torch.Generator().manual_seed(9))
        cv, st = rep.curve(), slice(None, None, 5)
        new[f"c{i}"] = np.stack([cv["q05"][st], cv["mean"][st], cv["q95"][st], old[f"c{i}"][3], old[f"c{i}"][4]]
                                ).astype(np.float32)
        print(f"#{i:3d} lambda {lam:g} beta {beta:g}: area under the curve {np.trapezoid(cv['mean'], WG):.3f}, "
              f"under the median at each frequency {np.trapezoid(rep.band['q50'], WG):.3f}", flush=True)
        np.savez_compressed(out / "shown.npz", **new)


def tally(rows):
    """Shares over windows: SmoQyDEAC's and MaxEnt's weights inside the data-alone range and inside
    the posterior intervals, for the resolution-matched and the sharp windows."""
    res = {}
    for kind in ("resolved", "sharp"):
        a = {k: [] for k in ("deac_range", "maxent_range", "deac_50", "deac_90", "maxent_50", "maxent_90", "mean_range",
                             "range_width", "width_90", "deac_off", "maxent_off")}
        for r in rows:
            w = r[kind]
            q, rg = np.array(w["reported"]), np.array(w["range"])
            ok = np.isfinite(rg).all(1)
            for name in ("deac", "maxent"):
                if w[name] is None:
                    continue
                v = np.array(w[name])
                a[f"{name}_range"] += list((rg[ok, 0] - 1e-6 <= v[ok]) & (v[ok] <= rg[ok, 1] + 1e-6))
                a[f"{name}_50"] += list((q[:, 1] - 1e-6 <= v) & (v <= q[:, 2] + 1e-6))
                a[f"{name}_90"] += list((q[:, 0] - 1e-6 <= v) & (v <= q[:, 3] + 1e-6))
                a[f"{name}_off"] += list(np.maximum(rg[ok, 0] - v[ok], v[ok] - rg[ok, 1]).clip(0))
            m = np.array(w["mean"])
            a["mean_range"] += list((rg[ok, 0] - 1e-6 <= m[ok]) & (m[ok] <= rg[ok, 1] + 1e-6))
            a["range_width"] += list(rg[ok, 1] - rg[ok, 0])
            a["width_90"] += list(q[:, 3] - q[:, 0])
        res[kind] = {"windows": len(a["deac_90"]), "windows_with_range": len(a["deac_range"]),
                     **{k: float(np.mean(v)) for k, v in a.items() if not k.endswith("_off")},
                     **{k + "_largest": float(np.max(v)) for k, v in a.items() if k.endswith("_off")}}
    return res


def fig(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    rows, curves = load(out)
    failed = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    betas = sorted({r["beta"] for r in rows})
    lams = sorted({r["lam"] for r in rows})
    # cells the report itself calls usable: bins not flagged, and at least half of the samples fit
    usable = [r for r in rows if r["accepted"] >= 0.5 and not any("far from Gaussian" in w for w in r["warnings"])]
    res = {"cells": len(rows), "failed": len(failed), "all": tally(rows),
           "usable": dict(tally(usable), cells=len(usable)) if usable else None,
           "by_beta": {f"{b:g}": tally([r for r in rows if r["beta"] == b]) for b in betas},
           "by_lambda": {f"{l:g}": tally([r for r in rows if r["lam"] == l]) for l in lams}}
    num = lambda v: np.array([np.nan if x is None else x for x in v], float)
    chi = {k: num([r["chi2"][k] for r in rows]) for k in ("samples_median", "deac", "maxent")}
    zmax = {k: num([r["largest_residual"][k] for r in rows]) for k in ("deac", "maxent")}
    w1 = {k: num([r["w1"][k] for r in rows]) for k in ("report_deac", "report_maxent", "maxent_deac")}
    heavy = np.array([(r["bins"] or {}).get("heavy_share", np.nan) for r in rows])
    warned = np.array([len(r["warnings"]) > 0 for r in rows])
    kinds = {}
    for r in rows:
        for w in r["warnings"]:
            key = ("bins far from Gaussian" if "far from Gaussian" in w else
                   "no non-negative spectrum fits" if "no non-negative spectrum" in w else
                   "narrow features" if ("minimum width" in w or "narrower" in w or "zero-width" in w) else
                   "error bars below systematic errors" if "Systematic" in w else
                   "range not computed" if "could not be computed" in w else
                   "outside the data-alone range" if "do not use this window" in w else "other")
            kinds[key] = kinds.get(key, 0) + 1
    plain = {k: num([(r.get("chi2_plain") or {}).get(k) for r in rows]) for k in ("samples_median", "deac", "maxent")}
    in_use = np.array([r in usable for r in rows])
    res.update(chi2_plain_median={k: float(np.nanmedian(v)) for k, v in plain.items()},
               chi2_median_usable={k: float(np.nanmedian(v[in_use])) for k, v in chi.items()} if usable else None,
               chi2_plain_median_usable={k: float(np.nanmedian(v[in_use])) for k, v in plain.items()} if usable else None,
               usable_by_lambda={f"{l:g}": [int(sum(r["lam"] == l for r in usable)), int(sum(r["lam"] == l for r in rows))] for l in lams},
               usable_by_beta={f"{b:g}": [int(sum(r["beta"] == b for r in usable)), int(sum(r["beta"] == b for r in rows))] for b in betas},
               chi2_median={k: float(np.nanmedian(v)) for k, v in chi.items()},
               chi2_above_2={k: int((v > 2).sum()) for k, v in chi.items()},
               largest_residual_median={k: float(np.nanmedian(v)) for k, v in zmax.items()},
               w1_median={k: float(np.nanmedian(v)) for k, v in w1.items()},
               maxent_failed=int(sum(r.get("maxent_error") is not None for r in rows)),
               accepted_median=float(np.median([r["accepted"] for r in rows])),
               accepted_below_half=int(sum(r["accepted"] < 0.5 for r in rows)),
               relative_error_bar=[float(np.min([r["relative_error_bar"] for r in rows])),
                                   float(np.median([r["relative_error_bar"] for r in rows])),
                                   float(np.max([r["relative_error_bar"] for r in rows]))],
               heavy_share_median=float(np.nanmedian(heavy)), cells_with_warnings=int(warned.sum()),
               warnings=kinds, narrow_flagged=int(sum(r["line_shape"] or r["line_fit"] for r in rows)),
               seconds_median=float(np.median([r["seconds"] for r in rows])))
    with open(out / "holstein_dataset.json", "w") as fh:
        json.dump(res, fh, indent=1)
    a = res["all"]["resolved"]
    print(f"{len(rows)} cells ({len(failed)} failed); relative error bar {res['relative_error_bar'][0]:.0e} to "
          f"{res['relative_error_bar'][2]:.0e} (median {res['relative_error_bar'][1]:.0e})")
    print("fit to the bins, chi2 / target (median; cells above 2): " + ", ".join(
        f"{n} {res['chi2_median'][k]:.2f} ({res['chi2_above_2'][k]})"
        for n, k in (("report's samples", "samples_median"), ("SmoQyDEAC", "deac"), ("MaxEnt", "maxent"))))
    print("the same with plain error bars, no covariance (median): " + ", ".join(
        f"{n} {res['chi2_plain_median'][k]:.2f}"
        for n, k in (("report's samples", "samples_median"), ("SmoQyDEAC", "deac"), ("MaxEnt", "maxent"))))
    if usable:
        print(f"usable cells (bins not flagged, at least half of the samples fit): {len(usable)}; by lambda "
              f"{res['usable_by_lambda']}; by beta {res['usable_by_beta']}")
        print("  fit, chi2 / target (median): " + ", ".join(
            f"{n} {res['chi2_median_usable'][k]:.2f} (plain {res['chi2_plain_median_usable'][k]:.2f})"
            for n, k in (("report's samples", "samples_median"), ("SmoQyDEAC", "deac"), ("MaxEnt", "maxent"))))
    for scope, kind in (("all", "resolved"), ("all", "sharp")) + ((("usable", "resolved"), ("usable", "sharp")) if usable else ()):
        t = res[scope][kind]
        print(f"[{scope} cells] {kind} windows ({t['windows']}): inside the data-alone range: SmoQyDEAC {t['deac_range']:.3f} "
              f"(largest distance outside {t['deac_off_largest']:.4f}), MaxEnt {t['maxent_range']:.3f} "
              f"({t['maxent_off_largest']:.4f}), posterior mean {t['mean_range']:.3f}; inside the posterior 50% / 90% "
              f"interval: SmoQyDEAC {t['deac_50']:.2f} / {t['deac_90']:.2f}, MaxEnt {t['maxent_50']:.2f} / "
              f"{t['maxent_90']:.2f}; widths: data alone {t['range_width']:.4f}, posterior 90% {t['width_90']:.4f}")
    print("area between cumulative weights (median): report to SmoQyDEAC "
          f"{res['w1_median']['report_deac']:.3f}, report to MaxEnt {res['w1_median']['report_maxent']:.3f}, "
          f"MaxEnt to SmoQyDEAC {res['w1_median']['maxent_deac']:.3f}")
    print(f"accepted (median) {res['accepted_median']:.0%}, below half on {res['accepted_below_half']} cells; "
          f"warnings on {res['cells_with_warnings']} cells; number of warnings by kind: {kinds}")

    f, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    ax = axes[0, 0]
    edges = np.logspace(-1, 2.5, 50)
    for k, col, lab in (("samples_median", BLUE, "report's samples (median)"), ("deac", INK, "SmoQyDEAC"),
                        ("maxent", GREY, "MaxEnt")):
        ax.hist(np.clip(chi[k][np.isfinite(chi[k])], edges[0], edges[-1]), bins=edges, histtype="step", color=col, lw=1.5, label=lab)
    ax.axvline(1.0, color=INK, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\chi^2$ / target against the bins (1 = as good as the noise allows)")
    ax.set_ylabel("cells")
    ax.set_title("fit to the bins", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5)
    for ax, key, ttl in ((axes[0, 1], "range", "weight inside the range the data alone allow\n(resolution-matched "
                                               "windows; share of windows)"),
                         (axes[0, 2], "90", "weight inside the report's 90% interval\n(resolution-matched windows; "
                                            "share of windows)")):
        for name, col, lab in (("deac", INK, "SmoQyDEAC"), ("maxent", GREY, "MaxEnt")):
            ax.plot(betas, [res["by_beta"][f"{b:g}"]["resolved"][f"{name}_{key}"] for b in betas], color=col,
                    marker="o", ms=4, lw=1.5, label=lab)
        if key == "range":
            ax.plot(betas, [res["by_beta"][f"{b:g}"]["resolved"]["mean_range"] for b in betas], color=BLUE,
                    marker="o", ms=4, lw=1.5, label="report's posterior mean")
        ax.set_ylim(0, 1.03)
        ax.set_xlabel(r"$\beta$")
        ax.set_title(ttl, fontsize=10)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax = axes[1, 0]
    x = np.arange(len(lams))
    for j, (k, col, lab) in enumerate((("report_deac", BLUE, "report to SmoQyDEAC"),
                                       ("maxent_deac", GREY, "MaxEnt to SmoQyDEAC"),
                                       ("report_maxent", ORANGE, "report to MaxEnt"))):
        med = [np.nanmedian(w1[k][[r["lam"] == l for r in rows]]) for l in lams]
        ax.bar(x + 0.27 * (j - 1), med, 0.25, color=col, label=lab)
    ax.set_xticks(x, [f"{l:g}" for l in lams])
    ax.set_xlabel(r"coupling $\lambda$")
    ax.set_title("area between cumulative weights (median over cells)", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1, 1]
    for name, col, lab in (("deac", INK, "SmoQyDEAC"), ("maxent", GREY, "MaxEnt")):
        ax.scatter(chi[name], zmax[name], s=9, color=col, alpha=0.6, label=lab)
    ax.axhline(4.06, color=INK, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\chi^2$ / target")
    ax.set_ylabel("largest residual, in error bars")
    ax.set_title("how far each spectrum is from the bins at its worst time point\n(dashed: about where the "
                 "data-alone range stops)", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1, 2]
    t = res["all"]
    lab = ["resolution-matched", "sharp"]
    ax.bar(np.arange(2) - 0.2, [t["resolved"]["range_width"], t["sharp"]["range_width"]], 0.38, color="#d9d8d3",
           label="allowed by the data alone")
    ax.bar(np.arange(2) + 0.2, [t["resolved"]["width_90"], t["sharp"]["width_90"]], 0.38, color=BLUE,
           label="posterior 90% interval")
    ax.set_xticks(np.arange(2), lab)
    ax.set_title("mean width of the two statements per window", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5)
    for ax in axes.ravel():
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    f.suptitle(f"Holstein DQMC dataset, half filling: {len(rows)} cells (6 couplings, 4 phonon frequencies, "
               r"$\beta$ = 5 to 20, 400 bins each).  No known answer: SmoQyDEAC and MaxEnt are other continuations "
               "of the same bins", fontsize=10.5)
    f.savefig(out / "holstein_dataset.png", dpi=150)

    # spectra: a grid of cells at one phonon frequency
    by = {(r["lam"], r["omega"], r["beta"]): r for r in rows}
    show_l = [l for l in SHOW_L if l in lams]
    show_b = [b for b in SHOW_B if b in betas]
    om0 = SHOW_OM
    if not any((l, om0, b) in by for l in show_l for b in show_b):
        print(f"-> {out}/holstein_dataset.png, holstein_dataset.json (no cells for the grid of spectra yet)")
        return
    f, axes = plt.subplots(len(show_b), len(show_l), figsize=(4.3 * len(show_l), 2.9 * len(show_b)), squeeze=False,
                           constrained_layout=True)
    wg = WG[::5]
    m = np.abs(wg) <= 6
    for i, b in enumerate(show_b):
        for j, l in enumerate(show_l):
            ax = axes[i, j]
            r = by.get((l, om0, b))
            if r is None:
                ax.set_axis_off()
                continue
            q05, mean, q95, ref, me = curves[f"c{r['index']}"]
            ax.fill_between(wg[m], q05[m], q95[m], color=BLUE, alpha=0.25, lw=0)
            ax.plot(wg[m], mean[m], color=BLUE, lw=1.3, label="report: mean of the samples and 90% band")
            ax.plot(wg[m], ref[m], color=INK, lw=1.1, label="SmoQyDEAC")
            ax.plot(wg[m], me[m], color=GREY, lw=1.1, label="MaxEnt")
            ax.set_ylim(0, 1.25 * max(float(ref[m].max()), float(me[m].max()), float(np.quantile(q95[m], 0.98))))
            two = lambda v: "n/a" if v is None else f"{v:.2f}" if v < 100 else f"{v:.0e}"
            ax.set_title(rf"$\lambda$ = {l:g}, $\beta$ = {b:g}: fit {two(r['chi2']['samples_median'])} / "
                         f"{two(r['chi2']['deac'])} / {two(r['chi2']['maxent'])}", fontsize=9)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            if i == len(show_b) - 1:
                ax.set_xlabel(r"$\omega$")
    axes[0, 0].legend(frameon=False, fontsize=7.5)
    f.suptitle(rf"Holstein dataset at $\Omega$ = {om0:g}, half filling.  Titles: $\chi^2$ / target of the report's "
               "samples / SmoQyDEAC / MaxEnt", fontsize=10.5)
    f.savefig(out / "holstein_dataset_spectra.png", dpi=150)
    print(f"-> {out}/holstein_dataset.png, holstein_dataset_spectra.png, holstein_dataset.json")


if __name__ == "__main__":
    if sys.argv[1] == "fig":
        fig(sys.argv[2])
    elif sys.argv[1] == "shown":
        shown(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[2], sys.argv[3], *(int(v) for v in sys.argv[4:6]))
