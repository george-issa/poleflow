"""Real DQMC data with a known answer at every momentum: Hubbard rings and the Holstein dimer.

Reads the momentum-space bins that `hubbard_ring.jl` wrote (SmoQyDQMC), computes
the exact A(k, omega) by exact diagonalisation (one block per number of up and
down electrons, so rings of 6 and 8 sites are within reach; kept beside OUT as
exact_<system>.npz), and for every distinct momentum k = 2 pi m / L, m = 0 ... L / 2,

  1. compares the measured G(k, tau) with the exact one in units of the error bar, and
  2. continues the measured bins with the report, with MaxEnt and, if its spectra
     are there, with SmoQyDEAC, scoring each against the exact cumulative weight.

    python scripts/dqmc/judge_ring_k.py run SIM U FLOW OUT [discrete | gaussian | median_iqr | median_lower]
    python scripts/dqmc/judge_ring_k.py export SIM OUT/bins
    python scripts/dqmc/judge_ring_k.py deac SIM OUT
    python scripts/dqmc/judge_ring_k.py fig OUT

`export` writes the bins as text, one file per momentum, for `k_points_deac.jl`;
its spectra are looked for in OUT/deac (momentum m is its k = m + 1), by `run`
and, for spectra that come later, by `deac`.  `run` writes OUT/ring_k.json and .npz,
`fig` OUT/ring_k.png.  Away from k = pi / 2 the spectrum is on one side of zero
and G(k, tau) falls below its error bar over half of the time slices: the case a
momentum away from the Fermi surface always is.

A folder of `holstein_dimer.jl` is read the same way (U is then not used): its two
momenta are the bonding and the antibonding orbital, G = [G_11 + G_22] / 2 +- G_12
bin by bin, and the exact spectrum is that of the two sites with their phonons.

A folder of `disorder_ring.py` (a ring in random site energies, sampled) is read
the same way: its exact spectrum is smooth and is drawn as a curve.

    python scripts/dqmc/judge_ring_k.py green SIM OUT/green
    python scripts/dqmc/judge_ring_k.py add acflow SIM OUT

`green` writes tau, G and its error bar, one folder per momentum, for
`scripts/acflow/solve.jl`; `add acflow` puts the MaxEnt spectra of ACFlow found in
OUT/acflow/MaxEnt into the stored results, as `deac` does for SmoQyDEAC.
"""
import json
import math
import re
import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

import numpy as np
import torch

WG = np.linspace(-15.0, 15.0, 60001)
DW = WG[1] - WG[0]
BLUE, GREEN, ORANGE, INK, PURPLE = "#2a78d6", "#2e8b57", "#eb6834", "#0b0b0b", "#7b4fb3"


def ring(sim):
    """Number of sites and hopping matrix of a run: a ring, or the dimer (two sites, one bond)."""
    name = os.path.basename(os.path.normpath(sim))
    if name.startswith("holstein_dimer"):
        return 2, np.array([[0.0, -1.0], [-1.0, 0.0]])
    L = int(re.search(r"(?:hubbard|disorder)_ring(\d+)", name).group(1))
    hop = np.zeros((L, L))
    for i in range(L):
        hop[i, (i + 1) % L] = hop[(i + 1) % L, i] = -1.0
    return L, hop


def holstein(sim):
    """(Omega, alpha) of a Holstein dimer run, None for a Hubbard ring."""
    p = re.search(r"holstein_dimer_w([\d.]+)_a([\d.]+)_", os.path.basename(os.path.normpath(sim)))
    return (float(p.group(1)), float(p.group(2))) if p else None


def disorder(sim):
    """The model of a run of `disorder_ring.py` (its model.json), None for a DQMC run."""
    f = Path(sim) / "model.json"
    return json.load(open(f)) if os.path.basename(os.path.normpath(sim)).startswith("disorder_ring") else None


def beta_of(sim):
    from poleflow.data.readers import read_model_params
    return float(disorder(sim)["beta"] if disorder(sim) else read_model_params(sim)["beta"])


def measured(sim, m):
    """The bins of G(k, tau) at momentum 2 pi m / L."""
    from poleflow.data.readers import _read_smoqy_v2_bins, read_model_params, read_smoqy_dir
    from poleflow.data.real import from_bins
    if (dis := disorder(sim)) is not None:
        with np.load(Path(sim) / "bins.npz") as z:
            mg = from_bins(z[f"k{m}"], dis["beta"], includes_endpoints=True, dtype=torch.float64,
                           label=os.path.basename(os.path.normpath(sim)) + f"_k{m}")
        mg.meta.update(**dis, source=sim)
        return mg
    if holstein(sim) is None:
        return read_smoqy_dir(sim, momentum=m)
    b11, b22, b12 = (_read_smoqy_v2_bins(sim, 0, 0, pair) for pair in (0, 1, 2))
    params = read_model_params(sim)
    mg = from_bins(0.5 * (b11 + b22) + (1.0 if m == 0 else -1.0) * b12, params["beta"],
                   includes_endpoints=True, dtype=torch.float64,
                   label=os.path.basename(os.path.normpath(sim)) + ("_bonding" if m == 0 else "_antibonding"))
    mg.meta.update(**params, source=sim, orbital="bonding" if m == 0 else "antibonding")
    return mg


def chemical_potential(sim):
    """mu of a run: the runs have U (n_up - 1/2)(n_dn - 1/2) - mu n, and the folder names mu when it is not zero."""
    mu = re.search(r"_mu(-?[\d.]+)_", os.path.basename(os.path.normpath(sim)))
    return float(mu.group(1)) if mu else 0.0


def exact_spectra(sim, U, out):
    """Exact A(k, omega) at the distinct momenta of the ring, from the file beside OUT if it is there."""
    from poleflow.data.exact_models import DiscreteSpectrum, holstein_cluster, hubbard_sectors
    from poleflow.data.readers import read_model_params
    L, hop = ring(sim)
    if (dis := disorder(sim)) is not None:                   # smooth: a fine histogram kept as lines
        name = os.path.basename(os.path.normpath(sim)).rsplit("_b", 1)[0]
        with np.load(Path(sim).resolve().parent.parent / f"exact_{name}.npz") as z:
            return [DiscreteSpectrum(z[f"e{m}"], z[f"w{m}"], dis["beta"], "disorder_ring", {"L": L, "U": 0.0})
                    for m in range(L // 2 + 1)]
    beta = float(read_model_params(sim)["beta"])
    mu = chemical_potential(sim)
    orbitals = [np.cos(2 * np.pi * m * np.arange(L) / L) for m in range(L // 2 + 1)]
    if (ph := holstein(sim)) is not None:
        f = Path(out).resolve().parent / f"exact_holstein_dimer_w{ph[0]:g}_a{ph[1]:g}_mu{mu:g}_b{beta:g}.npz"
    else:
        f = Path(out).resolve().parent / (f"exact_ring{L}_U{U:g}_b{beta:g}.npz" if mu == 0 else
                                          f"exact_ring{L}_U{U:g}_mu{mu:g}_b{beta:g}.npz")
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        if ph is not None:                                   # alpha X (n - 1) with X = (b + b^dagger) / sqrt(2 Omega)
            S = holstein_cluster(hop, ph[0], ph[1] / math.sqrt(2.0 * ph[0]), mu, beta, orbitals, n_boson=24)
        else:
            S = hubbard_sectors(hop, U, mu + U / 2.0, beta, orbitals)
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.npz")
        np.savez_compressed(tmp, **{f"e{m}": q.energies for m, q in enumerate(S)},
                            **{f"w{m}": q.weights for m, q in enumerate(S)})
        os.replace(tmp, f)
    with np.load(f) as z:
        return [DiscreteSpectrum(z[f"e{m}"], z[f"w{m}"], beta, "holstein_dimer" if ph else "hubbard_ring",
                                 {"L": L, "U": U})
                for m in range(L // 2 + 1)]


def cdf_lines(s, omega):
    """Cumulative weight of a line spectrum on a grid; thousands of lines are no load."""
    order = np.argsort(s.energies)
    c = np.concatenate([[0.0], np.cumsum(s.weights[order])])
    return c[np.searchsorted(s.energies[order], omega, side="right")]


def moments(omega, A):
    """Share of the weight below zero and the first moment of a curve on the grid."""
    c = np.cumsum(A) * DW
    return float(np.interp(0.0, omega, c) / c[-1]), float((A * omega).sum() * DW / c[-1])


def export(sim, folder):
    L, _ = ring(sim)
    Path(folder).mkdir(parents=True, exist_ok=True)
    for m in range(L // 2 + 1):
        b = measured(sim, m).bins.double().numpy()
        np.savetxt(Path(folder) / f"G_k{m + 1}.txt", b, fmt="%.17g")
    print(f"-> {folder}: G_k1.txt ... G_k{L // 2 + 1}.txt, {b.shape[0]} bins, {b.shape[1]} slices each")


def green(sim, folder):
    """tau, G and the error bar of the mean, one folder per momentum, for scripts/acflow/solve.jl."""
    L, _ = ring(sim)
    for m in range(L // 2 + 1):
        mg = measured(sim, m)
        x = mg.x.double().numpy() * mg.beta
        sem = (mg.sigma / math.sqrt(mg.n_bins)).double().numpy()
        d = Path(folder) / f"k{m + 1}"
        d.mkdir(parents=True, exist_ok=True)
        np.savetxt(d / "green.txt", np.column_stack([x, mg.mean.double().numpy(), np.maximum(sem, 1e-12)]),
                   fmt="%.17g", header="tau G error_bar")
    print(f"-> {folder}: k1 ... k{L // 2 + 1}, {x.size} slices each")


def deac_spectrum(out, m):
    import h5py
    f = Path(out) / "deac" / f"DEAC_spec_{m + 1}.jld2"
    if not f.exists():
        return None
    with h5py.File(f, "r") as h:
        w = np.asarray(h["ωs"][()], float)
        return w, np.asarray(h["A"][()], float).reshape(-1, w.size)[0]


def acflow_spectrum(out, m):
    f = Path(out) / "acflow" / "MaxEnt" / f"k{m + 1}" / "spectrum.txt"
    if not f.exists():
        return None
    d = np.loadtxt(f)
    return d[:, 0], d[:, 1]


EXTERNAL = {"deac": deac_spectrum, "acflow": acflow_spectrum}


def smooth_curve(exact):
    """The density of a smooth exact spectrum on the grid: its cumulative weight over steps of 0.06."""
    h = 0.03
    return (cdf_lines(exact, WG + h) - cdf_lines(exact, WG - h)) / (2 * h)


def gaussian_bins(mg, exact, seed):
    """Gaussian bins around the exact G(tau), as many as ``mg`` has and with the covariance of its bins.

    Such bins have the error bars and the correlations along tau of the run, no Trotter error and
    no heavy tails: what is left of a miss is the method's, not the data's.
    """
    from poleflow.data.real import MeasuredGreens
    b = mg.bins.double().numpy()
    lam, V = np.linalg.eigh(np.cov(b, rowvar=False))
    z = np.random.default_rng(seed).standard_normal(b.shape)
    new = exact.greens(mg.x.double().numpy()) + z @ (V * np.sqrt(np.clip(lam, 0.0, None))).T
    return MeasuredGreens(bins=torch.tensor(new, dtype=mg.bins.dtype), tau=mg.tau, beta=mg.beta,
                          label=mg.label + "_gaussian", includes_endpoints=mg.includes_endpoints,
                          meta=dict(mg.meta))


def robust_target(mg, rule, n_splits=96, held_out=0.1, seed=0):
    """Fit target and its spread from held-out bins, by the median over the splits.

    As `poleflow.data.noise.cross_validated_calibration`, which takes the mean and the standard
    deviation over the splits: a split whose held-out bins hold an outlier scores far above the
    rest, and with heavy-tailed bins the mean is then many times what the exact G scores.
    ``rule`` "median_iqr": spread from the interquartile range; "median_lower": from the lower half.
    """
    from poleflow.data.noise import structured_shrunk_correlation, whitener
    cov = mg.covariance(1e-10, method="structured")
    sl = cov["slices"]
    X, xd = mg.bins[:, sl].double(), mg.tau[sl].double().reshape(-1)
    N = X.shape[0]
    m = max(1, int(round(held_out * N)))
    g = torch.Generator().manual_seed(seed)
    s_floor = 1e-6 * X.std(0, unbiased=True)
    sc = []
    for _ in range(n_splits):
        perm = torch.randperm(N, generator=g)
        o, rest = X[perm[:m]], X[perm[m:]]
        s, R, _, _ = structured_shrunk_correlation(rest, xd, min_eigenvalue=1e-10)
        d = (o.mean(0) - rest.mean(0)) / torch.maximum(s, s_floor) / math.sqrt(1.0 / m + 1.0 / (N - m))
        sc.append(float(((whitener(R) @ d) ** 2).mean()))
    q25, med, q75 = np.quantile(sc, [0.25, 0.5, 0.75])
    spread = (q75 - q25) / 1.349 / med if rule == "median_iqr" else (med - q25) / 0.6745 / med
    return {"chi2_target": float(med), "chi2_spread": float(max(spread, math.sqrt(2.0 / int(sl.numel()))))}


def run(sim, U, flow_path, out, *extra):
    from poleflow.benchmark import run_maxent
    from poleflow.models.flow import load_flow
    from poleflow.posterior import continue_measured
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kw = {"discrete": True} if "discrete" in extra else {}
    stated = bool(kw)
    flow = load_flow(flow_path).eval()
    L, hop = ring(sim)
    spectra = exact_spectra(sim, U, out)
    rows, arrays = [], {}
    cdf = lambda a: np.cumsum(a) * DW
    tol = 1e-6
    for m in range(L // 2 + 1):
        mg = measured(sim, m)
        beta, N = mg.beta, mg.n_bins
        exact = spectra[m]
        if "gaussian" in extra:
            mg = gaussian_bins(mg, exact, 1000 + m)
        cov = mg.covariance(1e-10, method="structured")
        sl = cov["slices"]
        x = mg.x.double().numpy()
        G_exact = exact.greens(x)
        mean, sem = mg.mean.double().numpy(), (mg.sigma / math.sqrt(N)).double().numpy()
        zsc = (mean - G_exact) / np.maximum(sem, 1e-300)
        d = torch.tensor((G_exact - mean)[sl.numpy()] / (cov["sigma"].double().numpy() / math.sqrt(N)))
        cal = mg.calibration(1e-10, method="structured")
        chi_exact = float(((d @ cov["inv_sqrt_R"].double().T) ** 2).mean() / cal["chi2_target"])
        pin = np.ones(x.size, bool)
        pin[sl.numpy()] = False                                  # slices without variance: not shown
        print(f"k = 2 pi {m}/{L}: {N} bins, beta {beta:g}; G(k, 0) {mean[0]:.4f} (exact {G_exact[0]:.4f}); "
              f"{int((np.abs(mean) > 2 * sem).sum())} of {x.size} slices above 2 sigma; rms z "
              f"{np.sqrt((zsc[~pin] ** 2).mean()):.2f}, chi2 of the exact G / target {chi_exact:.2f}", flush=True)

        for rule in ("median_iqr", "median_lower"):
            if rule in extra:
                kw.update(robust_target(mg, rule))
                print(f"   target by the {rule} rule {kw['chi2_target']:.2f} (now {cal['chi2_target']:.2f}), "
                      f"spread {kw['chi2_spread']:.2f} (now {cal['chi2_spread']:.2f})", flush=True)
        rep = continue_measured(flow, mg, omega=WG, n_samples=200, generator=torch.Generator().manual_seed(9), **kw)
        cv = rep.curve()
        cdf_t = cdf_lines(exact, WG)
        curves = {"report": rep.band["mean"]}
        try:
            me = run_maxent(mg, min_eigenvalue=1e-10)
            curves["maxent"] = np.interp(WG, me.omega, me.A, left=0.0, right=0.0)
        except Exception as e:
            print(f"   MaxEnt failed: {type(e).__name__}: {e}"[:200])
        for n, read in EXTERNAL.items():
            if (dc := read(out, m)) is not None:
                curves[n] = np.interp(WG, *dc, left=0.0, right=0.0)
        w1 = {n: float(np.abs(cdf(a) / cdf(a)[-1] - cdf_t).sum() * DW) for n, a in curves.items()}
        e_, w_ = exact.energies, exact.weights / exact.weights.sum()
        mom = {"exact": [float(w_[e_ < 0].sum()), float((w_ * e_).sum())],
               **{n: list(moments(WG, a)) for n, a in curves.items()}}

        def table(wins, weight_of):
            rows_, ws = [], [tuple(w["window"]) for w in wins]
            t_all = weight_of(ws)
            for w, t in zip(wins, t_all):
                t = float(t)
                r = dict(w, exact=t, inside_50=bool(w["q25"] - tol <= t <= w["q75"] + tol),
                         inside_90=bool(w["q05"] - tol <= t <= w["q95"] + tol))
                if w.get("lo") is not None and w["lo"] == w["lo"]:
                    r["inside_data_alone"] = bool(w["lo"] - tol <= t <= w["hi"] + tol)
                rows_.append(r)
            return rows_

        e, wt = exact.energies, exact.weights / exact.weights.sum()
        soft = table(rep.resolved, lambda ws: rep.resolution.weights_of_lines(e, wt, ws)) if rep.resolved else []
        sharp = table(rep.windows, lambda ws: [wt[(e >= lo) & (e < hi)].sum() for lo, hi in ws])
        hits = lambda t: {k: [int(sum(r.get(k, False) for r in t)), int(sum(k in r for r in t))]
                          for k in ("inside_50", "inside_90", "inside_data_alone")}
        big = exact.weights > 1e-3
        fit = float(np.median(rep.chi2) / rep.chi2_target) if len(rep.chi2) else None
        rows.append({"m": m, "L": L, "U": U, "mu": chemical_potential(sim), "holstein": holstein(sim),
                     "disorder": disorder(sim), "beta": beta, "n_bins": N, "n_tau": int(mg.n_tau),
                     "stated_discrete": stated, "target_rule": next((r for r in ("median_iqr", "median_lower") if r in extra), None), "gaussian_bins": "gaussian" in extra, "G0": float(mean[0]), "G0_exact": float(G_exact[0]),
                     "slices_above_2_sigma": int((np.abs(mean) > 2 * sem).sum()),
                     "z_rms": float(np.sqrt((zsc[~pin] ** 2).mean())), "z_max": float(np.abs(zsc[~pin]).max()),
                     "chi2_exact_over_target": chi_exact,
                     "exact_lines": {"energies": e[big].tolist(), "weights": exact.weights[big].tolist()},
                     "w1": w1, "below_zero_and_first_moment": mom, "accepted": rep.n_accepted, "of": rep.n_samples, "chi2": fit,
                     "warnings": list(rep.warnings), "resolved": soft, "sharp": sharp,
                     "hits_resolved": hits(soft), "hits_sharp": hits(sharp),
                     "largest_error_of_mean": max(abs(r["mean"] - r["exact"]) for r in soft) if soft else None})
        st = slice(None, None, 8)
        arrays.update({f"z{m}": np.where(pin, np.nan, zsc), f"x{m}": x * beta, f"cdf_exact{m}": cdf_t[st],
                       f"q05_{m}": cv["q05"][st], f"q95_{m}": cv["q95"][st], f"mean_{m}": cv["mean"][st]},
                      **{f"{n}_{m}": a[st] for n, a in curves.items()})
        lc, lw = rep.line_cells(400, 8.0)
        arrays[f"lines_e{m}"], arrays[f"lines_w{m}"] = lc, lw
        if disorder(sim) is not None:
            arrays[f"exact_curve{m}"] = smooth_curve(exact)[st]
        hs, hh = rows[-1]["hits_resolved"], rows[-1]["hits_sharp"]
        print(f"   fit {fit if fit is None else round(fit, 2)}, accepted {rep.n_accepted}/{rep.n_samples}, "
              f"{len(rep.warnings)} warnings | W1 to the exact answer {({n: round(v, 4) for n, v in w1.items()})} | "
              f"first table: exact weight inside 50% {hs['inside_50'][0]}/{len(soft)}, 90% "
              f"{hs['inside_90'][0]}/{len(soft)}, data alone {hs['inside_data_alone'][0]}/"
              f"{hs['inside_data_alone'][1]} | sharp edges: 50% {hh['inside_50'][0]}/{len(sharp)}, 90% "
              f"{hh['inside_90'][0]}/{len(sharp)}", flush=True)
        for w in rep.warnings:
            print("   warning:", w[:150])
        json.dump({"sim": sim, "flow": flow_path, "rows": rows}, open(out / "ring_k.json", "w"), indent=1, default=float)
        np.savez_compressed(out / "ring_k.npz", omega=WG[st], **arrays)
    print(f"-> {out}/ring_k.json")


def add_method(sim, out, name="deac"):
    """Put the spectra of SmoQyDEAC (OUT/deac) or ACFlow (OUT/acflow) into the stored results of `run`."""
    out = Path(out)
    res = json.load(open(out / "ring_k.json"))
    with np.load(out / "ring_k.npz") as z:
        arrays = {n: z[n] for n in z.files}
    L, hop = ring(sim)
    spectra = exact_spectra(sim, res["rows"][0]["U"], out)
    for r in res["rows"]:
        m = r["m"]
        if (dc := EXTERNAL[name](out, m)) is None:
            continue
        A = np.interp(WG, *dc, left=0.0, right=0.0)
        c = np.cumsum(A) * DW
        r["w1"][name] = float(np.abs(c / c[-1] - cdf_lines(spectra[m], WG)).sum() * DW)
        r.setdefault("below_zero_and_first_moment", {})[name] = list(moments(WG, A))
        arrays[f"{name}_{m}"] = A[::8]
        print(f"k = 2 pi {m}/{L}: W1 to the exact answer {({n: round(v, 4) for n, v in r['w1'].items()})}")
    json.dump(res, open(out / "ring_k.json", "w"), indent=1, default=float)
    np.savez_compressed(out / "ring_k.npz", **arrays)


def fig(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    rows = json.load(open(out / "ring_k.json"))["rows"]
    with np.load(out / "ring_k.npz") as z:
        a = {n: z[n] for n in z.files}
    w = a["omega"]
    sel = np.abs(w) <= 8
    f, axes = plt.subplots(len(rows), 3, figsize=(17, 3.9 * len(rows)), constrained_layout=True, squeeze=False,
                           gridspec_kw={"width_ratios": [1, 1.6, 1]})
    names = {"report": ("poleflow, mean", BLUE, "-"), "maxent": ("MaxEnt (ana_cont)", GREEN, "--"),
             "acflow": ("MaxEnt (ACFlow)", PURPLE, "-."), "deac": ("SmoQyDEAC", ORANGE, "-")}
    for (a0, a1, a2), r in zip(axes, rows):
        m, L = r["m"], r["L"]
        kname = {0: "0", L // 2: r"\pi"}.get(m, rf"{2 * m}\pi/{L}")
        a0.axhspan(-2, 2, color="#e4e3df", lw=0)
        a0.plot(a[f"x{m}"], a[f"z{m}"], color=INK, lw=1.0)
        a0.set_xlabel(r"$\tau$")
        a0.set_title(f"$k = {kname}$: (measured $-$ exact) / error bar; rms {r['z_rms']:.2f}\n"
                     f"G itself above 2 error bars at {r['slices_above_2_sigma']} of {r['n_tau']} slices", fontsize=9.5)
        a1.fill_between(w[sel], a[f"q05_{m}"][sel], a[f"q95_{m}"][sel], color=BLUE, alpha=0.25, lw=0,
                        label="poleflow, 90% band")
        tops = [a[f"mean_{m}"][sel].max()]
        a1.plot(w[sel], a[f"mean_{m}"][sel], color=BLUE, lw=1.3, label="poleflow, mean")
        for n in ("maxent", "acflow", "deac"):
            if f"{n}_{m}" in a and np.isfinite(a[f"{n}_{m}"]).all():
                a1.plot(w[sel], a[f"{n}_{m}"][sel], color=names[n][1], ls=names[n][2], lw=1.0, label=names[n][0])
                tops.append(a[f"{n}_{m}"][sel].max())
        smooth = f"exact_curve{m}" in a
        if smooth:
            tops.append(a[f"exact_curve{m}"][sel].max())
        top = 1.25 * float(max(tops))
        e, wt = np.array(r["exact_lines"]["energies"]), np.array(r["exact_lines"]["weights"])
        scale = 0.92 * top / wt.max() if wt.size else 0.0
        lc, lw = a[f"lines_e{m}"], a[f"lines_w{m}"]
        if (lw > 1e-3).any() and not smooth:
            a1.vlines(lc[lw > 1e-3], 0, np.minimum(lw[lw > 1e-3] * scale, top), color=BLUE, lw=4.5, alpha=0.5,
                      label="poleflow, zero-width lines (same scale)")
        if smooth:
            a1.plot(w[sel], a[f"exact_curve{m}"][sel], color=INK, lw=1.5, label="exact")
        else:
            a1.vlines(e, 0, wt * scale, color=INK, lw=1.5, label="exact lines (height = weight)")
        a1.set_ylim(-0.03 * top, top)
        a1.set_xlabel(r"$\omega$")
        a1.set_title("$W_1$ to the exact answer: " + ", ".join(
            f"{names[n][0].split(',')[0]} " + (f"{v:.3f}" if np.isfinite(v) else "failed")
            for n, v in r["w1"].items()), fontsize=9.5)
        a1.legend(fontsize=7.5, frameon=False)
        cum = lambda v: np.cumsum(v) / np.cumsum(v)[-1]
        a2.step(w[sel], a[f"cdf_exact{m}"][sel], where="post", color=INK, lw=1.6, label="exact")
        for n in ("report", "maxent", "acflow", "deac"):
            if f"{n}_{m}" in a and np.isfinite(a[f"{n}_{m}"]).all():
                a2.plot(w[sel], cum(a[f"{n}_{m}"])[sel], color=names[n][1], ls=names[n][2], lw=1.2,
                        label=names[n][0])
        hs = r["hits_resolved"]
        a2.set_xlabel(r"$\omega$")
        a2.set_title(f"cumulative weight\nexact weight inside the 90% interval in {hs['inside_90'][0]} of "
                     f"{len(r['resolved'])} windows", fontsize=9.5)
        a2.legend(fontsize=7.5, frameon=False)
        for ax in (a0, a1, a2):
            ax.grid(color="#e4e3df", lw=0.6)
            ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
    r = rows[0]
    filled = "half-filled " if r.get("mu", 0.0) == 0 else ""
    what = (f"Holstein dimer, Omega = {r['holstein'][0]:g}, alpha = {r['holstein'][1]:g}, " if r.get("holstein")
            else f"Hubbard ring of {r['L']} sites, U = {r['U']:g}, ")
    head = "DQMC data with a known answer at every momentum"
    if (dis := r.get("disorder")):
        filled, head = "", "Sampled data with a known smooth spectrum at every momentum"
        what = (f"ring of {r['L']} sites in random site energies (Gaussian of width {dis['W']:g}"
                + (f", plus or minus {dis['D']:g}" if dis["D"] else "") + "), "
                + (f"{dis['draws_per_bin']} draws a bin, " if dis.get("draws_per_bin") else
                   f"simulated noise (error bar {dis['noise']['sigma']:g}, correlation length {dis['noise']['xi']:g}), "))
        if not dis.get("draws_per_bin"):
            head = "Exact G with simulated noise, a known smooth spectrum at every momentum"
    f.suptitle(f"{head}: {filled}{what}"
               + (f"mu = {r['mu']:g}, " if not filled else "")
               + f"beta = {r['beta']:g}, {r['n_bins']} bins"
               + (" (spectrum stated to be discrete)" if r["stated_discrete"] else "")
               + (" (Gaussian bins around the exact G, covariance of the run)" if r.get("gaussian_bins") else ""),
               fontsize=10.5)
    f.savefig(out / "ring_k.png", dpi=150)
    print(f"-> {out}/ring_k.png")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "run":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 6)))
        run(a[2], float(a[3]), a[4], a[5], *a[6:])
    elif a[1] == "export":
        export(a[2], a[3])
    elif a[1] == "deac":
        add_method(a[2], a[3])
    elif a[1] == "add":
        add_method(a[3], a[4], a[2])
    elif a[1] == "green":
        green(a[2], a[3])
    elif a[1] == "fig":
        fig(a[2])
