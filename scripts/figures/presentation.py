"""Figures for a talk or a paper, drawn from the stored results of the judges.

    python scripts/figures/presentation.py holstein_curves FLOW OUT [samples=300] [SHARD NSHARDS]
    python scripts/figures/presentation.py holstein  HOLSTEIN_RUN            OUT
    python scripts/figures/presentation.py spectra   FLOW DATA ACFLOW_RUN    OUT [samples=200]
    python scripts/figures/presentation.py accuracy  OUT
    python scripts/figures/presentation.py intervals JUDGE ACT100 PRIOR_CAL  OUT
    python scripts/figures/presentation.py clusters  NAME                    OUT

`holstein`   the Holstein dataset: nine runs, the report next to SmoQyDEAC and MaxEnt, and a
             summary over the usable runs (HOLSTEIN_RUN is a folder of `holstein_dataset_judge.py`).
             `holstein_curves` runs those nine again with more samples for a smooth band; the
             figure uses its curves when they are there, the stored ones of the judge if not.
`spectra`    six lattice spectra with exact answers: the report, StochSK and MaxEnt of ACFlow on the
             same data (DATA and ACFLOW_RUN are folders of `scripts/acflow/exact_spectra.py`).  The
             report is run here once and its curves are kept in OUT/spectra_curves.npz.
`accuracy`   W1, window error and time per test on ACT100 and on the exact spectra, three methods.
`intervals`  how often the stated intervals and the range from the data alone hold the exact weight.
`clusters`   measured DQMC bins of clusters with exact answers, window by window (NAME as in
             out/dqmc/NAME).

Every figure is written as OUT/<name>.pdf (vector, fonts embedded) and OUT/<name>.png (600 dpi).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/eval")
sys.path.insert(0, "scripts/step3")
sys.path.insert(0, "scripts/figures")
sys.path.insert(0, "scripts/acflow")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# one colour per method, the same in every figure; line style and marker repeat the identity
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, RULE, RANGE = "#191919", "#666666", "#d9d9d9", "#c4c4c4"
STYLE = {"this": dict(color=BLUE, lw=1.5, ls="-", zorder=5),
         "stoch": dict(color=ORANGE, lw=1.1, ls=(0, (4, 1.2, 1, 1.2)), zorder=4),
         "maxent": dict(color=AQUA, lw=1.1, ls=(0, (4, 1.6)), zorder=3)}
MARK = {"this": dict(marker="o", color=BLUE), "stoch": dict(marker="s", color=ORANGE),
        "maxent": dict(marker="^", color=AQUA)}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
    "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "dejavusans",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def save(fig, out, name):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=600)
    plt.close(fig)
    print(f"-> {out / name}.pdf, .png")


def letter(ax, k, x=0.03, y=0.93):
    ax.text(x, y, f"({'abcdefghijkl'[k]})", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")


# ---------------------------------------------------------------------------------------------
H_LAMS, H_BETAS, H_OMEGA = (0.125, 0.25, 0.3), (5.0, 8.0, 12.0), 1.0


def holstein_curves(flow_path, out, samples=300, shard=0, nshards=1):
    """The nine runs of the figure again, with more samples and on a fine grid, for a smooth band."""
    import torch
    from poleflow.benchmark import run_maxent
    from poleflow.data.readers import read_gissa_cube
    from poleflow.models.flow import load_flow
    from poleflow.paths import data_path
    from poleflow.posterior import continue_measured
    d = data_path("datasets", "real", "gIssa")
    ac, dos = str(d / "for_george_ac.jld2"), str(d / "george_DOS.jld2")
    flow = load_flow(flow_path).eval()
    w = np.linspace(-15.0, 15.0, 3001)
    cur = {}
    for k, (b, l) in enumerate((b, l) for b in H_BETAS for l in H_LAMS):
        if k % nshards != shard:
            continue
        mg = read_gissa_cube(ac, beta=b, omega=H_OMEGA, n=1.0, lam=l, dos_path=dos)
        rep = continue_measured(flow, mg, omega=w, n_samples=samples, generator=torch.Generator().manual_seed(9))
        cv, me = rep.curve(), run_maxent(mg, min_eigenvalue=1e-10)
        tag = f"l{l:g}_b{b:g}"
        cur.update({f"{tag}_w": w, f"{tag}_deac_w": mg.reference[0].double().numpy(),
                    f"{tag}_deac": mg.reference[1].double().numpy(), f"{tag}_maxent_w": np.asarray(me.omega),
                    f"{tag}_maxent": np.asarray(me.A),
                    **{f"{tag}_{q}": np.asarray(cv[q], dtype=np.float32) for q in ("q05", "mean", "q95")}})
        np.savez_compressed(Path(out) / f"holstein_curves.shard{shard}.npz", **cur)
        print(f"lambda {l:g} beta {b:g}: {rep.n_accepted} of {rep.n_samples} samples, chi2 / target "
              f"{np.median(rep.chi2) / rep.chi2_target:.2f}, {len(rep.warnings)} warnings", flush=True)


def holstein(run, out, lams=H_LAMS, betas=H_BETAS, omega=H_OMEGA):
    run = Path(run)
    fine = {}
    for f in sorted(Path(out).glob("holstein_curves.shard*.npz")):
        fine.update(dict(np.load(f)))
    rows, curves = [], {}
    for f in sorted(run.glob("cells*.json")):
        rows += json.load(open(f))["rows"]
        with np.load(str(f)[:-5] + ".npz") as z:
            curves.update({k: z[k] for k in z.files})
    usable = [r for r in rows if r["accepted"] >= 0.5 and not any("far from Gaussian" in w for w in r["warnings"])]
    w = np.linspace(-15.0, 15.0, 601)
    pick = {(r["lam"], r["beta"]): r for r in rows if r["omega"] == omega}

    # the frequency range that holds the spectra shown
    top = max(np.nanmax(curves[f"c{pick[l, b]['index']}"][[1, 3, 4]]) for l in lams for b in betas)
    lim = max(abs(w[np.nanmax(curves[f"c{pick[l, b]['index']}"][[1, 3, 4]], axis=0) > 0.01 * top]).max()
              for l in lams for b in betas)
    lim = float(np.ceil(lim))

    fig, axes = plt.subplots(len(betas), len(lams), figsize=(7.0, 5.0), sharex=True, sharey="row")
    for i, b in enumerate(betas):
        for j, l in enumerate(lams):
            ax, r = axes[i, j], pick[l, b]
            assert r in usable, (l, b)
            q05, mean, q95, deac, me = curves[f"c{r['index']}"]
            tag, wf, wd, wm = f"l{l:g}_b{b:g}", w, w, w
            if f"{tag}_mean" in fine:                            # the run again with more samples
                wf, q05, mean, q95 = (fine[f"{tag}_{q}"] for q in ("w", "q05", "mean", "q95"))
                wd, deac, wm, me = (fine[f"{tag}_{q}"] for q in ("deac_w", "deac", "maxent_w", "maxent"))
            ax.fill_between(wf, q05, q95, color=BLUE, alpha=0.22, lw=0, zorder=2)
            ax.plot(wm, me, **STYLE["maxent"])
            ax.plot(wd, deac, **STYLE["stoch"])
            ax.plot(wf, mean, **STYLE["this"])
            ax.set_xlim(-lim, lim)
            ax.set_ylim(0, None)
            ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
            ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, min_n_ticks=3))
            letter(ax, i * len(lams) + j)
            if i == 0:
                ax.set_title(rf"$\lambda = {l:g}$", pad=5)
            if j == len(lams) - 1:
                ax.text(1.03, 0.5, rf"$\beta = {b:g}$", transform=ax.transAxes, rotation=270, va="center", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(r"$A(\omega)$")
            if i == len(betas) - 1:
                ax.set_xlabel(r"$\omega / t$")
    handles = [matplotlib.lines.Line2D([], [], **{k: v for k, v in STYLE["this"].items() if k != "zorder"}),
               matplotlib.patches.Patch(color=BLUE, alpha=0.22, lw=0),
               matplotlib.lines.Line2D([], [], **{k: v for k, v in STYLE["stoch"].items() if k != "zorder"}),
               matplotlib.lines.Line2D([], [], **{k: v for k, v in STYLE["maxent"].items() if k != "zorder"})]
    fig.legend(handles, ["poleflow, mean", "poleflow, 90% band", "SmoQyDEAC", "MaxEnt"], loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.8)
    fig.text(0.955, 0.969, rf"$\Omega = {omega:g}$", ha="right", va="center", fontsize=8.5)
    fig.subplots_adjust(left=0.075, right=0.955, bottom=0.09, top=0.90, wspace=0.10, hspace=0.14)
    save(fig, out, "holstein_spectra")

    # ---- over the usable runs: the fit to the bins, and where the other two put the weight
    chi = {k: np.array([r["chi2"][key] if r["chi2"][key] is not None else np.nan for r in usable], float)
           for k, key in (("this", "samples_median"), ("stoch", "deac"), ("maxent", "maxent"))}
    inside = {k: {"range": [], "interval": []} for k in ("stoch", "maxent")}
    for r in usable:
        q, rg = np.array(r["resolved"]["reported"]), np.array(r["resolved"]["range"])
        ok = np.isfinite(rg).all(1)
        for k, key in (("stoch", "deac"), ("maxent", "maxent")):
            v = np.array(r["resolved"][key], float)
            if not np.isfinite(v).all():
                continue
            inside[k]["range"] += list((rg[ok, 0] - 1e-6 <= v[ok]) & (v[ok] <= rg[ok, 1] + 1e-6))
            inside[k]["interval"] += list((q[:, 0] - 1e-6 <= v) & (v <= q[:, 3] + 1e-6))
    names = {"this": "poleflow", "stoch": "SmoQyDEAC", "maxent": "MaxEnt"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.1), gridspec_kw=dict(width_ratios=(1.25, 1.0), wspace=0.62))
    rng = np.random.default_rng(3)
    for y, k in enumerate(("this", "stoch", "maxent")):
        v = chi[k][np.isfinite(chi[k])]
        a.scatter(v, y + rng.uniform(-0.24, 0.24, v.size), s=5, color=MARK[k]["color"], alpha=0.35, lw=0, zorder=2)
        lo, med, hi = np.quantile(v, [0.25, 0.5, 0.75])
        a.plot([lo, hi], [y, y], color=INK, lw=1.6, zorder=4, solid_capstyle="butt")
        a.plot([med], [y], marker="|", ms=11, mew=1.6, color=INK, zorder=5)
        a.text(0.995, y, f"{med:.2f}", transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=7.5)
    a.axvline(1.0, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
    a.set_xscale("log")
    a.set_yticks(range(3), [names[k] for k in ("this", "stoch", "maxent")])
    a.set_ylim(2.55, -0.75)
    a.tick_params(axis="y", length=0)
    a.set_xlabel(r"$\chi^2$ / target, with the covariance of the bins")
    a.text(0.995, -0.52, "median", transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=MUTED)
    a.set_xlim(None, 6e3)
    a.set_title("(a)", loc="left", fontweight="bold", x=-0.30)
    ys = {"range": 0, "interval": 1}
    for k in ("stoch", "maxent"):
        for key, y in ys.items():
            v = float(np.mean(inside[k][key]))
            dy = -0.16 if k == "stoch" else 0.16
            b.barh(y + dy, v, height=0.28, color=MARK[k]["color"], zorder=3)
            b.text(v + 0.015, y + dy, f"{v:.2f}", va="center", fontsize=7.5)
    b.set_yticks([0, 1], ["inside the range\nthe data allow", "inside the 90%\ninterval of poleflow"])
    b.set_ylim(1.55, -0.55)
    b.set_xlim(0, 1.12)
    b.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    b.tick_params(axis="y", length=0)
    b.set_xlabel("share of window weights")
    b.legend([matplotlib.patches.Patch(color=ORANGE), matplotlib.patches.Patch(color=AQUA)], ["SmoQyDEAC", "MaxEnt"],
             loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=2, handlelength=1.2, columnspacing=1.4)
    b.set_title("(b)", loc="left", fontweight="bold", x=-0.62)
    save(fig, out, "holstein_summary")
    print(f"{len(usable)} usable runs of {len(rows)}; chi2 medians "
          + ", ".join(f"{names[k]} {np.nanmedian(chi[k]):.2f}" for k in chi)
          + "; " + ", ".join(f"{names[k]} inside range {np.mean(inside[k]['range']):.3f}, inside 90% "
                             f"{np.mean(inside[k]['interval']):.2f}" for k in inside))


# ---------------------------------------------------------------------------------------------
SHOWN = (0, 2, 6, 8, 14, 18)      # chain, square, honeycomb, Bethe, BCS, Falicov-Kimball


def spectra(flow_path, data, acflow_run, out, samples=200):
    import torch
    import exact_models_judge as J
    import known_answers as K
    from poleflow.models.flow import load_flow
    from poleflow.posterior import continue_posterior
    data, acflow_run, out = Path(data), Path(acflow_run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = json.load(open(data / "index.json"))
    beta = index["beta"]
    items = J.make_truths(beta)
    cache = out / "spectra_curves.npz"
    cur = dict(np.load(cache)) if cache.exists() else {}
    flow = None
    for t in index["tests"]:
        if t["index"] not in SHOWN or f"{t['name']}_mean" in cur:
            continue
        flow = flow or load_flow(flow_path).eval()
        tau, G, err, _ = np.loadtxt(data / t["name"] / "green.txt", unpack=True)
        rep = continue_posterior(flow, torch.tensor(G), torch.tensor(tau / beta), beta, torch.tensor(err),
                                 n_samples=samples, omega=J.WG, bounds=False, generator=torch.Generator().manual_seed(9))
        cv = rep.curve()
        m = np.abs(J.WG) <= 1.15 * K.half_range(items[t["index"]])
        st = max(1, int(m.sum() // 2400))
        cur[f"{t['name']}_w"] = J.WG[m][::st]
        for k in ("mean", "q05", "q95"):
            cur[f"{t['name']}_{k}"] = np.asarray(cv[k])[m][::st].astype(np.float32)
        np.savez_compressed(cache, **cur)
        print(f"{t['name']}: {rep.n_accepted} of {rep.n_samples} samples", flush=True)
    # StochSK and MaxEnt of ACFlow lie on each other on these data: a thin full line under a dashed one
    SK = dict(color=ORANGE, lw=0.8, ls="-", zorder=3)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.9))
    for k, (ax, i) in enumerate(zip(axes.flat, SHOWN)):
        t = next(t for t in index["tests"] if t["index"] == i)
        it, n = items[i], t["name"]
        lim = K.half_range(it)
        w = cur[f"{n}_w"]
        exact = np.gradient(it["cdf"], J.DW)
        m = np.abs(J.WG) <= 1.15 * lim
        ax.fill_between(w, cur[f"{n}_q05"], cur[f"{n}_q95"], color=BLUE, alpha=0.22, lw=0, zorder=2)
        for key, sv in (("stoch", "StochSK"), ("maxent", "MaxEnt")):
            f = acflow_run / sv / n / "spectrum.txt"
            if f.exists():
                ws, As = np.loadtxt(f, unpack=True)
                ax.plot(ws, As, **(SK if key == "stoch" else STYLE[key]))
        ax.plot(w, cur[f"{n}_mean"], **STYLE["this"])
        ax.plot(J.WG[m][::4], exact[m][::4], color=INK, lw=0.9, ls=(0, (1.2, 1.2)), zorder=6)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(0, 1.12 * max(float(cur[f"{n}_q95"].max()), float(np.quantile(exact[m], 0.999))))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, min_n_ticks=3))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
        ax.set_title(K.NAMES.get(it["family"], it["family"]), pad=4)
        letter(ax, k)
        if k % 3 == 0:
            ax.set_ylabel(r"$A(\omega)$")
        if k >= 3:
            ax.set_xlabel(r"$\omega$")
    handles = [matplotlib.lines.Line2D([], [], color=INK, lw=0.9, ls=(0, (1.2, 1.2))),
               matplotlib.lines.Line2D([], [], **{k: v for k, v in STYLE["this"].items() if k != "zorder"}),
               matplotlib.patches.Patch(color=BLUE, alpha=0.22, lw=0),
               matplotlib.lines.Line2D([], [], color=ORANGE, lw=0.8),
               matplotlib.lines.Line2D([], [], **{k: v for k, v in STYLE["maxent"].items() if k != "zorder"})]
    fig.legend(handles, ["exact", "poleflow, mean", "90% band", "StochSK (ACFlow)", "MaxEnt (ACFlow)"],
               loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.5)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.11, top=0.86, wspace=0.24, hspace=0.42)
    save(fig, out, "tests_spectra")


# ---------------------------------------------------------------------------------------------
def accuracy(out):
    """ACT100 (beta = 20) from `scripts/acflow/score.py`, exact spectra (beta = 8) from `exact_spectra.py`."""
    groups = []
    for n in ("1e-3", "1e-4"):
        s = json.load(open(f"out/firm/acflow_firm_n{n}.json"))["summary"]
        for c, label in (("FG", "Gaussian peaks"), ("FD", "narrow peaks")):
            groups.append((f"ACT100, {label}", n, {"this": s[c]["poleflow"], "stoch": s[c]["StochSK"],
                                                   "maxent": s[c]["MaxEnt"]}))
    for n in ("1e-3", "1e-4"):
        s = json.load(open(f"out/acflow/exact_b8_n{n}_score.json"))["summary"]
        for c, label in (("continuum", "lattice spectra"), ("discrete", "line spectra")):
            groups.append((f"exact {label}", n, {"this": s[c]["poleflow"], "stoch": s[c]["StochSK"],
                                                 "maxent": s[c]["MaxEnt"]}))
    order = [0, 2, 1, 3, 4, 6, 5, 7]                     # the two error bars of one kind of test together
    groups = [groups[i] for i in order]
    get = {"w1": lambda d: d.get("w1_geomean", d.get("w1")), "window_error": lambda d: d["window_error"],
           "seconds": lambda d: d.get("seconds_median", d.get("seconds"))}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0), sharey=True, gridspec_kw=dict(wspace=0.10))
    labels = [r"$W_1$ of the spectrum", r"error of the window weights ($10^{-3}$)", "time per test (s)"]
    TICKS = {"w1": ([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"]),
             "window_error": ([2e-4, 5e-4, 1e-3, 2e-3, 5e-3], ["0.2", "0.5", "1", "2", "5"])}
    for ax, key, lab in zip(axes, ("w1", "window_error", "seconds"), labels):
        for y, (_, _, d) in enumerate(groups):
            v = {k: get[key](d[k]) for k in ("this", "stoch", "maxent")}
            ax.axhspan(y - 0.37, y + 0.37, color="#f3f3f3", lw=0, zorder=0)
            ax.plot([min(v.values())] * 2, [y - 0.2, y + 0.2], color=RULE, lw=0.0)
            for k, dy in (("maxent", 0.2), ("stoch", 0.0), ("this", -0.2)):      # one line each: close values stay apart
                ax.plot([v[k]], [y + dy], ls="", ms=5.0, mec="white", mew=0.7, zorder=3 + (k == "this"), **MARK[k])
        ax.set_xscale("log")
        ax.set_xlabel(lab)
        if key in TICKS:
            ax.set_xticks(TICKS[key][0], TICKS[key][1])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlim(TICKS[key][0][0] / 1.45, TICKS[key][0][-1] * 1.45)
        else:
            lo, hi = ax.get_xlim()
            ax.set_xlim(lo / 1.5, hi * 1.5)
        ax.set_ylim(len(groups) - 0.4, -0.6)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=RULE, lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        for y in (1.5, 3.5, 5.5):
            ax.axhline(y, color=RULE, lw=0.5 if y != 3.5 else 0.9, zorder=0)
    axes[0].set_yticks(range(len(groups)), [f"{g}, {n.replace('1e-', '$10^{-') + '}$'}" for g, n, _ in groups])
    axes[-1].text(1.0, 1.02, "lower is better", transform=axes[-1].transAxes, fontsize=7.5, color=MUTED, va="bottom", ha="right")
    axes[0].text(-0.03, 1.02, "test set, relative error bar", transform=axes[0].transAxes, fontsize=7.5, color=MUTED,
                 va="bottom", ha="right")
    handles = [matplotlib.lines.Line2D([], [], ls="", ms=5.2, mec="white", mew=0.7, **MARK[k])
               for k in ("this", "stoch", "maxent")]
    fig.legend(handles, ["poleflow", "StochSK (ACFlow)", "MaxEnt (ACFlow)"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.62, 1.03), columnspacing=1.8, handletextpad=0.3)
    fig.subplots_adjust(left=0.27, right=0.985, bottom=0.15, top=0.88)
    save(fig, out, "tests_accuracy")
    for g, n, d in groups:
        print(f"{g:32s} {n}: " + "  ".join(f"{k} W1 {get['w1'](d[k]):.3f} err {get['window_error'](d[k]):.4f} "
                                             f"{get['seconds'](d[k]):.0f}s" for k in d))


# ---------------------------------------------------------------------------------------------
def intervals(judge, act100, prior_cal, out):
    pooled = json.load(open(Path(judge) / "resolved.json"))["pooled"]
    rows = [(p["group"], p["spectra"], p["windows"], p["resolved_50"], p["resolved_90"],
             p["data_alone_inside"] / p["data_alone_solved"], p["data_alone_solved"]) for p in pooled]
    # ACT100, pooled over the two kinds of peaks and the two error bars
    cls = [c for r in json.load(open(act100)) for c in r["classes"].values()]
    n = np.array([c["data_alone_solved"] for c in cls], float)
    rows.append(("ACT100", int(sum(c["tests"] for c in cls)), int(n.sum()),
                 float((n * [c["held_50"] for c in cls]).sum() / n.sum()),
                 float((n * [c["held_90"] for c in cls]).sum() / n.sum()),
                 float(sum(c["data_alone_inside"] for c in cls) / n.sum()), int(n.sum())))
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
    rows.append(("held-out draws of the prior", k, len(h90), float(np.mean(h50)), float(np.mean(h90)), None, 0))
    short = {"exact lattice spectra": "exact lattice spectra", "exactly diagonalised lines": "exactly diagonalised clusters",
             "bands of lines": "bands of 4 to 512 lines", "Lorentzians, Gaussians, pole sets": "Lorentzians, Gaussians, pole sets"}
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    DARK, LIGHT = "#1a5fb0", "#8fbdf0"
    for y, (g, ns, nw, a50, a90, alone, _) in enumerate(rows):
        ax.plot([a50], [y], ls="", marker="o", ms=6.2, color=LIGHT, mec="white", mew=0.7, zorder=3)
        ax.plot([a90], [y], ls="", marker="o", ms=6.2, color=DARK, mec="white", mew=0.7, zorder=4)
        if alone is not None:
            ax.plot([alone], [y], ls="", marker="D", ms=4.6, color=MUTED, mec="white", mew=0.7, zorder=5)
        ax.text(1.045, y, f"{ns} spectra, {nw} windows", va="center", fontsize=7, color=MUTED)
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
    h = [matplotlib.lines.Line2D([], [], ls="", marker="o", ms=6.2, color=LIGHT, mec="white", mew=0.7),
         matplotlib.lines.Line2D([], [], ls="", marker="o", ms=6.2, color=DARK, mec="white", mew=0.7),
         matplotlib.lines.Line2D([], [], ls="", marker="D", ms=4.6, color=MUTED, mec="white", mew=0.7),
         matplotlib.lines.Line2D([], [], color=INK, lw=0.9, ls=(0, (2, 2)))]
    fig.legend(h, ["50% interval", "90% interval", "range from the data alone", "nominal"], loc="upper center",
               ncol=4, bbox_to_anchor=(0.5, 1.02), columnspacing=1.4, handletextpad=0.4)
    fig.subplots_adjust(left=0.33, right=0.74, bottom=0.17, top=0.88)
    save(fig, out, "tests_intervals")
    for g, ns, nw, a50, a90, alone, _ in rows:
        print(f"{g:36s} {ns:5d} spectra {nw:6d} windows  {a50:.3f} / {a90:.3f}  data alone "
              + ("-" if alone is None else f"{alone:.3f}"))


# ---------------------------------------------------------------------------------------------
def clusters(name, out):
    runs = ((f"out/dqmc/{name}/dimer_judge.json", r"Hubbard dimer, $\beta = 8$"),
            (f"out/dqmc/{name}/ring4_judge.json", r"four-site Hubbard ring, $\beta = 8$"),
            (f"out/dqmc/{name}_b2/dimer_judge.json", r"Hubbard dimer, $\beta = 2$"))
    DARK, LIGHT = "#1a5fb0", "#8fbdf0"
    fig, grid = plt.subplots(2, 3, figsize=(7.0, 4.0), sharex="col",
                             gridspec_kw=dict(wspace=0.32, hspace=0.12, height_ratios=(1.25, 1.0)))
    axes = grid[0]
    for k, (ax, (path, title)) in enumerate(zip(axes, runs)):
        d = json.load(open(path))
        wins = d["flow"]["resolved_windows"]
        lo = grid[1, k]
        for x, w in enumerate(wins):                      # the same intervals, the exact weight taken off
            e = w["exact"]
            lo.plot([x, x], [1e3 * (w["q05"] - e), 1e3 * (w["q95"] - e)], color=LIGHT, lw=4.0, solid_capstyle="butt", zorder=2)
            lo.plot([x, x], [1e3 * (w["q25"] - e), 1e3 * (w["q75"] - e)], color=DARK, lw=4.0, solid_capstyle="butt", zorder=3)
        lo.axhline(0.0, color=INK, lw=1.1, zorder=4)
        top = 1e3 * max(max(abs(w["q05"] - w["exact"]), abs(w["q95"] - w["exact"])) for w in wins)
        lo.set_ylim(-1.15 * top, 1.15 * top)
        lo.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, symmetric=True))
        letter(lo, k + 3, x=0.03, y=0.16)
        for x, w in enumerate(wins):
            if w.get("lo") is not None and w["lo"] == w["lo"]:
                ax.plot([x, x], [w["lo"], w["hi"]], color=RANGE, lw=7.0, solid_capstyle="butt", zorder=1)
            ax.plot([x, x], [w["q05"], w["q95"]], color=LIGHT, lw=4.0, solid_capstyle="butt", zorder=2)
            ax.plot([x, x], [w["q25"], w["q75"]], color=DARK, lw=4.0, solid_capstyle="butt", zorder=3)
            ax.plot([x - 0.36, x + 0.36], [w["exact"]] * 2, color=INK, lw=1.1, zorder=4)
        edges = [w["window"][1] for w in wins[:-1]]
        lo.set_xticks(np.arange(len(edges)) + 0.5, [f"{e:.3g}".replace("-", "\u2212") for e in edges], rotation=90)
        ax.set_xlim(-0.6, len(wins) - 0.4)
        ax.set_ylim(0, None)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_title(title, pad=4)
        lo.set_xlabel(r"window edges in $\omega$")
        letter(ax, k, x=0.03, y=0.97)
    axes[0].set_ylabel("weight in the window")
    grid[1, 0].set_ylabel(r"interval $-$ exact ($10^{-3}$)")
    h = [matplotlib.lines.Line2D([], [], color=INK, lw=1.1), matplotlib.patches.Patch(color=DARK),
         matplotlib.patches.Patch(color=LIGHT), matplotlib.patches.Patch(color=RANGE)]
    fig.legend(h, ["exact", "50% interval", "90% interval", "range from the data alone"], loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.6, handlelength=1.4)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.16, top=0.87)
    save(fig, out, "tests_dqmc_clusters")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "holstein":
        holstein(a[2], a[3])
    elif a[1] == "holstein_curves":
        holstein_curves(a[2], a[3], *(int(v) for v in a[4:7]))
    elif a[1] == "spectra":
        spectra(a[2], a[3], a[4], a[5], int(a[6]) if len(a) > 6 else 200)
    elif a[1] == "accuracy":
        accuracy(a[2])
    elif a[1] == "intervals":
        intervals(a[2], a[3], a[4], a[5])
    elif a[1] == "clusters":
        clusters(a[2], a[3])
