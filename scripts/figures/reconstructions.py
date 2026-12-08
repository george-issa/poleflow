"""The figures of `figures/`: reconstructions next to established methods, from stored results.

    python scripts/figures/reconstructions.py lattice  FLOW DATA ACFLOW_RUN  OUT [samples=200]
    python scripts/figures/reconstructions.py peaks    BASIC_RUN             OUT
    python scripts/figures/reconstructions.py lines    KNOWN_RUN             OUT
    python scripts/figures/reconstructions.py holstein_curves FLOW OUT [samples=300] [SHARD NSHARDS]
    python scripts/figures/reconstructions.py holstein HOLSTEIN_RUN          OUT

`lattice`   six lattice spectra with exact answers: the report, StochSK and MaxEnt of ACFlow on the
            same data (DATA and ACFLOW_RUN are folders of `scripts/acflow/exact_spectra.py`).  The
            report is run here once and its curves are kept in OUT/spectra_curves.npz.
`peaks`     Lorentzians, Gaussians and pole sets drawn at random, two of each: the report and MaxEnt
            (BASIC_RUN is a folder of `scripts/judges/basic_spectra_judge.py`).
`lines`     twelve exactly diagonalised models, stated to be discrete: the report and MaxEnt
            (KNOWN_RUN is a folder of `scripts/figures/known_answers.py run ... stated`).
`holstein`  measured DQMC bins of the Holstein model, nine runs: the report next to SmoQyDEAC and
            MaxEnt (HOLSTEIN_RUN is a folder of `scripts/dqmc/holstein_dataset_judge.py`).
            `holstein_curves` runs those nine again with more samples for a smooth band; the
            figure uses its curves when they are there, the stored ones of the judge if not.

Every figure is written as OUT/<name>.pdf (vector, fonts embedded).  No spectrum is picked by its
result: `lattice` shows six fixed families, `peaks` the first two draws of every family, `lines`
and `holstein` every case of their runs at the stated setting.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/judges")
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
    plt.close(fig)
    print(f"-> {out / name}.pdf")


def letter(ax, k, x=0.03, y=0.93):
    ax.text(x, y, f"({'abcdefghijklmnop'[k]})", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")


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
    save(fig, out, "holstein_dqmc")


# ---------------------------------------------------------------------------------------------
SHOWN = (0, 2, 6, 8, 14, 18)      # chain, square, honeycomb, Bethe, BCS, Falicov-Kimball


def lattice(flow_path, data, acflow_run, out, samples=200):
    import torch
    import exact_truths as J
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
    save(fig, out, "lattice_spectra")


# ---------------------------------------------------------------------------------------------
def _score(ax, ours, theirs):
    """The error of each method in the corner of a panel (area between the cumulative weights)."""
    ax.text(0.97, 0.95, f"{ours:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=BLUE)
    ax.text(0.97, 0.83, f"{theirs:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=AQUA)


def peaks(run, out, beta=8.0, noise=1e-3):
    """Lorentzians, Gaussians and pole sets with complex residues: the first two draws of each family."""
    run = Path(run)
    tag = f"basic_b{beta:g}_n{noise:g}"
    d, cur = json.load(open(run / f"{tag}.json")), np.load(run / f"{tag}.curves.npz")
    w = np.linspace(-6.0, 6.0, 1201)                    # the grid of basic_spectra_judge.SHOW
    families = list(dict.fromkeys(r["family"] for r in d["rows"]))
    rows = [r for fam in families for r in [r for r in d["rows"] if r["family"] == fam and f"c{r['index']}" in cur][:2]]
    fig, axes = plt.subplots(4, 4, figsize=(7.0, 5.6))
    for k, (ax, r) in enumerate(zip(axes.flat, rows)):
        A, mean, q05, q95, me = cur[f"c{r['index']}"]
        ax.fill_between(w, q05, q95, color=BLUE, alpha=0.22, lw=0, zorder=2)
        ax.plot(w, me, **STYLE["maxent"])
        ax.plot(w, mean, **STYLE["this"])
        ax.plot(w, A, color=INK, lw=0.9, ls=(0, (1.2, 1.2)), zorder=6)
        ax.set_xlim(-6, 6)
        ax.set_ylim(0, 1.3 * float(A.max()))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, min_n_ticks=2))
        ax.set_title(r["family"], pad=3)
        _score(ax, r["fit"]["w1"], r["maxent_w1"])
        letter(ax, k)
        if k % 4 == 0:
            ax.set_ylabel(r"$A(\omega)$")
        if k >= len(rows) - 4:
            ax.set_xlabel(r"$\omega$")
    for ax in axes.flat[len(rows):]:
        ax.axis("off")
    handles = [matplotlib.lines.Line2D([], [], color=INK, lw=0.9, ls=(0, (1.2, 1.2))),
               matplotlib.lines.Line2D([], [], **{k: v for k, v in STYLE["this"].items() if k != "zorder"}),
               matplotlib.patches.Patch(color=BLUE, alpha=0.22, lw=0),
               matplotlib.lines.Line2D([], [], **{k: v for k, v in STYLE["maxent"].items() if k != "zorder"})]
    fig.legend(handles, ["exact", "poleflow, mean", "90% band", "MaxEnt"], loc="center", handlelength=2.4,
               bbox_to_anchor=(0.76, 0.15), title="in each panel: the error $W_1$\nof poleflow and of MaxEnt",
               title_fontsize=7.5)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.075, top=0.955, wspace=0.3, hspace=0.62)
    save(fig, out, "peaks")


def lines(run, out, beta=8.0, noise=1e-3):
    """Exactly diagonalised models (their spectra are lines), with the spectrum stated to be discrete."""
    import known_answers as K
    run = Path(run)
    tag = f"known_stated_b{beta:g}_n{noise:g}"
    res, cur = json.load(open(run / f"{tag}.json")), np.load(run / f"{tag}.npz")
    rows = [r for r in res["rows"] if r["kind"] == "discrete"]
    fig, axes = plt.subplots(3, 4, figsize=(7.0, 4.9))
    for k, (ax, r) in enumerate(zip(axes.flat, rows)):
        i = r["k"]
        w, q, me, ex = cur[f"w{i}"], cur[f"q{i}"], cur[f"me{i}"], cur[f"ex{i}"]
        ln = cur[f"ln{i}"] if f"ln{i}" in cur else np.zeros((2, 1))
        # a sharp line's band can tower over everything else: the axis stops at 4x the peak of the mean
        top = 1.3 * float(max(min(q[2].max(), 4.0 * q[1].max()), me.max()))
        scale = 0.92 * top / ex[1].max()                # one scale for the exact lines and the fitted ones
        ax.fill_between(w, q[0], q[2], color=BLUE, alpha=0.22, lw=0, zorder=2)
        ax.plot(w, me, **STYLE["maxent"])
        ax.plot(w, q[1], **STYLE["this"])
        on, big = ln[1] > 2e-3, ex[1] > 2e-3
        ax.vlines(ln[0][on], 0, np.minimum(ln[1][on] * scale, top), color=BLUE, lw=2.6, alpha=0.45, zorder=4)
        ax.vlines(ex[0][big], 0, ex[1][big] * scale, color=INK, lw=0.8, zorder=6)
        ax.set_xlim(float(w[0]), float(w[-1]))
        ax.set_ylim(0, top)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, min_n_ticks=2))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
        ax.set_title(K.NAMES.get(r["family"], r["family"]), pad=3)
        _score(ax, r["w1"]["model"], r["w1"]["maxent"])
        letter(ax, k)
        if k % 4 == 0:
            ax.set_ylabel(r"$A(\omega)$")
        if k >= len(rows) - 4:
            ax.set_xlabel(r"$\omega$")
    handles = [matplotlib.lines.Line2D([], [], color=INK, lw=0.8),
               matplotlib.lines.Line2D([], [], **{k: v for k, v in STYLE["this"].items() if k != "zorder"}),
               matplotlib.patches.Patch(color=BLUE, alpha=0.22, lw=0),
               matplotlib.lines.Line2D([], [], color=BLUE, lw=2.6, alpha=0.45),
               matplotlib.lines.Line2D([], [], **{k: v for k, v in STYLE["maxent"].items() if k != "zorder"})]
    fig.legend(handles, ["exact lines (height = weight)", "poleflow, mean", "90% band", "poleflow, lines", "MaxEnt"],
               loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), handlelength=2.0, columnspacing=1.2)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.085, top=0.885, wspace=0.3, hspace=0.5)
    save(fig, out, "line_spectra")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "holstein":
        holstein(a[2], a[3])
    elif a[1] == "holstein_curves":
        holstein_curves(a[2], a[3], *(int(v) for v in a[4:7]))
    elif a[1] == "lattice":
        lattice(a[2], a[3], a[4], a[5], int(a[6]) if len(a) > 6 else 200)
    elif a[1] == "peaks":
        peaks(a[2], a[3])
    elif a[1] == "lines":
        lines(a[2], a[3])
    else:
        raise SystemExit(__doc__)
