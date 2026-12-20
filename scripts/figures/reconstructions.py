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

Every figure is written as OUT/<name>.pdf (vector, fonts embedded) and OUT/<name>.png, 6.75 in wide,
which is the text width of a two-column conference page.  The text is set by LaTeX in Times when `latex` is installed,
and by matplotlib in STIX (the same letter shapes) when it is not.  No spectrum is picked by its
result: `lattice` shows six fixed families, `peaks` the first two draws of every family, `lines`
and `holstein` every case of their runs at the stated setting.

One theme for the four figures: poleflow is the thick blue line with its 90% band, the exact answer
is black, a stochastic method is the thin orange line, MaxEnt the dashed green one.  The numbers in
the corner of a panel are the errors W1 (area between the reconstructed and the exact cumulative
weight), beside the line of their method, the lowest in bold.
"""
import json
import shutil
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
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

TEX = shutil.which("latex") is not None
WIDTH = 6.75                                           # inches
PNG_DPI = 300
# one colour per method, the same in every figure; line width and dashes repeat the identity
BLUE, ORANGE, AQUA, INK = "#257de0", "#f47230", "#00b894", "#191919"
BAND = dict(color=BLUE, alpha=0.22, lw=0)
STYLE = {"exact": dict(color=INK, lw=0.9, ls=(0, (1.2, 1.2)), zorder=6),
         "this": dict(color=BLUE, lw=1.5, ls="-", zorder=5),
         "stoch": dict(color=ORANGE, lw=0.8, ls="-", zorder=3),
         "maxent": dict(color=AQUA, lw=1.2, ls=(0, (4, 1.6)), zorder=4)}
STICK = {"exact": dict(color=INK, lw=0.8, zorder=6), "this": dict(color=BLUE, lw=1.6, alpha=0.55, zorder=3)}

plt.rcParams.update({
    "text.usetex": TEX, "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{newtxtext,newtxmath}",
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.titlepad": 3.5, "legend.frameon": False, "legend.handlelength": 2.2, "legend.columnspacing": 1.6,
    "legend.handletextpad": 0.55, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

PCT = r"\%" if TEX else "%"
A_LABEL, W_LABEL = r"$A(\omega)$", r"$\omega$"


def bold(s):
    return rf"\textbf{{{s}}}" if TEX else rf"$\mathbf{{{s}}}$"


def title(s):
    s = s[0].upper() + s[1:]
    return s.replace("Falicov-Kimball", "Falicov--Kimball" if TEX else "Falicov\u2013Kimball")


def save(fig, out, name):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=PNG_DPI)        # GitHub does not show a PDF inside a page
    plt.close(fig)
    print(f"-> {out / name}.pdf, .png")


def line(key):
    return Line2D([], [], **{k: v for k, v in STYLE[key].items() if k != "zorder"})


def stick(key):
    return Line2D([], [], color=STICK[key]["color"], alpha=STICK[key].get("alpha"), ls="", marker="|",
                  markersize=9, markeredgewidth=STICK[key]["lw"])


def legend(fig, entries, scores=True, note=r"numbers: error $W_1$", **place):
    """The row above the panels.  poleflow is one entry: its mean drawn over its band.
    `note` says what the numbers in the panels are."""
    known = {"exact": (line("exact"), "exact"), "exact lines": (stick("exact"), r"exact lines (height $\propto$ weight)"),
             "this": ((Patch(**BAND), line("this")), f"poleflow (mean, 90{PCT} band)"),
             "this lines": (stick("this"), "poleflow, lines")}
    handles, labels = zip(*[known[e] if e in known else (line(e[0]), e[1]) for e in entries])
    handles, labels = list(handles), list(labels)
    if scores:
        handles.append(Line2D([], [], ls="", marker=""))
        labels.append(note)
    place = {"loc": "upper center", "ncol": len(handles), "bbox_to_anchor": (0.5, 1.0), **place}
    return fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, **place)


def panel(ax, k, drawn, top, scores=(), fmt="{:.3f}", mark_best=True, side="right"):
    """The letter of a panel (top left) and the errors of the methods (top right, `scores` is a list of
    (method, W1)).  The axis is raised until both stand clear of what is drawn there: `drawn` is a list
    of (x, y) and `top` the upper limit the curves ask for.  With `mark_best` off no number is bold:
    for numbers that are not errors (a fit to the data is not better for being below 1).  With
    `side="auto"` the numbers go beside the letter when the curves are lower there than on the right."""
    fig = ax.figure
    box = ax.get_position()
    w_pt, h_pt = box.width * fig.get_figwidth() * 72, box.height * fig.get_figheight() * 72
    x0, x1 = ax.get_xlim()

    def highest(lo, hi):
        return max((float(np.max(np.minimum(y, top)[(x >= lo) & (x <= hi)], initial=0.0)) for x, y in drawn), default=0.0)

    need = [highest(x0, x0 + (x1 - x0) * 22 / w_pt) / (1 - 15 / h_pt)]
    left = False
    if scores:
        room = 1 - (5 + 9.3 * len(scores)) / h_pt
        at_right = highest(x1 - (x1 - x0) * 40 / w_pt, x1) / room
        at_left = highest(x0 + (x1 - x0) * 22 / w_pt, x0 + (x1 - x0) * 66 / w_pt) / room
        left = side == "auto" and at_left < at_right and max(at_right, need[0]) * 1.03 > top
        need.append(at_left if left else at_right)
    top = max(top, 1.03 * max(need))
    ax.set_ylim(0, top)
    ax.text(0.03, 0.965, bold(f"({'abcdefghijklmnopqrstuvwxyz'[k]})"), transform=ax.transAxes, fontsize=9, va="top")
    if scores:
        best = min(v for _, v in scores) if mark_best else None
        ax.legend([line(key) for key, _ in scores],
                  [bold(fmt.format(v)) if v == best else fmt.format(v) for _, v in scores],
                  loc="upper left" if left else "upper right", bbox_to_anchor=(24 / w_pt if left else 1.0, 1.0),
                  borderaxespad=0.15, borderpad=0.1, handlelength=1.25,
                  handletextpad=0.4, labelspacing=0.12, fontsize=7.5)
    return top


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

    fig, axes = plt.subplots(len(betas), len(lams), figsize=(WIDTH, 4.7), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.075, right=0.962, bottom=0.09, top=0.895, wspace=0.08, hspace=0.12)
    for i, b in enumerate(betas):
        row = []
        for j, l in enumerate(lams):
            ax, r = axes[i, j], pick[l, b]
            assert r in usable, (l, b)
            q05, mean, q95, deac, me = curves[f"c{r['index']}"]
            tag, wf, wd, wm = f"l{l:g}_b{b:g}", w, w, w
            if f"{tag}_mean" in fine:                            # the run again with more samples
                wf, q05, mean, q95 = (fine[f"{tag}_{q}"] for q in ("w", "q05", "mean", "q95"))
                wd, deac, wm, me = (fine[f"{tag}_{q}"] for q in ("deac_w", "deac", "maxent_w", "maxent"))
            ax.fill_between(wf, q05, q95, zorder=2, **BAND)
            ax.plot(wd, deac, **STYLE["stoch"])
            ax.plot(wm, me, **STYLE["maxent"])
            ax.plot(wf, mean, **STYLE["this"])
            ax.set_xlim(-lim, lim)
            ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
            ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, min_n_ticks=3))
            row.append((ax, [(wf, q95), (wd, deac), (wm, me)], 1.05 * float(max(q95.max(), deac.max(), me.max()))))
            if i == 0:
                ax.set_title(rf"$\lambda = {l:g}$", pad=5)
            if j == len(lams) - 1:
                ax.text(1.03, 0.5, rf"$\beta = {b:g}$", transform=ax.transAxes, rotation=270, va="center", fontsize=9)
            if j == 0:
                ax.set_ylabel(A_LABEL)
            if i == len(betas) - 1:
                ax.set_xlabel(r"$\omega / t$")
        tops = [panel(ax, i * len(lams) + j, drawn, max(t for _, _, t in row)) for j, (ax, drawn, _) in enumerate(row)]
        row[0][0].set_ylim(0, max(tops))                        # one y axis for the row
    legend(fig, ["this", (("stoch"), "SmoQyDEAC"), (("maxent"), "MaxEnt")], scores=False)
    fig.text(0.962, 0.972, rf"$\Omega = {omega:g}$", ha="right", va="center", fontsize=9)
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
    score = Path(str(data).rstrip("/") + "_score.json")          # written by scripts/acflow/score.py
    score = {t["index"]: t for t in json.load(open(score))["tests"]} if score.exists() else {}
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.75))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.105, top=0.865, wspace=0.23, hspace=0.36)
    for k, (ax, i) in enumerate(zip(axes.flat, SHOWN)):
        t = next(t for t in index["tests"] if t["index"] == i)
        it, n = items[i], t["name"]
        lim = K.half_range(it)
        w = cur[f"{n}_w"]
        exact = np.gradient(it["cdf"], J.DW)
        m = np.abs(J.WG) <= 1.15 * lim
        drawn = [(w, cur[f"{n}_mean"]), (J.WG[m][::4], exact[m][::4])]
        ax.fill_between(w, cur[f"{n}_q05"], cur[f"{n}_q95"], zorder=2, **BAND)
        # StochSK and MaxEnt of ACFlow lie on each other on these data: a thin full line under a dashed one
        for key, sv in (("stoch", "StochSK"), ("maxent", "MaxEnt")):
            f = acflow_run / sv / n / "spectrum.txt"
            if f.exists():
                ws, As = np.loadtxt(f, unpack=True)
                ax.plot(ws, As, **STYLE[key])
                drawn.append((ws, As))
        ax.plot(*drawn[0], **STYLE["this"])
        ax.plot(*drawn[1], **STYLE["exact"])
        ax.set_xlim(-lim, lim)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, min_n_ticks=3))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
        ax.set_title(title(K.NAMES.get(it["family"], it["family"])))
        sc = [(key, score[i][sv]["w1"]) for key, sv in (("this", "poleflow"), ("stoch", "StochSK"), ("maxent", "MaxEnt"))
              if sv in score.get(i, {})]
        # a van Hove peak is not followed to its top: the axis ends a little above the 99.9% level of the exact curve
        panel(ax, k, drawn, 1.12 * max(float(cur[f"{n}_q95"].max()), float(np.quantile(exact[m], 0.999))), sc)
        if k % 3 == 0:
            ax.set_ylabel(A_LABEL)
        if k >= 3:
            ax.set_xlabel(W_LABEL)
    legend(fig, ["exact", "this", ("stoch", "StochSK"), ("maxent", "MaxEnt")], scores=bool(score))
    save(fig, out, "lattice_spectra")


# ---------------------------------------------------------------------------------------------
def peaks(run, out, beta=8.0, noise=1e-3):
    """Lorentzians, Gaussians and pole sets with complex residues: the first two draws of each family."""
    run = Path(run)
    tag = f"basic_b{beta:g}_n{noise:g}"
    d, cur = json.load(open(run / f"{tag}.json")), np.load(run / f"{tag}.curves.npz")
    w = np.linspace(-6.0, 6.0, 1201)                    # the grid of basic_spectra_judge.SHOW
    families = list(dict.fromkeys(r["family"] for r in d["rows"]))
    rows = [r for fam in families for r in [r for r in d["rows"] if r["family"] == fam and f"c{r['index']}" in cur][:2]]
    fig, axes = plt.subplots(4, 4, figsize=(WIDTH, 5.1), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.075, top=0.96, wspace=0.27, hspace=0.34)
    for k, (ax, r) in enumerate(zip(axes.flat, rows)):
        A, mean, q05, q95, me = cur[f"c{r['index']}"]
        ax.fill_between(w, q05, q95, zorder=2, **BAND)
        ax.plot(w, me, **STYLE["maxent"])
        ax.plot(w, mean, **STYLE["this"])
        ax.plot(w, A, **STYLE["exact"])
        ax.set_xlim(-6, 6)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(3))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, min_n_ticks=2))
        ax.set_title(title(r["family"]))
        panel(ax, k, [(w, A), (w, mean), (w, me)], 1.12 * float(max(A.max(), mean.max(), me.max())),
              [("this", r["fit"]["w1"]), ("maxent", r["maxent_w1"])])
        if k % 4 == 0:
            ax.set_ylabel(A_LABEL)
        if k >= len(rows) - 4:                          # the last panel of its column
            ax.set_xlabel(W_LABEL)
            ax.tick_params(labelbottom=True)
    for ax in axes.flat[len(rows):]:
        ax.axis("off")
    free = matplotlib.transforms.Bbox.union([a.get_position() for a in axes.flat[len(rows):]])
    legend(fig, ["exact", "this", ("maxent", "MaxEnt")], loc="center", ncol=1, labelspacing=0.7,
           bbox_to_anchor=(free.x0 + 0.5 * free.width, free.y0 + 0.5 * free.height))
    save(fig, out, "peaks")


def lines(run, out, beta=8.0, noise=1e-3):
    """Exactly diagonalised models (their spectra are lines), with the spectrum stated to be discrete."""
    import known_answers as K
    run = Path(run)
    tag = f"known_stated_b{beta:g}_n{noise:g}"
    res, cur = json.load(open(run / f"{tag}.json")), np.load(run / f"{tag}.npz")
    rows = [r for r in res["rows"] if r["kind"] == "discrete"]
    fig, axes = plt.subplots(3, 4, figsize=(WIDTH, 4.45))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.09, top=0.885, wspace=0.27, hspace=0.42)
    for k, (ax, r) in enumerate(zip(axes.flat, rows)):
        i = r["k"]
        w, q, me, ex = cur[f"w{i}"], cur[f"q{i}"], cur[f"me{i}"], cur[f"ex{i}"]
        ln = cur[f"ln{i}"] if f"ln{i}" in cur else np.zeros((2, 1))
        # a sharp line's band can tower over everything else: the axis stops at 4x the peak of the mean
        top = 1.12 * float(max(min(q[2].max(), 4.0 * q[1].max()), me.max()))
        scale = 0.9 * top / ex[1].max()                 # one scale for the exact lines and the fitted ones
        on, big = ln[1] > 2e-3, ex[1] > 2e-3
        ax.fill_between(w, q[0], q[2], zorder=2, **BAND)
        ax.plot(w, me, **STYLE["maxent"])
        ax.plot(w, q[1], **STYLE["this"])
        ax.vlines(ln[0][on], 0, np.minimum(ln[1][on] * scale, top), **STICK["this"])
        ax.vlines(ex[0][big], 0, ex[1][big] * scale, **STICK["exact"])
        ax.set_xlim(float(w[0]), float(w[-1]))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, min_n_ticks=2))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
        ax.set_title(title(K.NAMES.get(r["family"], r["family"])))
        panel(ax, k, [(w, q[1]), (w, me), (ex[0][big], ex[1][big] * scale)], top,
              [("this", r["w1"]["model"]), ("maxent", r["w1"]["maxent"])])
        if k % 4 == 0:
            ax.set_ylabel(A_LABEL)
        if k >= len(rows) - 4:
            ax.set_xlabel(W_LABEL)
    legend(fig, ["exact lines", "this", "this lines", ("maxent", "MaxEnt")])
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
