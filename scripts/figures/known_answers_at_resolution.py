"""The known answers again, drawn at the resolution of the data.

The galleries of `known_answers.py` draw the exact spectrum against the curve of
the report.  Where the two do not overlap there are two possible reasons: the
exact spectrum has detail the data do not hold, or the model is wrong about
something the data do hold.  This script separates them.  The exact spectrum,
the samples of the report and MaxEnt are all smoothed over one resolvable cell
of the data (`PosteriorReport.resolved_band`, the width of the edges of the
first table) and compared again; and the exact G(tau) is scored against the
data next to the samples.

    python scripts/figures/known_answers_at_resolution.py OUT FLOW BETA NOISE [samples=200]
    python scripts/figures/known_answers_at_resolution.py fig OUT BETA NOISE

Writes OUT/at_resolution_b<beta>_n<noise>.{json,npz,png}.  The data and the
samples are those of the gallery (same seeds).
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/eval")
sys.path.insert(0, "scripts/figures")
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

import exact_models_judge as J
import known_answers as K

MODEL, ME, INK, FAINT = "#2a78d6", "#7d7c78", "#0b0b0b", "#b9b8b3"


def smooth(res, w_src, A_src, w_out, cells):
    """A density on a grid, smoothed like the samples in `resolved_band`: its cumulative weight
    is smoothed with a Gaussian of `cells` resolvable cells and differentiated."""
    u = res.coordinate(w_out)
    du = cells / 20.0
    ug = np.arange(float(u.min()) - 8.0 * cells, float(u.max()) + 8.0 * cells + du, du)
    grid = res.frequency(ug)
    C_src = np.concatenate([[0.0], np.cumsum(0.5 * (A_src[1:] + A_src[:-1]) * np.diff(w_src))])
    C = np.interp(grid, w_src, C_src)
    C = gaussian_filter1d(C, cells / du, mode="nearest")
    return np.interp(u, ug, np.gradient(C, du)) * np.gradient(u, w_out)


def per_cell(res, w, inside):
    """Share of the resolvable cells of the plotted range where `inside` holds."""
    u = res.coordinate(w)
    return float(np.trapezoid(inside.astype(float), u) / (u[-1] - u[0]))


def run(out, flow_path, beta, noise, samples):
    from poleflow.evaluation import cases as C
    from poleflow.evaluation import methods as M
    from poleflow.models.flow import load_flow
    from poleflow.posterior import continue_posterior
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    flow = load_flow(flow_path).eval()
    torch.set_num_threads(4)
    rows, cur = [], {}
    for k, item in enumerate(J.make_truths(beta)):
        if item["kind"] != "continuum":
            continue
        inst = C.draw(item["truth"], noise, J.SEED)
        rep = continue_posterior(flow, inst.G, inst.truth.x, beta, inst.sigma, inst.isr, n_samples=samples,
                                 omega=J.WG, bounds=False, generator=torch.Generator().manual_seed(9))
        me = M.make_method("maxent").synthetic(inst)
        res, tr = rep.resolution, inst.truth
        half = K.half_range(item)
        w = np.linspace(-half, half, 1601)
        ex = np.interp(w, J.WG, item["A_grid"])
        raw = {q: np.interp(w, J.WG, rep.band[q]) for q in ("mean", "q05", "q95")}
        sm = rep.resolved_band(omega=w, cells=1.0)
        ex_s = smooth(res, J.WG, item["A_grid"], w, 1.0)
        me_s = smooth(res, me.omega, me.A, w, 1.0)
        # the exact G(tau) against the data, in the units of the samples' misfit
        r = inst.isr.double() @ ((inst.G - tr.G_clean).double() / inst.sigma.double()).reshape(-1)
        chi2_exact = float((r ** 2).mean())
        # the first table: exact weights in its windows
        wins = [tuple(t["window"]) for t in rep.resolved]
        wts = (tr.A[0] * tr.quad.weights).double().numpy()
        true = res.weights_of_lines(tr.quad.nodes.double().numpy() / beta, wts / wts.sum(), wins)
        hit90 = [bool(t["q05"] - 1e-9 <= e <= t["q95"] + 1e-9) for t, e in zip(rep.resolved, true)]
        hit50 = [bool(t["q25"] - 1e-9 <= e <= t["q75"] + 1e-9) for t, e in zip(rep.resolved, true)]
        l1 = lambda a, b: float(np.trapezoid(np.abs(a - b), w))
        row = {"k": k, "family": item["family"], "half_range": half,
               "chi2_exact": chi2_exact, "chi2_samples_median": float(np.median(rep.chi2)),
               "chi2_target": float(rep.chi2_target),
               "l1_raw": l1(raw["mean"], ex), "l1_at_resolution": l1(sm["mean"], ex_s),
               "l1_maxent_raw": l1(np.interp(w, me.omega, me.A, left=0.0, right=0.0), ex),
               "l1_maxent_at_resolution": l1(me_s, ex_s),
               "inside_band_raw": per_cell(res, w, (ex >= raw["q05"]) & (ex <= raw["q95"])),
               "inside_band_at_resolution": per_cell(res, w, (ex_s >= sm["q05"]) & (ex_s <= sm["q95"])),
               "windows": len(wins), "windows_inside_90": int(sum(hit90)), "windows_inside_50": int(sum(hit50)),
               "width_at_0": float(res.width([0.0])[0]), "width_at_half_range": float(res.width([half])[0])}
        rows.append(row)
        cur[f"w{k}"] = w
        cur[f"c{k}"] = np.stack([ex, ex_s, sm["mean"], sm["q05"], sm["q95"], me_s, raw["mean"]]).astype(np.float32)
        print(f"{item['family']:16s} chi2 exact {chi2_exact:.2f} samples {row['chi2_samples_median']:.2f} | "
              f"distance raw {row['l1_raw']:.3f} at resolution {row['l1_at_resolution']:.3f} | exact inside the band "
              f"raw {row['inside_band_raw']:.2f} at resolution {row['inside_band_at_resolution']:.2f} | "
              f"windows {sum(hit90)} of {len(wins)}", flush=True)
    tag = f"at_resolution_b{beta:g}_n{noise:g}"
    with open(out / f"{tag}.json", "w") as fh:
        json.dump({"checkpoint": str(flow_path), "beta": beta, "noise": noise, "samples": samples, "rows": rows},
                  fh, indent=1, default=float)
    np.savez_compressed(out / f"{tag}.npz", **cur)
    draw(rows, cur, beta, noise, out / f"{tag}.png")


def draw(rows, cur, beta, noise, path):
    n = len(rows)
    ncol = 5
    nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.5 * nrow), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, r in zip(axes.flat, rows):
        w = cur[f"w{r['k']}"]
        ex, ex_s, m, lo, hi, me_s, _ = cur[f"c{r['k']}"]
        ax.plot(w, ex, color=FAINT, lw=0.9, label="exact, not smoothed")
        ax.fill_between(w, lo, hi, color=MODEL, alpha=0.25, lw=0, label="this model, 90% band")
        ax.plot(w, me_s, color=ME, lw=1.1, label="MaxEnt")
        ax.plot(w, m, color=MODEL, lw=1.8, label="this model, mean")
        ax.plot(w, ex_s, color=INK, lw=1.6, ls="--", label="exact")
        ax.set_ylim(0, 1.25 * float(max(ex_s.max(), hi.max())))
        ax.set_title(f"{K.NAMES.get(r['family'], r['family'])}\nweight in the wrong place: {r['l1_raw']:.3f} not smoothed, "
                     f"{r['l1_at_resolution']:.3f} here (MaxEnt {r['l1_maxent_at_resolution']:.3f})", fontsize=9)
        ax.grid(alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\omega$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$A(\omega)$ at the resolution of the data")
    h, l = axes.flat[0].get_legend_handles_labels()
    order = [4, 3, 1, 2, 0]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=5, frameon=False, fontsize=10,
               title="all but the faint line are smoothed over one resolvable cell of the data")
    med = lambda key: float(np.median([r[key] for r in rows]))
    fig.suptitle(f"The exact lattice spectra and the reconstructions, both at the resolution of the data: beta = {beta:g}, "
                 f"relative error bar {noise:g}\n"
                 f"weight in the wrong place (area between the mean curve and the exact one, of a total weight of 1), medians: "
                 f"not smoothed {med('l1_raw'):.2f} (MaxEnt {med('l1_maxent_raw'):.2f}), "
                 f"at the resolution {med('l1_at_resolution'):.3f} (MaxEnt {med('l1_maxent_at_resolution'):.3f})", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("->", path)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "fig":                                  # redraw from the stored curves: fig OUT BETA NOISE
        tag = Path(a[1]) / f"at_resolution_b{float(a[2]):g}_n{float(a[3]):g}"
        draw(json.load(open(f"{tag}.json"))["rows"], np.load(f"{tag}.npz"), float(a[2]), float(a[3]), f"{tag}.png")
    else:
        run(a[0], a[1], float(a[2]), float(a[3]), int(a[4]) if len(a) > 4 else 200)
