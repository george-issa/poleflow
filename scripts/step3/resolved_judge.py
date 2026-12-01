"""The resolution-matched windows of the report, judged against exact answers.

The report leads with the weight in windows whose edges are as soft as the
resolution of the data (`poleflow.resolution`), with the range the data alone
allow and the posterior interval.  This judge runs the report, as a user
would, on spectra whose window weights are known exactly, and counts how often
each of the two statements holds the exact weight, how wide they are, and how
far the posterior mean and MaxEnt are from it.

    python scripts/step3/resolved_judge.py run OUT FLOW SUITE BETA NOISE [DTAU=0.125] [SHARD NSHARDS]
    python scripts/step3/resolved_judge.py fig OUT [TABLE.json]

SUITE is one of

    known       the exactly solvable models: lattice spectra and exactly
                diagonalised line spectra (the known-answer judge's truths)
    density:N   bands of N lines under a semicircle (N = 0: nothing), the
                spectra on which sharp windows fail (TRAINING.md (xxxiii))
    basic       Lorentzians, Gaussians and pole sets

`run` writes OUT/<suite>_b<beta>_n<noise>[_dt<dtau>][.shard<k>].json and the
accepted samples' poles beside it (.npz), so that other windows or another
band table can be scored without fitting again.  `fig` writes
OUT/resolved.{json,png}; with TABLE.json (a band table holding a `resolved`
entry, e.g. the checkpoint's .bands.json) the posterior intervals are formed
again from the stored sample weights at the table's levels, by the report's
own rule.
"""
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/step3")
sys.path.insert(0, "scripts/eval")
warnings.filterwarnings("ignore")

import numpy as np
import torch

S = int(os.environ.get("JUDGE_SAMPLES", 64))
DISCRETE = os.environ.get("JUDGE_DISCRETE", "") == "1"     # state that the spectrum is a set of lines
# arm (positivity_arm.py): the fit's tolerance for negative weight; "off" for none; unset: the default
NEG_TOL = os.environ.get("JUDGE_NEG_TOL") or None
NEG_TOL = NEG_TOL if NEG_TOL in (None, "off") else float(NEG_TOL)
BLUE, PALE, INK, ORANGE = "#2a78d6", "#b9b8b2", "#0b0b0b", "#eb6834"


def suite_items(suite, beta):
    """(items, seed of the noise draw per item, exact sharp-window weights per item)."""
    import exact_models_judge as J
    import floor_option_judge as F
    from poleflow.posterior import DEFAULT_WINDOWS
    if suite == "known":
        its = J.make_truths(beta) + F.extra_discrete(beta, 2)
        return its, [J.SEED] * len(its), [[t for t, _ in F.true_windows(it, DEFAULT_WINDOWS)] for it in its]
    if suite.startswith("density:"):
        import line_density_judge as D
        its = D.items(int(suite.split(":")[1]), beta, 12)
        return its, [J.SEED] * len(its), [[t for t, _ in F.true_windows(it, DEFAULT_WINDOWS)] for it in its]
    if suite == "basic":
        import basic_spectra_judge as B
        its = B.items(beta, 10)
        return its, [100 + i for i in range(len(its))], [[t for t, _ in B.exact_windows(it, DEFAULT_WINDOWS)]
                                                         for it in its]
    raise SystemExit(f"unknown suite {suite!r}")


def exact_weights(item, reso, windows):
    """Exact weights of a truth in resolution-matched windows."""
    if item["kind"] == "discrete":
        sp = item["spectrum"]
        return reso.weights_of_lines(sp.energies, sp.weights / sp.weights.sum(), windows)
    tr = item["truth"]                                   # the spectrum on the nodes that made the data
    wts = (tr.A[0].double() * tr.quad.weights.double()).numpy()
    return reso.weights_of_lines(tr.quad.nodes.double().numpy() / tr.beta, wts / wts.sum(), windows)


def run(out, flow_path, suite, beta, noise, shard=0, nshards=1):
    import exact_models_judge as J
    from poleflow.evaluation import cases as C
    from poleflow.evaluation import methods as M
    from poleflow.models.flow import load_flow
    from poleflow.posterior import continue_posterior
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    flow = load_flow(flow_path).eval()
    import poleflow.models.flow as flow_module
    if NEG_TOL is not None:
        flow_module.NEGATIVE_WEIGHT_TOLERANCE = None if NEG_TOL == "off" else NEG_TOL
    items, seeds, sharp_truth = suite_items(suite, beta)
    tag = f"{suite.replace(':', '')}_b{beta:g}_n{noise:g}" + ("" if J.DTAU == 0.125 else f"_dt{J.DTAU:g}") \
        + ("_discrete" if DISCRETE else "") + (f".shard{shard}" if nshards > 1 else "")
    rows, poles = [], {}
    for i, item in enumerate(items):
        if i % nshards != shard:
            continue
        inst = C.draw(item["truth"], noise, seeds[i])
        t0 = time.time()
        rep = continue_posterior(flow, inst.G, inst.truth.x, beta, inst.sigma, inst.isr, n_samples=S,
                                 omega=J.WG, bounds=True, discrete=DISCRETE,
                                 generator=torch.Generator().manual_seed(9))
        reso = rep.resolution
        wins = [tuple(r["window"]) for r in rep.resolved]
        p = rep.poles
        w = reso.weights_of_poles(p.eps, p.gamma, p.a, p.b, wins)
        me = M.make_method("maxent").synthetic(inst)
        d = rep.diagnostics
        row = {"index": i, "suite": suite, "family": item["family"], "kind": item["kind"],
               "seconds": time.time() - t0, "accepted": d["accepted_fraction"],
               "chi2": float(np.median(rep.chi2)) if len(rep.chi2) else None, "chi2_target": rep.chi2_target,
               "curve": {"omega": np.round(np.asarray(rep.omega), 5).tolist(),
                         "mean": np.round(np.asarray(rep.band["mean"]), 6).tolist(),
                         "q50": np.round(np.asarray(rep.band["q50"]), 6).tolist()},
               "line_shape": bool(d.get("line_shape_readings")), "line_fit": bool(d.get("line_fit")),
               "relative_error_bar": d["relative_error_bar"], "warnings": list(rep.warnings),
               "resolution": reso.describe(),
               "resolved": {"edges": [hi for _, hi in wins[:-1]],
                            "widths": [r["edge_widths"][1] for r in rep.resolved[:-1]],
                            "truth": exact_weights(item, reso, wins).tolist(),
                            "reported": [[r["q05"], r["q25"], r["q75"], r["q95"]] for r in rep.resolved],
                            "range": [[r["lo"], r["hi"]] for r in rep.resolved],
                            "mean": [r["mean"] for r in rep.resolved], "w": np.round(w, 7).tolist(),
                            "maxent": reso.weights_of_density(me.omega, me.A, wins).tolist()},
               "sharp": {"truth": sharp_truth[i],
                         "reported": [[r["q05"], r["q25"], r["q75"], r["q95"]] for r in rep.windows],
                         "range": [[r["lo"], r["hi"]] for r in rep.windows]}}
        rows.append(row)
        poles[f"p{i}"] = np.stack([getattr(p, k).double().numpy() for k in ("eps", "gamma", "a", "b")])
        t, q, rg = (np.array(row["resolved"][k]) for k in ("truth", "reported", "range"))
        ts, qs = np.array(row["sharp"]["truth"]), np.array(row["sharp"]["reported"])
        print(f"{suite:12s} #{i:3d} {item['family']:16s} {'flagged' if row['line_shape'] else '       '} "
              f"resolved: {int(((q[:, 0] <= t) & (t <= q[:, 3])).sum())}/{len(t)} in the 90% interval, "
              f"{int(((rg[:, 0] - 1e-6 <= t) & (t <= rg[:, 1] + 1e-6)).sum())}/{len(t)} in the data-alone range "
              f"(width {np.nanmean(rg[:, 1] - rg[:, 0]):.3f}) | sharp: "
              f"{int(((qs[:, 0] <= ts) & (ts <= qs[:, 3])).sum())}/{len(ts)} | {row['seconds']:.0f}s", flush=True)
        with open(out / f"{tag}.json", "w") as fh:
            json.dump({"flow": flow_path, "suite": suite, "beta": beta, "noise": noise, "dtau": J.DTAU,
                       "samples": S, "stated_discrete": DISCRETE, "negative_weight_tolerance": flow_module.NEGATIVE_WEIGHT_TOLERANCE,
                       "rows": rows}, fh, default=float)
        np.savez_compressed(out / f"{tag}.poles.npz", **poles)
    print(f"-> {out / tag}.json")


def restate(row, table):
    """The posterior intervals of the resolved windows at the levels of ``table``, by the report's rule."""
    from poleflow.posterior import band_levels, central_interval
    r = row["resolved"]
    lev = band_levels(table, row["relative_error_bar"], row["beta"])
    w = np.array(r["w"])
    pad = row["relative_error_bar"] if row["line_fit"] else 0.0
    out = []
    for k, (lo, hi) in enumerate(r["range"]):
        (q05, q95), (q25, q75) = central_interval(w[:, k], lev[0.9]), central_interval(w[:, k], lev[0.5])
        q = [q05 - pad, q25 - pad, q75 + pad, q95 + pad]
        if lo == lo and not (q[3] < lo - 1e-6 or q[0] > hi + 1e-6):
            q = [min(max(v, max(lo, 0.0)), hi) for v in q]
        out.append(q)
    return out


def load(out):
    """All rows of a run directory.  The exact sharp-window weights of the lattice spectra are
    computed again here: runs made before `floor_option_judge.true_windows` counted the weight
    beyond the frequency grid stored them shifted (TRAINING.md (xl))."""
    import exact_models_judge as J
    import floor_option_judge as F
    from poleflow.posterior import DEFAULT_WINDOWS
    rows, lattice = [], {}
    for f in sorted(Path(out).glob("*.json")):
        if f.name.startswith("resolved"):
            continue
        d = json.load(open(f))
        for r in d["rows"]:
            r.update(beta=d["beta"], noise=d["noise"], dtau=d["dtau"], stated=d.get("stated_discrete", False))
            if r["suite"] == "known" and r["kind"] == "continuum":
                if d["beta"] not in lattice:
                    lattice[d["beta"]] = J.make_truths(d["beta"])
                it = lattice[d["beta"]][r["index"]]
                assert it["family"] == r["family"]
                r["sharp"]["truth"] = [t for t, _ in F.true_windows(it, DEFAULT_WINDOWS)]
            rows.append(r)
    return rows


def group_of(r):
    said = ", stated to be discrete" if r.get("stated") else ""
    if r["suite"].startswith("density"):
        return "bands of lines" + said
    if r["suite"] == "basic":
        return "Lorentzians, Gaussians, pole sets" + said
    return ("exact lattice spectra" if r["kind"] == "continuum" else "exactly diagonalised lines") + said


def tally(rows, table=None):
    """Per group and setting: coverage of the posterior intervals (resolved and sharp), of the
    data-alone range, widths, and the window-weight error of the posterior mean and of MaxEnt."""
    acc = {}
    for r in rows:
        key = (group_of(r), r["beta"], r["noise"], r["dtau"])
        a = acc.setdefault(key, {k: [] for k in ("h50", "h90", "w90", "in_range", "range_w", "solved", "s50",
                                                 "s90", "sw90", "err", "err_me", "spectra_hit", "flag")})
        rr = r["resolved"]
        t, rg = np.array(rr["truth"]), np.array(rr["range"])
        q = np.array(restate(r, table) if table else rr["reported"])
        a["h50"] += list((q[:, 1] - 1e-6 <= t) & (t <= q[:, 2] + 1e-6))
        a["h90"] += list((q[:, 0] - 1e-6 <= t) & (t <= q[:, 3] + 1e-6))
        a["w90"] += list(q[:, 3] - q[:, 0])
        ok = np.isfinite(rg).all(1)
        a["solved"] += list(ok)
        a["in_range"] += list((rg[ok, 0] - 1e-6 <= t[ok]) & (t[ok] <= rg[ok, 1] + 1e-6))
        a["range_w"] += list(rg[ok, 1] - rg[ok, 0])
        a["err"].append(float(np.abs(np.array(rr["mean"]) - t).mean()))
        a["err_me"].append(float(np.abs(np.array(rr["maxent"]) - t).mean()))
        ts, qs = np.array(r["sharp"]["truth"]), np.array(r["sharp"]["reported"])
        a["s50"] += list((qs[:, 1] - 1e-6 <= ts) & (ts <= qs[:, 2] + 1e-6))
        a["s90"] += list((qs[:, 0] - 1e-6 <= ts) & (ts <= qs[:, 3] + 1e-6))
        a["sw90"] += list(qs[:, 3] - qs[:, 0])
        a["flag"].append(r["line_shape"])
    res = []
    for (grp, beta, noise, dtau), a in sorted(acc.items()):
        res.append({"group": grp, "beta": beta, "noise": noise, "dtau": dtau, "spectra": len(a["err"]),
                    "windows": len(a["h90"]), "flagged": int(np.sum(a["flag"])),
                    "resolved_50": float(np.mean(a["h50"])), "resolved_90": float(np.mean(a["h90"])),
                    "resolved_width_90": float(np.mean(a["w90"])),
                    "data_alone_inside": int(np.sum(a["in_range"])), "data_alone_solved": int(np.sum(a["solved"])),
                    "data_alone_width": float(np.mean(a["range_w"])) if a["range_w"] else float("nan"),
                    "sharp_50": float(np.mean(a["s50"])), "sharp_90": float(np.mean(a["s90"])),
                    "sharp_width_90": float(np.mean(a["sw90"])),
                    "error_mean": float(np.mean(a["err"])), "error_maxent": float(np.mean(a["err_me"]))})
    return res


def pooled(res, grp):
    sel = [r for r in res if r["group"] == grp]
    n = sum(r["windows"] for r in sel)
    f = lambda k: sum(r[k] * r["windows"] for r in sel) / max(n, 1)
    return {"group": grp, "spectra": sum(r["spectra"] for r in sel), "windows": n,
            "resolved_50": f("resolved_50"), "resolved_90": f("resolved_90"),
            "resolved_width_90": f("resolved_width_90"), "sharp_50": f("sharp_50"), "sharp_90": f("sharp_90"),
            "data_alone_inside": sum(r["data_alone_inside"] for r in sel),
            "data_alone_solved": sum(r["data_alone_solved"] for r in sel),
            "data_alone_width": f("data_alone_width"),
            "error_mean": float(np.mean([r["error_mean"] for r in sel])),
            "error_maxent": float(np.mean([r["error_maxent"] for r in sel]))}


def fig(out, table_path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    table = None
    if table_path:
        table = json.load(open(table_path))
        table = table.get("resolved", table)
    rows = load(out)
    res = tally(rows, table)
    base = ("exact lattice spectra", "exactly diagonalised lines", "bands of lines",
            "Lorentzians, Gaussians, pole sets")
    groups = [g for g in base + tuple(b + ", stated to be discrete" for b in base)
              if any(r["group"] == g for r in res)]
    pools = [pooled(res, g) for g in groups]
    print(f"{len(rows)} spectra; posterior intervals {'at the levels of ' + str(table_path) if table else 'as the runs stated them'}")
    print(f"{'group':36s} {'beta':>4s} {'noise':>7s} {'dtau':>5s} {'n':>3s}  resolved 50/90 (width)   data alone (width)      "
          f"sharp 50/90 (width)    error: mean / MaxEnt")
    for r in res + pools:
        print(f"{r['group']:36s} {r.get('beta', 0):4g} {r.get('noise', 0):7.0e} {r.get('dtau', 0):5g} {r['spectra']:3d}  "
              f"{r['resolved_50']:.2f} / {r['resolved_90']:.2f} ({r['resolved_width_90']:.4f})   "
              f"{r['data_alone_inside']:4d} of {r['data_alone_solved']:4d} ({r['data_alone_width']:.3f})   "
              f"{r['sharp_50']:.2f} / {r['sharp_90']:.2f}" + (f" ({r['sharp_width_90']:.3f})" if "sharp_width_90" in r else " " * 8)
              + f"    {r['error_mean']:.4f} / {r['error_maxent']:.4f}")
    with open(out / "resolved.json", "w") as fh:
        json.dump({"table": table_path, "settings": res, "pooled": pools}, fh, indent=1)
    f, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    x = np.arange(len(pools))
    for ax, key, lvl, ttl in ((axes[0], "50", 0.5, "50% intervals"), (axes[1], "90", 0.9, "90% intervals")):
        ax.bar(x - 0.2, [p[f"sharp_{key}"] for p in pools], 0.38, color=PALE, label="windows with sharp edges")
        ax.bar(x + 0.2, [p[f"resolved_{key}"] for p in pools], 0.38, color=BLUE,
               label="windows with edges as soft as the resolution")
        ax.axhline(lvl, color=INK, lw=0.9, ls="--")
        ax.set_ylim(0, 1.22)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xticks(x, [g.replace(", ", ",\n").replace(" lines", "\nlines").replace(" spectra", "\nspectra")
                          for g in groups], fontsize=8.5)
        ax.set_title(f"exact weight inside the posterior {ttl}", fontsize=10)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax = axes[2]
    ax.bar(x - 0.2, [p["data_alone_width"] for p in pools], 0.38, color=PALE, label="allowed by the data alone")
    ax.bar(x + 0.2, [p["resolved_width_90"] for p in pools], 0.38, color=BLUE, label="posterior 90% interval")
    for xi, p in zip(x, pools):
        ax.text(xi - 0.2, p["data_alone_width"], f"{p['data_alone_inside']} of\n{p['data_alone_solved']}\ninside",
                ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, [g.replace(", ", ",\n").replace(" lines", "\nlines").replace(" spectra", "\nspectra")
                      for g in groups], fontsize=8.5)
    ax.set_ylim(0, 1.3 * max(p["data_alone_width"] for p in pools))
    ax.set_title("width of the two statements, windows with soft edges", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for ax in axes:
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    f.savefig(out / "resolved.png", dpi=150)
    print(f"-> {out / 'resolved.png'}")


if __name__ == "__main__":
    if sys.argv[1] == "fig":
        fig(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        a = sys.argv[2:]
        if len(a) > 5:
            os.environ["JUDGE_DTAU"] = a[5]
        run(a[0], a[1], a[2], float(a[3]), float(a[4]), *(int(v) for v in a[6:8]))
