"""Two runs of the judges on the same data, case by case: ACT100, basic spectra, line fit.

    python scripts/judges/compare_runs.py OUT NEW [OLD=F3L_60k_s1]

NEW and OLD are the names the judges' folders carry (`out/actest/<name>_n1e-3`,
`out/step3/basic_spectra_<name>`, `out/step3/line_fit_<name>`); a suite that one of the
two has not run is left out.  Every case is put in a group by what the new run reports:
the first fit as it is, the firmer second fit, or the positive fit.  Per suite, setting and
group: W1 of the mean spectrum (geometric mean) and its ratio, how many cases moved by more
than a tenth, how often the 50% and 90% intervals hold the exact weight, their width, the
time.  Writes OUT.json and OUT.png.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TOL = 1e-6
GROUPS = ("first fit kept", "firmer fit made", "positive fit made")
COLOURS = dict(zip(GROUPS, ("#b9b8b3", "#2a78d6", "#c8862a")))
gm = lambda v: float(np.exp(np.mean(np.log(np.maximum(v, 1e-12))))) if len(v) else float("nan")


def group(fit):
    return GROUPS[2] if fit.get("positive_fit") else GROUPS[1] if fit.get("firm_fit") else GROUPS[0]


def act(name, noise):
    rows = {}
    for f in sorted(glob.glob(f"out/actest/{name}_n{noise}/actest_rows.shard*.json")):
        for r in json.load(open(f))["rows"]:
            rows[r["name"]] = {"key": r["name"], "kind": {"FG": "Gaussian peaks", "FD": "narrow peaks"}[r["class"]],
                               "fit": r, "seconds": r["seconds"]}
    return rows


def judge(path):
    if not os.path.exists(path):
        return {}
    return {r["index"]: {"key": r["index"], "kind": r.get("kind", "basic spectra"), "family": r["family"],
                         "fit": r["fit"], "seconds": r["seconds"]} for r in json.load(open(path))["rows"]}


def suites(new, old):
    for n in ("1e-3", "1e-4"):
        yield f"ACT100, error bar {n}", act(new, n), act(old, n)
    for stem, label in (("basic_spectra", "basic spectra"), ("line_fit", "exact answers")):
        for f in sorted(glob.glob(f"out/step3/{stem}_{new}/{stem.split('_')[0]}*_b*.json")):
            base = os.path.basename(f)
            if ".shard" in base:
                continue
            tag = base[:-5].replace("basic_", "").replace("line_fit_", "").replace("stated_", "stated discrete, ")
            yield f"{label}, {tag}", judge(f), judge(f"out/step3/{stem}_{old}/{base}")


def cover(rows):
    q = np.concatenate([np.array(r["fit"]["reported"]) for r in rows])
    t = np.concatenate([np.array(r["fit"]["truth"]) for r in rows])
    return (float(((q[:, 1] - TOL <= t) & (t <= q[:, 2] + TOL)).mean()),
            float(((q[:, 0] - TOL <= t) & (t <= q[:, 3] + TOL)).mean()), float(np.mean(q[:, 3] - q[:, 0])))


def main():
    out, new = sys.argv[1], sys.argv[2]
    old = sys.argv[3] if len(sys.argv) > 3 else "F3L_60k_s1"
    summary, points, total = {}, {}, {}
    for label, A, B in suites(new, old):
        keys = [k for k in A if k in B]
        if not keys:
            continue
        cells = {}
        for k in keys:
            cells.setdefault((A[k]["kind"], group(A[k]["fit"])), []).append(k)
        for (kind, g), ks in sorted(cells.items()):
            a, b = [A[k] for k in ks], [B[k] for k in ks]
            wa, wb = np.array([r["fit"]["w1"] for r in a]), np.array([r["fit"]["w1"] for r in b])
            r = wa / np.maximum(wb, 1e-12)
            ca, cb = cover(a), cover(b)
            row = {"cases": len(ks), "w1_old": gm(wb), "w1_new": gm(wa), "ratio": gm(r),
                   "worse_by_a_tenth": int((r > 1.1).sum()), "better_by_a_tenth": int((r < 1 / 1.1).sum()),
                   "in50_old": cb[0], "in50_new": ca[0], "in90_old": cb[1], "in90_new": ca[1],
                   "width_ratio": ca[2] / max(cb[2], 1e-12),
                   "seconds_old": float(np.median([x["seconds"] for x in b])),
                   "seconds_new": float(np.median([x["seconds"] for x in a]))}
            if g != GROUPS[0] and "family" in a[0]:
                fam = {}
                for x, v in zip(a, r):
                    fam.setdefault(x["family"], []).append(v)
                row["families"] = {f: [len(v), gm(v)] for f, v in fam.items()}
            summary[f"{label} | {kind} | {g}"] = row
            print(f"{label:44s} {kind:15s} {g:17s} {len(ks):3d}: W1 {row['w1_old']:.4f} -> {row['w1_new']:.4f} "
                  f"(ratio {row['ratio']:.3f}; worse by a tenth {row['worse_by_a_tenth']}, better {row['better_by_a_tenth']})  "
                  f"in 50/90 {cb[0]:.2f}/{cb[1]:.2f} -> {ca[0]:.2f}/{ca[1]:.2f}  width x{row['width_ratio']:.2f}  "
                  f"{row['seconds_old']:.0f}s -> {row['seconds_new']:.0f}s")
            if "families" in row:
                print("        " + ", ".join(f"{f} {n}: {v:.2f}" for f, (n, v) in row["families"].items()))
            suite = label.split(",")[0] + (", stated discrete" if "stated" in label else "")
            points.setdefault(suite, []).extend((float(x), float(y), g) for x, y in zip(wb, wa))
            total.setdefault((suite, kind, g), []).extend(r.tolist())
    for (suite, kind, g), v in sorted(total.items()):
        v = np.array(v)
        summary[f"all settings | {suite} | {kind} | {g}"] = {
            "cases": len(v), "ratio": gm(v), "worse_by_a_tenth": int((v > 1.1).sum()),
            "better_by_a_tenth": int((v < 1 / 1.1).sum())}
        print(f"all settings: {suite:32s} {kind:15s} {g:17s} {len(v):4d}: ratio {gm(v):.3f}  worse by a tenth "
              f"{int((v > 1.1).sum())}  better {int((v < 1 / 1.1).sum())}")
    json.dump(summary, open(out + ".json", "w"), indent=1)
    fig, axes = plt.subplots(1, max(len(points), 1), figsize=(4.6 * max(len(points), 1), 4.4), squeeze=False)
    for ax, (suite, pts) in zip(axes[0], points.items()):
        x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        lo, hi = max(min(x.min(), y.min()) * 0.7, 1e-4), max(x.max(), y.max()) * 1.4
        ax.plot([lo, hi], [lo, hi], color="#7d7c78", lw=1)
        for g in GROUPS:
            m = np.array([p[2] == g for p in pts])
            if m.any():
                ax.scatter(x[m], y[m], s=14, color=COLOURS[g], label=f"{g} ({int(m.sum())})")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"W1, {old}"); ax.set_ylabel(f"W1, {new}")
        ax.set_title(suite, fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=140)
    print(f"-> {out}.json, {out}.png")


if __name__ == "__main__":
    main()
