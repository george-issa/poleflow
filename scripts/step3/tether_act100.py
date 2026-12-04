"""ACT100 with another strength of the tether of the fit (the first fit alone).

    python scripts/step3/tether_act100.py run DATA OUT FLOW SHARD NSHARDS LAM [CLASS]
    python scripts/step3/tether_act100.py fig OUT NOISE LAM=FOLDER [LAM=FOLDER ...]

`run` is `scripts/actest/benchmark.py run` with `lam` set, without the second fit and
without the positive fit; CLASS (FG, FD) keeps one class of tests.  `fig` sets the arms
beside one another on the tests they share: W1 of the mean (geometric mean), how often the
90% intervals hold the exact weight, their width, the error of the window means.  Writes
OUT.json and OUT.png.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/actest")
TOL = 1e-6


def run(data, out, flow, shard, nshards, lam, only):
    import poleflow.posterior as P
    P.POSITIVE_FIT = P.FIRM_FIT = False
    orig = P.continue_posterior
    P.continue_posterior = lambda *a, **k: orig(*a, **{**k, "lam": lam})
    import benchmark as B
    if only:                                        # one class of tests: the index with the others left out
        real_load = json.load

        def load(fh, *a, **k):
            d = real_load(fh, *a, **k)
            if isinstance(d, dict) and "tests" in d and getattr(fh, "name", "").endswith("index.json"):
                d["tests"] = [t for t in d["tests"] if t["class"] == only]
            return d

        B.json.load = load
    B.run(data, out, flow, shard, nshards)


def fig(out, noise, arms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gm = lambda v: float(np.exp(np.mean(np.log(v))))
    load = lambda d: {r["name"]: r for f in sorted(glob.glob(f"{d}/actest_rows.shard*.json")) for r in json.load(open(f))["rows"]}
    R = {lam: load(folder) for lam, folder in arms}
    names = sorted(set.intersection(*(set(v) for v in R.values())))
    summary = {}
    for cls in sorted({R[arms[0][0]][n]["class"] for n in names}):
        sel = [n for n in names if R[arms[0][0]][n]["class"] == cls]
        for lam, _ in arms:
            rows = [R[lam][n] for n in sel]
            t = np.concatenate([np.array(r["truth"]) for r in rows])
            q = np.concatenate([np.array(r["reported"]) for r in rows])
            m = np.concatenate([np.array(r["mean"]) for r in rows])
            c = {"tests": len(sel), "w1": gm([r["w1"] for r in rows]),
                 "in90": float(((q[:, 0] - TOL <= t) & (t <= q[:, 3] + TOL)).mean()),
                 "width90": float(np.mean(q[:, 3] - q[:, 0])), "window_error": float(np.abs(m - t).mean())}
            summary[f"{cls} {noise} lam {lam:g}"] = c
            print(f"{cls} {noise} lam {lam:6g}: {len(sel)} tests  W1 {c['w1']:.4f}  in the 90% interval {c['in90']:.2f}  "
                  f"width {c['width90']:.4f}  window error {c['window_error']:.5f}")
    json.dump(summary, open(out + ".json", "w"), indent=1)
    f, ax = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for cls in sorted({k.split()[0] for k in summary}):
        lams = [lam for lam, _ in arms]
        ax[0].plot(lams, [summary[f"{cls} {noise} lam {lam:g}"]["w1"] for lam in lams], "o-", label=cls)
        ax[1].plot(lams, [summary[f"{cls} {noise} lam {lam:g}"]["in90"] for lam in lams], "o-", label=cls)
    ax[1].axhline(0.9, color="#7d7c78", lw=1)
    for a, lab in zip(ax, ("W1 of the mean (geometric mean)", "exact weight in the 90% interval")):
        a.set_xscale("log"); a.set_xlabel("tether"); a.set_ylabel(lab); a.legend(frameon=False)
    f.suptitle(f"ACT100, error bar {noise}", fontsize=10)
    f.tight_layout()
    f.savefig(out + ".png", dpi=140)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]),
            sys.argv[8] if len(sys.argv) > 8 else None)
    else:
        fig(sys.argv[2], sys.argv[3], sorted((float(a.split("=", 1)[0]), a.split("=", 1)[1]) for a in sys.argv[4:]))
