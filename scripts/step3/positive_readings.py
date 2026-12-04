"""Does a reading of the first fit tell where the positive fit helps?

    python scripts/step3/positive_readings.py collect act NOISE CLASS SHARD NSHARDS
    python scripts/step3/positive_readings.py collect basic BETA NOISE SHARD NSHARDS
    JUDGE_DTAU=0.1 python scripts/step3/positive_readings.py collect lines BETA NOISE
    python scripts/step3/positive_readings.py fig OUT

`collect` runs the first fit alone on the cases where a run with positive="auto" made the
positive fit (ACT, BASIC, LINES below) and keeps the accepted pole sets, one file per case
in POLES.  `fig` sets readings of those pole sets (the share of the weight on poles no
wider than the trained floor; how far those poles spread, pooled over the samples and
inside one resolvable window of one sample; their number and its scatter between samples)
against the measured ratio of W1, positive fit over first fit, and looks for the best
threshold on each.  Writes OUT.json and OUT.png.
"""
import glob
import json
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/actest")
sys.path.insert(0, "scripts/step3")
sys.path.insert(0, "scripts/eval")
warnings.filterwarnings("ignore")

FLOW = "out/step3/F3L_60k_s1.pt"
POLES = "out/trigger/poles"
ACT = "F3L_60k_s1_pos"                               # out/actest/<ACT>_n<noise>: ACT100 with positive="auto"
BASIC = "out/next/firm100_basic"                     # basic spectra with positive="auto"
LINES = "out/step3/line_fit_F3L_60k_s1_pos"          # exact answers with positive="auto"
gm = lambda v: float(np.exp(np.mean(np.log(v)))) if len(v) else float("nan")


def collect(argv):
    import torch

    import poleflow.posterior as P
    from poleflow.models.flow import load_flow

    P.FIRM_FIT = False
    torch.set_num_threads(2)
    out = Path(POLES)
    out.mkdir(parents=True, exist_ok=True)
    flow = load_flow(FLOW).eval()


    def save(tag, rep, beta, w1, extra):
        p = rep.poles
        wins = np.array([r["window"] for r in rep.resolved])
        d = rep.diagnostics
        np.savez_compressed(out / f"{tag}.npz", eps=p.eps.numpy(), gamma=p.gamma.numpy(), a=p.a.numpy(), b=p.b.numpy(),
                            windows=wins, gmin=flow.coords.gamma_min / beta, beta=beta, w1=w1,
                            floor_factor=d.get("floor_factor", 1.0),
                            at_trained=d.get("weight_at_trained_width_floor", np.nan),
                            at_floor=d.get("weight_at_width_floor", np.nan), **extra)


    kind = argv[0]
    if kind == "act":
        from benchmark import DW, S, WG, cumulative
        noise, cls, shard, nsh = argv[1], argv[2], int(argv[3]), int(argv[4])
        data = Path(f"out/actest/data_n{noise}")
        tests = [t for t in json.load(open(data / "index.json"))["tests"] if t["positive"] and t["normalized"] and t["class"] == cls]
        for i, t in enumerate(tests):
            tag = f"act_{cls}_{noise}_{t['name']}"
            if i % nsh != shard or (out / f"{tag}.npz").exists():
                continue
            tau, G, _, _ = np.loadtxt(data / t["files"]["green"], unpack=True)
            om, A = np.loadtxt(data / t["files"]["spectrum"], unpack=True)
            beta = t["beta"]
            rep = P.continue_posterior(flow, torch.tensor(G), torch.tensor(tau / beta), beta, torch.tensor(np.full_like(G, t["noise"])),
                                       n_samples=S, omega=WG, generator=torch.Generator().manual_seed(9), positive=False)
            c = np.cumsum(rep.band["mean"]) * DW
            w1 = float(np.abs(c / c[-1] - cumulative(om, A)).sum() * DW)
            save(tag, rep, beta, w1, {"n_peaks": t["n_peaks"]})
            print(tag, f"W1 {w1:.4f}", flush=True)
    elif kind == "lines":
        import exact_models_judge as J
        import floor_option_judge as F
        from poleflow.evaluation import cases as C
        beta, noise = float(argv[1]), float(argv[2])
        dt = "" if J.DTAU == 0.125 else f"_dt{J.DTAU:g}"
        ref = {r["index"]: r for r in json.load(open(f"{LINES}/line_fit_b{beta:g}_n{noise:g}{dt}.json"))["rows"]}
        for i, item in enumerate(J.make_truths(beta) + F.extra_discrete(beta, 2)):
            tag = f"lines_b{beta:g}_n{noise:g}{dt}_{i:02d}"
            if (out / f"{tag}.npz").exists() or not ref[i]["fit"].get("positive_fit"):
                continue
            inst = C.draw(item["truth"], noise, J.SEED)
            rep = P.continue_posterior(flow, inst.G, inst.truth.x, beta, inst.sigma, inst.isr, n_samples=F.S, omega=J.WG,
                                       bounds=False, generator=torch.Generator().manual_seed(9), positive=False)
            save(tag, rep, beta, float("nan"), {"family": item["family"]})
            print(tag, item["family"], flush=True)
    else:
        import basic_spectra_judge as B
        import exact_models_judge as J
        import floor_option_judge as F
        from poleflow.evaluation import cases as C
        beta, noise, shard, nsh = float(argv[1]), float(argv[2]), int(argv[3]), int(argv[4])
        only = len(argv) < 6 or argv[5] == "1"
        ref = json.load(open(f"{BASIC}/basic_b{beta:g}_n{noise:g}.json"))["rows"]
        for i, item in enumerate(B.items(beta, 10)):
            tag = f"basic_b{beta:g}_n{noise:g}_{i:02d}"
            if i % nsh != shard or (out / f"{tag}.npz").exists() or (only and not ref[i]["fit"]["positive_fit"]):
                continue
            inst = C.draw(item["truth"], noise, 100 + i)
            rep = P.continue_posterior(flow, inst.G, inst.truth.x, beta, inst.sigma, inst.isr, n_samples=F.S, omega=J.WG,
                                       bounds=False, generator=torch.Generator().manual_seed(9), positive=False)
            w1 = J.w1_cdf(np.cumsum(rep.band["mean"]) * J.DW, item["cdf"])
            save(tag, rep, beta, w1, {"family": item["family"]})
            print(tag, item["family"], f"W1 {w1:.4f}", flush=True)


def readings(d):
    eps, gam, a = d["eps"].astype(float), d["gamma"].astype(float), d["a"].astype(float)
    g0, beta = float(d["gmin"]), float(d["beta"])
    nar = (gam <= 1.25 * g0) & (a > 0)
    w = np.where(nar, a, 0.0)
    share = float(np.median(w.sum(1) / np.clip(np.where(a > 0, a, 0).sum(1), 1e-300, None)))
    # pooled over samples: clusters of narrow poles closer than the trained minimum width
    e, ww = eps[nar], w[nar]
    o = np.argsort(e)
    e, ww = e[o], ww[o]
    cut = np.flatnonzero(np.diff(e) > g0) + 1
    var, tot, widest = 0.0, 0.0, 0.0
    for idx in np.split(np.arange(e.size), cut):
        W = ww[idx].sum()
        m = (ww[idx] * e[idx]).sum() / W
        v = (ww[idx] * (e[idx] - m) ** 2).sum() / W
        var += W * v
        tot += W
    pooled = float(np.sqrt(var / max(tot, 1e-300)))
    # within one sample: spread of its narrow poles inside each resolvable window
    wins = d["windows"]
    per = []
    for s in range(eps.shape[0]):
        v_s, t_s = 0.0, 0.0
        for lo, hi in wins:
            m = nar[s] & (eps[s] >= lo) & (eps[s] < hi)
            if m.sum() < 1:
                continue
            W = w[s][m].sum()
            mu = (w[s][m] * eps[s][m]).sum() / W
            v_s += (w[s][m] * (eps[s][m] - mu) ** 2).sum()
            t_s += W
        if t_s > 0:
            per.append(np.sqrt(v_s / t_s))
    within = float(np.median(per)) if per else float("nan")
    # number of narrow poles with weight per sample, and the spread of that number
    cnt = (nar & (a > 0.02 * a.sum(1, keepdims=True))).sum(1)
    return {"narrow_share": share, "pooled_over_floor": pooled / g0, "pooled_beta": pooled * beta,
            "within_over_floor": within / g0, "within_beta": within * beta,
            "narrow_poles": float(np.median(cnt)), "narrow_poles_sd": float(cnt.std()), "beta": beta}



def fig(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # measured ratios
    ratio = {}
    for n in ("1e-3", "1e-4"):
        A, B = {}, {}
        for f in glob.glob(f"out/actest/{ACT}_n{n}/actest_rows.shard*.json"):
            for r in json.load(open(f))["rows"]:
                B[r["name"]] = r
        for f in glob.glob(f"out/actest/F3L_60k_s1_n{n}/actest_rows.shard*.json"):
            for r in json.load(open(f))["rows"]:
                A[r["name"]] = r
        for k, r in B.items():
            if r["positive_fit"]:
                ratio[f"act_{r['class']}_{n}_{k}"] = r["w1"] / A[k]["w1"]
    for f in glob.glob(f"{BASIC}/basic_b*.json"):
        tag = os.path.basename(f)[:-5]
        a, c = json.load(open(f))["rows"], json.load(open(f"out/step3/basic_spectra_F3L_60k_s1/{tag}.json"))["rows"]
        for ra, rc in zip(a, c):
            if ra["fit"]["positive_fit"]:
                ratio[f"{tag}_{ra['index']:02d}"] = ra["fit"]["w1"] / rc["fit"]["w1"]
    for f in glob.glob(f"{LINES}/line_fit_b*.json"):
        tag = os.path.basename(f)[:-5].replace("line_fit_", "lines_")
        a, c = json.load(open(f))["rows"], json.load(open(f"out/step3/line_fit_F3L_60k_s1/{os.path.basename(f)}"))["rows"]
        for ra, rc in zip(a, c):
            if ra["fit"].get("positive_fit"):
                ratio[f"{tag}_{ra['index']:02d}"] = ra["fit"]["w1"] / max(rc["fit"]["w1"], 1e-12)


    rows = []
    for f in sorted(glob.glob(f"{POLES}/*.npz")):
        tag = os.path.basename(f)[:-4]
        if tag not in ratio:
            continue
        d = np.load(f, allow_pickle=True)
        r = readings(d)
        r.update(tag=tag, ratio=ratio[tag], group=re.sub(r"_(act100_)?\d+$", "", tag),
                 label=str(d["family"]) if "family" in d else f"{int(d['n_peaks'])} peaks")
        rows.append(r)
    groups = sorted({r["group"] for r in rows})
    for g in groups:
        sel = [r for r in rows if r["group"] == g]
        print(f"{g}: {len(sel)} cases, ratio {gm([r['ratio'] for r in sel]):.2f}")
        for r in sel:
            print(f"   {r['label']:16s} ratio {r['ratio']:.2f}  share {r['narrow_share']:.2f}  pooled/floor {r['pooled_over_floor']:.2f} "
                  f"(x beta {r['pooled_beta']:.2f})  within/floor {r['within_over_floor']:.2f} (x beta {r['within_beta']:.2f})  "
                  f"narrow poles {r['narrow_poles']:.0f} +- {r['narrow_poles_sd']:.1f}")
    keys = ("pooled_over_floor", "within_over_floor", "narrow_poles", "narrow_poles_sd", "narrow_share")
    fig, axes = plt.subplots(1, len(keys), figsize=(4.4 * len(keys), 4.2))
    cols = plt.cm.tab20(np.linspace(0, 1, max(len(groups), 2)))
    for ax, k in zip(axes, keys):
        for g, c in zip(groups, cols):
            sel = [r for r in rows if r["group"] == g]
            ax.scatter([max(r[k], 1e-3) for r in sel], [r["ratio"] for r in sel], s=16, color=c, label=g)
        ax.axhline(1.0, color="#7d7c78", lw=1)
        ax.set_yscale("log")
        if k.endswith("floor"):
            ax.set_xscale("log")
        ax.set_xlabel(k.replace("_", " "))
        ax.set_ylabel("W1, positive fit / first fit")
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=130)
    json.dump(rows, open(out + ".json", "w"), indent=1)
    # how a threshold on each reading would do
    x = np.array([[r[k] for k in keys] for r in rows])
    lr = np.log([r["ratio"] for r in rows])
    for j, k in enumerate(keys):
        best = None
        for thr in np.unique(np.round(x[:, j], 3)):
            for sign in (1, -1):
                make = (x[:, j] <= thr) if sign == 1 else (x[:, j] >= thr)
                score = lr[make].sum()                       # total log ratio of the cases where it is made
                if best is None or score < best[0]:
                    best = (score, thr, sign, int(make.sum()), int((lr[make] > np.log(1.1)).sum()), int(((~make) & (lr < -np.log(1.1))).sum()))
        print(f"{k}: best rule {'<=' if best[2] == 1 else '>='} {best[1]:.3g}: made on {best[3]} of {len(rows)}, mean log ratio over all "
              f"{best[0] / len(rows):+.3f} (all made: {lr.mean():+.3f}); made and worse by a tenth {best[4]}, not made though better {best[5]}")


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(sys.argv[2:])
    else:
        fig(sys.argv[2])
