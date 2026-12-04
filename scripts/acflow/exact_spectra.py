"""poleflow against the solvers of ACFlow on the lattice and line spectra with exact answers.

    python scripts/acflow/exact_spectra.py export DATA BETA NOISE
    julia --project=scripts/acflow scripts/acflow/solve.jl --data DATA --out RUN --solver StochSK \
          --beta BETA --wmin -30 --wmax 30 --nmesh 3001
    python scripts/acflow/exact_spectra.py model DATA OUT FLOW SHARD NSHARDS [positive]
    python scripts/acflow/exact_spectra.py score OUT DATA MODEL_RUN ACFLOW_RUN

`export` writes G(tau) of the 20 lattice spectra and 24 line spectra of the judges
(`scripts/eval/exact_models_judge.py`, `scripts/step3/floor_option_judge.py`) with white
noise of standard deviation NOISE, which is also the error bar, in the layout `solve.jl`
reads.  `model` runs the report on the same files.  `score` gives every method W1 (the area
between its cumulative weight and the exact one, both as shares of the weight between -30
and 30) and the error of the weight in the report's resolution-matched
windows.  Writes OUT.json and OUT.png.
"""
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/eval")
sys.path.insert(0, "scripts/step3")
warnings.filterwarnings("ignore")

import numpy as np

SOLVERS = ("MaxEnt", "StochAC", "StochSK")
NAMES = {"poleflow": "poleflow", "MaxEnt": "MaxEnt (ACFlow)", "StochAC": "StochAC (ACFlow)",
         "StochSK": "StochSK (ACFlow)"}
COLORS = {"poleflow": "#2a78d6", "MaxEnt": "#b9b8b3", "StochAC": "#c8862a", "StochSK": "#8a5fb5"}
KINDS = {"continuum": "lattice spectra", "discrete": "line spectra"}
gm = lambda v: float(np.exp(np.mean(np.log(np.maximum(v, 1e-12)))))


def truths(beta):
    import exact_models_judge as J
    import floor_option_judge as F
    return J, J.make_truths(beta) + F.extra_discrete(beta, 2)


def exact_weights(item, reso, windows):
    """Exact weights in resolution-matched windows (as `scripts/step3/resolved_judge.py`): the
    lines of a line spectrum, or the spectrum on the nodes that made the data, tails included."""
    if item["kind"] == "discrete":
        sp = item["spectrum"]
        return reso.weights_of_lines(sp.energies, sp.weights / sp.weights.sum(), windows)
    tr = item["truth"]
    wts = (tr.A[0].double() * tr.quad.weights.double()).numpy()
    return reso.weights_of_lines(tr.quad.nodes.double().numpy() / tr.beta, wts / wts.sum(), windows)


def export(data, beta, noise):
    J, items = truths(beta)
    data = Path(data)
    tests = []
    for i, it in enumerate(items):
        name = f"exact_{i:02d}_{it['family']}"
        x = it["truth"].x.double().numpy()
        Gc = it["truth"].G_clean[0].double().numpy()
        G = Gc + noise * np.random.default_rng(1000 + i).standard_normal(Gc.size)
        (data / name).mkdir(parents=True, exist_ok=True)
        np.savetxt(data / name / "green.txt", np.c_[x * beta, G, np.full_like(G, noise), Gc],
                   header=f"{name}, beta = {beta:g}, noise = {noise:g}\ntau  G_noisy  error_bar  G_exact")
        tests.append({"name": name, "index": i, "family": it["family"], "kind": it["kind"]})
    json.dump({"beta": beta, "noise": noise, "dtau": J.DTAU, "tests": tests}, open(data / "index.json", "w"), indent=1)
    print(f"{len(tests)} tests -> {data}")


def model(data, out, flow_path, shard, nshards, positive):
    import torch
    from poleflow.models.flow import load_flow
    from poleflow.posterior import continue_posterior
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = json.load(open(data / "index.json"))
    beta, noise = index["beta"], index["noise"]
    J, _ = truths(beta)
    flow = load_flow(flow_path).eval()
    rows = []
    for t in index["tests"]:
        if t["index"] % nshards != shard:
            continue
        tau, G, err, _ = np.loadtxt(data / t["name"] / "green.txt", unpack=True)
        t0 = time.time()
        rep = continue_posterior(flow, torch.tensor(G), torch.tensor(tau / beta), beta, torch.tensor(err), n_samples=64,
                                 omega=J.WG, bounds=False, generator=torch.Generator().manual_seed(9), positive=positive)
        d = rep.diagnostics
        np.save(out / f"{t['name']}.npy", np.asarray(rep.band["mean"], dtype=np.float32))
        rows.append({**t, "seconds": time.time() - t0, "firm_fit": bool(d.get("firm_fit", False)),
                     "positive_fit": bool(d.get("positive_fit", False)), "accepted": d["accepted_fraction"],
                     "windows": [list(r["window"]) for r in rep.resolved], "mean": [r["mean"] for r in rep.resolved],
                     "reported": [[r["q05"], r["q25"], r["q75"], r["q95"]] for r in rep.resolved],
                     "n_warnings": len(rep.warnings)})
        print(f"{t['name']}: {rows[-1]['seconds']:.0f}s, accepted {rows[-1]['accepted']:.0%}", flush=True)
        json.dump({"flow": flow_path, "data": str(data), "rows": rows},
                  open(out / f"rows.shard{shard}.json", "w"), indent=1)


def score(out, data, model_run, acflow_run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from poleflow.resolution import data_resolution
    data, model_run, acflow_run = Path(data), Path(model_run), Path(acflow_run)
    index = json.load(open(data / "index.json"))
    beta, noise = index["beta"], index["noise"]
    J, items = truths(beta)
    rows = {r["name"]: r for f in sorted(model_run.glob("rows.shard*.json")) for r in json.load(open(f))["rows"]}
    share = lambda c: c / c[-1]
    w1 = lambda c, it: float(np.abs(share(c) - share(it["cdf"])).sum() * J.DW)
    scored = []
    for t in index["tests"]:
        if t["name"] not in rows:
            continue
        it, r = items[t["index"]], rows[t["name"]]
        tau, G, err, _ = np.loadtxt(data / t["name"] / "green.txt", unpack=True)
        wins = [tuple(w) for w in r["windows"]]
        s = {**t, "firm_fit": r["firm_fit"], "positive_fit": r["positive_fit"],
             "poleflow": {"w1": w1(np.cumsum(np.load(model_run / f"{t['name']}.npy").astype(float)) * J.DW, it),
                          "seconds": r["seconds"]}}
        reso = data_resolution(tau / beta, beta, err, norm=float(G[0] + G[-1]))
        tw = exact_weights(it, reso, wins)
        q = np.array(r["reported"])
        s["poleflow"].update(window_error=float(np.abs(np.array(r["mean"]) - tw).mean()),
                             in50=((q[:, 1] - 1e-6 <= tw) & (tw <= q[:, 2] + 1e-6)).tolist(),
                             in90=((q[:, 0] - 1e-6 <= tw) & (tw <= q[:, 3] + 1e-6)).tolist())
        for sv in SOLVERS:
            d = acflow_run / sv / t["name"]
            if not (d / "time.txt").exists():
                continue
            sec = float(open(d / "time.txt").read().split("\n")[0])
            if not (d / "spectrum.txt").exists():
                s[sv] = {"failed": True, "seconds": sec}
                continue
            w, A = np.loadtxt(d / "spectrum.txt", unpack=True)
            c = np.concatenate([[0.0], np.cumsum(0.5 * (A[1:] + A[:-1]) * np.diff(w))])
            s[sv] = {"w1": w1(np.interp(J.WG, w, c, left=0.0, right=c[-1]), it), "seconds": sec}
            s[sv]["window_error"] = float(np.abs(reso.weights_of_density(w, A, wins) - tw).mean())
        scored.append(s)
    methods = ["poleflow"] + [sv for sv in SOLVERS if any(sv in s for s in scored)]
    summary = {}
    for kind, label in KINDS.items():
        sel = [s for s in scored if s["kind"] == kind]
        summary[kind] = {}
        for m in methods:
            ok = [s for s in sel if m in s and "w1" in s[m]]
            if not ok:
                continue
            pf, v = np.array([s["poleflow"]["w1"] for s in ok]), np.array([s[m]["w1"] for s in ok])
            c = {"tests": len(ok), "failed": len([s for s in sel if m in s and "failed" in s[m]]), "w1": gm(v),
                 "poleflow_w1_same_tests": gm(pf), "poleflow_lower_w1": int((pf < v).sum()),
                 "seconds": float(np.median([s[m]["seconds"] for s in ok]))}
            c["window_error"] = float(np.mean([s[m]["window_error"] for s in ok]))
            c["poleflow_lower_window_error"] = int(sum(s["poleflow"]["window_error"] < s[m]["window_error"] for s in ok))
            summary[kind][m] = c
            print(f"beta {beta:g} noise {noise:g}  {label:15s} {NAMES[m]:17s} {c['tests']:2d} tests ({c['failed']} failed): "
                  f"W1 {c['w1']:.4f} (poleflow on the same tests {c['poleflow_w1_same_tests']:.4f}, lower on "
                  f"{c['poleflow_lower_w1']})  window error {c['window_error']:.4f} (poleflow lower on "
                  f"{c['poleflow_lower_window_error']})  {c['seconds']:.0f} s per test")
        if sel:
            i5 = np.concatenate([s["poleflow"]["in50"] for s in sel]); i9 = np.concatenate([s["poleflow"]["in90"] for s in sel])
            summary[kind]["poleflow"].update(in50=float(i5.mean()), in90=float(i9.mean()))
            print(f"    poleflow intervals hold {i5.mean():.2f} / {i9.mean():.2f} over {i9.size} windows")
    json.dump({"beta": beta, "noise": noise, "summary": summary, "tests": scored}, open(out + ".json", "w"), indent=1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    for ax, (kind, label) in zip(axes, KINDS.items()):
        sel = [s for s in scored if s["kind"] == kind]
        for j, m in enumerate(methods):
            xs = [i + (j - (len(methods) - 1) / 2) * 0.18 for i, s in enumerate(sel) if m in s and "w1" in s[m]]
            ax.bar(xs, [s[m]["w1"] for s in sel if m in s and "w1" in s[m]], width=0.18, color=COLORS[m],
                   label=f"{NAMES[m]} ({summary[kind][m]['w1']:.3f})" if m in summary[kind] else None)
        ax.set_yscale("log")
        ax.set_xticks(range(len(sel)))
        ax.set_xticklabels([s["family"] for s in sel], rotation=70, fontsize=7)
        ax.set_ylabel("W1")
        ax.set_title(f"{label}, beta = {beta:g}, error bar {noise:g} (geometric mean in the legend)", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(out + ".png", dpi=140)
    print(f"-> {out}.json, {out}.png")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "export":
        export(a[2], float(a[3]), float(a[4]))
    elif a[1] == "model":
        model(a[2], a[3], a[4], int(a[5]), int(a[6]), True if len(a) > 7 and a[7] == "positive" else None)
    else:
        score(a[2], a[3], a[4], a[5])
