"""What in the fit moves the mean away from a smooth truth?  ACT100 Gaussian peaks.

The fit alone (refine_samples, as the report calls it), from two starts (the flow's
proposals; the best 12-pole set of the true spectrum, the same for every sample), against
each sample's own redraw of the data or against the measured data, at several strengths of
the tether.  W1 of the mean of the samples that fit.

    python scripts/step3/fit_probe.py OUT NOISE NAME [NAME ...]

Writes OUT/probe_<names>.json and .png.
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/actest")
sys.path.insert(0, "scripts/step3")
warnings.filterwarnings("ignore")
import numpy as np
import torch

argv = sys.argv
out, noise, names = Path(argv[1]), argv[2], argv[3:]
from benchmark import DW, WG, cumulative
from oracle_start import best_label
from poleflow.models.flow import load_flow, refine_samples
from poleflow.physics import PoleGreens, PoleSet, SpectralQuadrature

torch.set_num_threads(3)
S = 64
flow = load_flow("out/step3/F3L_60k_s1.pt").eval()
data = Path(f"out/actest/data_n{noise}")
index = json.load(open(data / "index.json"))
out.mkdir(parents=True, exist_ok=True)
wg = torch.tensor(WG)


def mean_w1(ps, keep, beta, truth_c):
    A = np.zeros_like(WG)
    k = 0
    for i in torch.nonzero(keep).flatten().tolist():
        e, g, a, b = (getattr(ps, n)[i].double() for n in ("eps", "gamma", "a", "b"))
        d = wg[None, :] * beta - e[:, None]
        A += (((a * g)[:, None] - b[:, None] * d) / (d * d + g[:, None] ** 2)).sum(0).numpy() * beta / np.pi
        k += 1
    c = np.cumsum(A / max(k, 1)) * DW
    return float(np.abs(c / c[-1] - truth_c).sum() * DW), A / max(k, 1)


rows = []
for t in index["tests"]:
    if t["name"] not in names:
        continue
    tau, G, _, _ = np.loadtxt(data / t["files"]["green"], unpack=True)
    om, A = np.loadtxt(data / t["files"]["spectrum"], unpack=True)
    beta = t["beta"]
    truth_c = cumulative(om, A)
    Gm = torch.tensor(G, dtype=torch.float32).reshape(1, -1)
    x = torch.tensor(tau / beta, dtype=torch.float32)
    sg = torch.full_like(Gm, t["noise"])
    L = x.numel()
    W = torch.eye(L)
    g = torch.Generator().manual_seed(9)
    z_flow, norm = flow.sample_coords(Gm, x, beta, sigma=sg, n_samples=S, generator=g, inv_sqrt_R=W, x_fit=x, G_fit=Gm, sigma_fit=sg)
    redraw = Gm + sg * torch.randn(S, L, generator=g)
    fwd = PoleGreens(SpectralQuadrature.for_beta(float(beta), gamma_min=flow.coords.gamma_min))
    chi2 = lambda ps: (((fwd(ps, x) - Gm) / sg) ** 2).mean(-1)
    edge = 1.0 + 3.0 * np.sqrt(2.0 / L)
    # the label of the true spectrum: refit here with the routine of oracle_start.py
    z_lab, lab = best_label(flow, om, A, beta, tau / beta, np.full_like(G, t["noise"]))
    z_label = z_lab.float().expand_as(z_flow).clone()
    row = {"name": t["name"], "n_peaks": t["n_peaks"], "label_w1": lab["w1"], "arms": {}}
    raw = flow.coords.decode(z_flow, norm=norm, nu_max=flow.nu_max(beta))
    row["arms"]["flow proposals, not fitted"] = {"w1": mean_w1(raw, torch.ones(S, dtype=torch.bool), beta, truth_c)[0]}
    for start, z0 in (("flow", z_flow), ("label", z_label)):
        for target_name, target in (("redraw", redraw), ("measured", Gm.expand(S, -1))):
            for lam in (10.0, 100.0, 1000.0):
                if start == "flow" and target_name == "measured" and lam != 10.0:
                    continue
                ps, _ = refine_samples(flow, z0, norm, beta, x, target, sg.expand(S, -1), W, lam, anneal_from=1e-2)
                c = chi2(ps)
                keep = c <= edge
                w1, _ = mean_w1(ps, keep, beta, truth_c)
                # spread of the samples: standard deviation of the cumulative weight, averaged over the axis
                key = f"{start} start, {target_name}, lam {lam:g}"
                row["arms"][key] = {"w1": w1, "accepted": float(keep.float().mean()), "chi2_median": float(c.median())}
                print(f"{t['name']} {key:34s}: W1 {w1:.4f}  accepted {float(keep.float().mean()):.2f}  chi2 {float(c.median()):.2f}", flush=True)
    rows.append(row)
    print(f"{t['name']}: label {lab['w1']:.4f}, proposals unfitted {row['arms']['flow proposals, not fitted']['w1']:.4f}", flush=True)
    json.dump(rows, open(out / f"probe_{'_'.join(n[-3:] for n in names)}.json", "w"), indent=1)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(rows[0]["arms"]) + 1.5))
keys = list(rows[0]["arms"])
for k, r in enumerate(rows):
    ax.barh(np.arange(len(keys)) + 0.8 * k / len(rows), [r["arms"][a]["w1"] for a in keys], 0.8 / len(rows), label=r["name"])
ax.set_yticks(np.arange(len(keys)) + 0.4 - 0.4 / len(rows))
ax.set_yticklabels(keys, fontsize=7)
ax.invert_yaxis()
ax.set_xlabel("W1 of the mean of the samples that fit")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(out / f"probe_{'_'.join(n[-3:] for n in names)}.png", dpi=140)
