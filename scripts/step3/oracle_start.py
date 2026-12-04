"""Would better proposals fix Gaussian peaks?  The fit to the data started from the best
12-pole set of the true spectrum instead of the flow's proposals (ACT100).

For every test: (1) 12 poles in the model's own coordinates are fitted to the exact spectrum
on the real axis and to its exact G(tau) (the best label the present form can hold);
(2) the report is made with every proposal replaced by that label (plus a small jitter),
everything after the proposals as it is: each sample is fitted to its own redraw of the data.
If the mean of those samples is close to the label, the proposals are what limits the
model; if it is as far as with the flow's proposals, the fit is.  The first fit alone: no
second fit, no positive fit.

    python scripts/step3/oracle_start.py run OUT NOISE CLASS SHARD NSHARDS [JITTER=0.05]
    python scripts/step3/oracle_start.py fig OUT

`run` writes OUT/rows.shard<k>.json and compares with out/actest/F3L_60k_s1_n<NOISE>;
`fig` writes OUT/oracle.{json,png}.
"""
import copy
import glob
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/actest")
warnings.filterwarnings("ignore")
import numpy as np
import torch

import poleflow.posterior as P
from benchmark import DW, S, TOL, WG, cumulative
from poleflow.models.flow import load_flow
from poleflow.physics import PoleGreens, SpectralQuadrature

FLOW = "out/step3/F3L_60k_s1.pt"


def spectrum(ps, nu):
    """Dimensionless pole sets (B, P) on the dimensionless grid nu -> (B, len(nu))."""
    d = nu[None, None, :] - ps.eps[..., None]
    g = ps.gamma[..., None]
    return ((ps.a[..., None] * g - ps.b[..., None] * d) / (d * d + g * g)).sum(1) / torch.pi


def best_label(flow, om, A, beta, x_tau, sigma, starts=16, steps=3000, seed=0):
    """12 poles in the model's coordinates closest to the spectrum (om, A), G(tau) matched."""
    coords = copy.deepcopy(flow.coords).double()         # .double() on the model's own would change it
    g = torch.Generator().manual_seed(seed)
    w = torch.tensor(np.linspace(om[0], om[-1], 4001))
    At = torch.tensor(np.interp(w.numpy(), om, A))
    At = At / torch.trapezoid(At, w)
    nu = w * beta
    quad = SpectralQuadrature.for_beta(float(beta), gamma_min=coords.gamma_min)
    fwd = PoleGreens(quad).double()
    x = torch.as_tensor(x_tau, dtype=torch.float64)
    K = fwd.kernel_matrix(x)
    # exact G(tau) of the truth on the quadrature of the forward map
    nodes = quad.nodes.double()
    A_nodes = torch.tensor(np.interp(nodes.numpy() / beta, w.numpy(), At.numpy(), left=0.0, right=0.0)) / beta
    G_exact = (A_nodes * quad.weights.double()) @ K
    # start: poles at the quantiles of the cumulative weight, widths from their spacing
    cdf = torch.cumsum(At, 0) * (w[1] - w[0])
    n = flow.P
    q = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    e0 = torch.tensor(np.interp(q.numpy(), cdf.numpy(), w.numpy()))
    edge = torch.tensor(np.interp(np.linspace(0, 1, n + 1)[1:-1], cdf.numpy(), w.numpy()))
    lo = torch.cat([2 * e0[:1] - edge[:1], edge])
    hi = torch.cat([edge, 2 * e0[-1:] - edge[-1:]])
    g0 = (0.5 * (hi - lo)).clamp_min(1.5 * coords.gamma_min / beta)
    scale = torch.exp(0.5 * torch.randn(starts, 1, generator=g, dtype=torch.float64))
    scale[0] = 1.0
    lab = {"eps": (e0 * beta).expand(starts, -1).clone(), "gamma": (g0 * beta) * scale,
           "a": torch.full((starts, n), 1.0 / n, dtype=torch.float64), "b": torch.zeros(starts, n, dtype=torch.float64)}
    z = coords.encode(lab)
    z[1:, :, 0] += 0.1 * torch.randn(starts - 1, n, generator=g, dtype=torch.float64)
    z[1:, :, 3] += 0.3 * torch.randn(starts - 1, n, generator=g, dtype=torch.float64)
    u = z[..., :4].clone().requires_grad_(True)
    pres = z[..., 4:]
    opt = torch.optim.Adam([u], lr=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    one = torch.ones(starts, dtype=torch.float64)
    sg = torch.as_tensor(sigma, dtype=torch.float64)
    dnu = float(nu[1] - nu[0])

    def terms(u):
        ps = coords.decode(torch.cat([u, pres], -1), norm=one, nu_max=flow.nu_max(beta))
        Am = spectrum(ps, nu) * beta
        real = ((Am - At) ** 2).sum(-1) * float(w[1] - w[0])
        chi2 = (((fwd(ps, x, kernel_matrix=K) - G_exact) / sg) ** 2).mean(-1)
        return real, chi2, ps, Am

    for _ in range(steps):
        opt.zero_grad()
        real, chi2, _, _ = terms(u)
        (real / float((At ** 2).sum() * (w[1] - w[0])) + 0.03 * chi2).sum().backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        real, chi2, ps, Am = terms(u)
        dw = float(w[1] - w[0])
        w1 = (torch.cumsum(Am, -1) * dw - cdf).abs().sum(-1) * dw
        ok = chi2 <= max(0.05, 2.0 * float(chi2.min()))
        k = int(torch.where(ok, w1, torch.full_like(w1, 1e9)).argmin())
        l1 = float((Am[k] - At).abs().sum() * dw)
        negative = float(-Am[k].clamp_max(0).sum() * dw)
    zk = torch.cat([u.detach()[k], pres[k]], -1)
    return zk, {"w1": float(w1[k]), "l1": l1, "chi2_exact": float(chi2[k]), "negative": negative,
                "gamma": (ps.gamma[k] / beta).tolist(), "a": ps.a[k].tolist()}


def width_stats(p, beta=1.0):
    """Weight-weighted median half-width of the poles of all samples (omega units)."""
    g, a = (p.gamma.double() / beta).reshape(-1).numpy(), p.a.double().clamp_min(0).reshape(-1).numpy()
    o = np.argsort(g)
    c = np.cumsum(a[o]) / a.sum()
    return float(g[o][np.searchsorted(c, 0.5)])


def run(out, noise, cls, shard, nshards, jitter):
    P.POSITIVE_FIT = P.FIRM_FIT = False
    torch.set_num_threads(3)
    data = Path(f"out/actest/data_n{noise}")
    out.mkdir(parents=True, exist_ok=True)
    flow = load_flow(FLOW).eval()
    index = json.load(open(data / "index.json"))
    cand = {}
    for f in Path(f"out/actest/F3L_60k_s1_n{noise}").glob("actest_rows.shard*.json"):
        for r in json.load(open(f))["rows"]:
            cand[r["name"]] = r
    rows = []
    done = out / f"rows.shard{shard}.json"
    if done.exists():
        rows = json.load(open(done))["rows"]
    have = {r["name"] for r in rows}
    tests = [t for t in index["tests"] if t["positive"] and t["normalized"] and t["class"] == cls]
    for i, t in enumerate(tests):
        if i % nshards != shard or t["name"] in have:
            continue
        tau, G, _, _ = np.loadtxt(data / t["files"]["green"], unpack=True)
        om, A = np.loadtxt(data / t["files"]["spectrum"], unpack=True)
        beta, sigma = t["beta"], np.full_like(G, t["noise"])
        t0 = time.time()
        z_lab, lab = best_label(flow, om, A, beta, tau / beta, sigma)
        t_lab = time.time() - t0
        truth_c = cumulative(om, A)
        orig = flow.sample_coords

        def proposals(*a, **k):
            z, norm = orig(*a, **k)
            gen = torch.Generator().manual_seed(3)
            zz = z_lab.to(z.dtype).expand_as(z).clone()
            zz[..., :4] += jitter * torch.randn(zz[..., :4].shape, generator=gen).to(z.dtype)
            return zz, norm

        flow.sample_coords = proposals
        t0 = time.time()
        rep = P.continue_posterior(flow, torch.tensor(G), torch.tensor(tau / beta), beta, torch.tensor(sigma),
                                   n_samples=S, omega=WG, generator=torch.Generator().manual_seed(9))
        secs = time.time() - t0
        del flow.sample_coords
        mean_c = np.cumsum(rep.band["mean"]) * DW
        curve_c = np.cumsum(rep.curve()["mean"]) * DW
        wins = [tuple(r["window"]) for r in rep.resolved]
        tw = rep.resolution.weights_of_density(om, A, wins)
        q = np.array([[r["q05"], r["q25"], r["q75"], r["q95"]] for r in rep.resolved])
        m = np.array([r["mean"] for r in rep.resolved])
        c = cand[t["name"]]
        cq, cm, ct = np.array(c["reported"]), np.array(c["mean"]), np.array(c["truth"])
        row = {"name": t["name"], "class": cls, "n_peaks": t["n_peaks"], "noise": t["noise"], "label": lab,
               "w1": float(np.abs(mean_c / mean_c[-1] - truth_c).sum() * DW),
               "w1_curve": float(np.abs(curve_c / curve_c[-1] - truth_c).sum() * DW),
               "w1_candidate": c["w1"], "window_error": float(np.abs(m - tw).mean()),
               "window_error_candidate": float(np.abs(cm - ct).mean()),
               "in90": int(((q[:, 0] - TOL <= tw) & (tw <= q[:, 3] + TOL)).sum()),
               "in50": int(((q[:, 1] - TOL <= tw) & (tw <= q[:, 2] + TOL)).sum()), "windows": len(tw),
               "width90": float((q[:, 3] - q[:, 0]).mean()), "width90_candidate": float((cq[:, 3] - cq[:, 0]).mean()),
               "accepted": rep.diagnostics["accepted_fraction"], "half_width_median": width_stats(rep.poles),
               "warnings": list(rep.warnings), "seconds": secs, "seconds_label": t_lab}
        rows.append(row)
        print(f"{t['name']} {cls} {t['n_peaks']} peaks: label W1 {lab['w1']:.4f} (L1 {lab['l1']:.3f}, chi2 {lab['chi2_exact']:.2g}, "
              f"negative {lab['negative']:.1e})  ->  fitted from it W1 {row['w1']:.4f} (curve {row['w1_curve']:.4f}), candidate {c['w1']:.4f}  "
              f"window error {row['window_error']:.5f} (candidate {row['window_error_candidate']:.5f})  {row['in90']}/{len(tw)} in 90%  "
              f"accepted {row['accepted']:.2f}  half-width {row['half_width_median']:.3f}  {t_lab:.0f}+{secs:.0f}s", flush=True)
        json.dump({"jitter": jitter, "rows": rows}, open(done, "w"), indent=1)


def fig(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for f in sorted(glob.glob(str(out / "rows.shard*.json"))) for r in json.load(open(f))["rows"]]
    gm = lambda v: float(np.exp(np.mean(np.log(v))))
    lab, w1, cand = (np.array([r[k] if k != "label" else r["label"]["w1"] for r in rows]) for k in ("label", "w1", "w1_candidate"))
    summary = {"tests": len(rows), "w1_label": gm(lab), "w1_from_the_label": gm(w1), "w1_flow_proposals": gm(cand),
               "label_start_lower_on": int((w1 < cand).sum()),
               "in90": sum(r["in90"] for r in rows) / sum(r["windows"] for r in rows),
               "width90": float(np.mean([r["width90"] for r in rows])),
               "width90_flow_proposals": float(np.mean([r["width90_candidate"] for r in rows]))}
    print(json.dumps(summary, indent=1))
    json.dump(summary, open(out / "oracle.json", "w"), indent=1)
    f, ax = plt.subplots(figsize=(4.8, 4.6))
    lo, hi = min(lab.min(), w1.min(), cand.min()) * 0.7, max(w1.max(), cand.max()) * 1.4
    ax.plot([lo, hi], [lo, hi], color="#7d7c78", lw=1)
    ax.scatter(cand, w1, s=24, color="#2a78d6", label="fitted from the label of the true spectrum")
    ax.scatter(cand, lab, s=24, color="#b9b8b3", label="the label itself")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("W1, fitted from the flow's proposals"); ax.set_ylabel("W1")
    ax.legend(frameon=False, fontsize=8)
    f.tight_layout()
    f.savefig(out / "oracle.png", dpi=140)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]),
            float(sys.argv[7]) if len(sys.argv) > 7 else 0.05)
    else:
        fig(Path(sys.argv[2]))
