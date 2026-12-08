"""Reconstructions of spectra with a known answer, as a user of the package gets them.

Every spectrum of the known-answer judge (20 exact lattice spectra, 12 exactly
diagonalised line spectra; `scripts/judges/exact_truths.py`) is given the
judge's noise and continued with `poleflow.posterior.continue_posterior` at its
defaults -- the call a user makes -- and with MaxEnt on the same data.  The
curves are stored; `scripts/figures/reconstructions.py lines` draws them.

    python scripts/figures/known_answers.py run OUT FLOW BETA NOISE [samples=200] [stated]

It writes OUT/known_b<beta>_n<noise>.{json,npz}; with `stated` it continues
the line spectra only, with the spectrum stated to be discrete
(`discrete=True`, what `poleflow continue --discrete` does), and writes
OUT/known_stated_b<beta>_n<noise>.{json,npz}.

Error (W1) is the area between the reconstructed and the exact cumulative
spectral weight, in units of omega; for the posterior it is taken on the mean
of the accepted samples.

The curve drawn for the model is the one `PosteriorReport.plot` draws: the mean
of the samples, each smoothed over a quarter of what the data resolve, with its
90% band (`PosteriorReport.curve`).  It carries the whole spectral weight.  The
median at each frequency does not (its area was 0.24 to 0.96 here at beta = 8)
and is not drawn.
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/judges")
warnings.filterwarnings("ignore")

import numpy as np
import torch

import exact_truths as J

MODEL, ME, INK = "#2a78d6", "#7d7c78", "#0b0b0b"
NAMES = {"tb_chain": "chain (1D)", "tb_square": "square lattice", "tb_triangular": "triangular lattice",
         "tb_honeycomb": "honeycomb lattice", "tb_bethe": "Bethe lattice", "tb_hypercubic": "hypercubic, d = inf",
         "ssh_chain": "SSH chain", "bcs": "BCS superconductor", "resonant_level": "resonant level",
         "falicov_kimball": "Falicov-Kimball", "hubbard_atom": "Hubbard atom", "hubbard_dimer": "Hubbard dimer",
         "hubbard_trimer": "Hubbard trimer", "hubbard_ring4": "Hubbard 4-site ring",
         "anderson_cluster": "Anderson cluster", "holstein_atom": "Holstein atom"}


def half_range(item):
    if item["kind"] == "continuum":
        return min(8.0, 1.25 * (abs(item["params"]["mu"]) + item["params"]["W"]) + 0.5)
    sp = item["spectrum"]
    return min(12.0, 1.4 * float(np.abs(sp.energies[sp.weights > 1e-3]).max()) + 0.8)


def run(out, flow_path, beta, noise, samples, stated=False):
    from poleflow.evaluation import cases as C
    from poleflow.evaluation import methods as M
    from poleflow.models.flow import load_flow
    from poleflow.posterior import continue_posterior
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    flow = load_flow(flow_path).eval()
    torch.set_num_threads(int(os.environ.get("JUDGE_THREADS", 4)))
    rows, curves = [], {}
    for k, item in enumerate(J.make_truths(beta)):
        if stated and item["kind"] != "discrete":
            continue
        inst = C.draw(item["truth"], noise, J.SEED)
        t0 = time.time()
        rep = continue_posterior(flow, inst.G, inst.truth.x, beta, inst.sigma, inst.isr, n_samples=samples,
                                 omega=J.WG, bounds=False, discrete=stated,
                                 generator=torch.Generator().manual_seed(9))
        secs = time.time() - t0
        me = M.make_method("maxent").synthetic(inst)
        A_me = np.interp(J.WG, me.omega, me.A, left=0.0, right=0.0)
        cdf = lambda a: np.cumsum(a) * J.DW
        d = rep.diagnostics
        row = {"k": k, "family": item["family"], "kind": item["kind"], "params": item["params"],
               "zero_width_lines": bool(d.get("line_fit")),
               "w1": {"model": J.w1_cdf(cdf(rep.band["mean"]), item["cdf"]),
                      "maxent": J.w1_cdf(cdf(A_me), item["cdf"])},
               "narrow_lines_flagged": bool(d.get("line_shape_readings")),
               "floor_factor": float(d.get("floor_factor", 1.0)),
               "accepted": rep.n_accepted / max(rep.n_samples, 1),
               "chi2_over_target": float(np.median(rep.chi2) / rep.chi2_target),
               "warnings": list(rep.warnings), "seconds": secs, "half_range": half_range(item)}
        m = np.abs(J.WG) <= row["half_range"]
        st = max(1, int(m.sum() // 3000))
        curves[f"w{k}"] = J.WG[m][::st]
        c = rep.curve()
        curves[f"q{k}"] = np.stack([c[q][m][::st] for q in ("q05", "mean", "q95")]).astype(np.float32)
        row["area"] = {"curve": float(np.trapezoid(c["mean"], J.WG)), "maxent": float(np.trapezoid(A_me, J.WG)),
                       "median_at_each_frequency": float(np.trapezoid(rep.band["q50"], J.WG))}
        curves[f"me{k}"] = A_me[m][::st].astype(np.float32)
        # the model's zero-width lines, if it fitted any: mean weight per cell (they have no height)
        curves[f"ln{k}"] = np.stack(rep.line_cells(400, row["half_range"]))
        if item["kind"] == "continuum":
            curves[f"ex{k}"] = item["A_grid"][m][::st].astype(np.float32)
        else:
            sp = item["spectrum"]
            curves[f"ex{k}"] = np.stack([sp.energies, sp.weights])
        rows.append(row)
        print(f"{item['kind']:9s} {item['family']:16s} error model {row['w1']['model']:.4f} MaxEnt "
              f"{row['w1']['maxent']:.4f} | accepted {row['accepted']:.0%}"
              f"{' | narrow lines flagged' if row['narrow_lines_flagged'] else ''} | {secs:.0f}s", flush=True)
    meta = getattr(flow, "meta", {}) or {}
    tag = f"known_{'stated_' if stated else ''}b{beta:g}_n{noise:g}"
    with open(out / f"{tag}.json", "w") as fh:
        json.dump({"checkpoint": str(flow_path), "model": (meta.get("recipe") or {}).get("name"),
                   "beta": beta, "noise": noise, "samples": samples, "dtau": J.DTAU, "stated": bool(stated),
                   "made": time.strftime("%Y-%m-%d"), "rows": rows}, fh, indent=1, default=float)
    np.savez_compressed(out / f"{tag}.npz", **curves)
    print(f"-> {out}/{tag}.json + .npz")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        rest = [a for a in sys.argv[6:] if a != "stated"]
        run(sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]),
            int(rest[0]) if rest else 200, "stated" in sys.argv[6:])
    else:
        raise SystemExit(__doc__)
