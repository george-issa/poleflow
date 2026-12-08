"""The spectra with exact answers that the judges share.

Truths come from `poleflow.data.exact_models`: lattice Green's functions with a
lifetime (continuous spectra) and exactly diagonalised finite models (line
spectra, G(tau) in closed form).  `make_truths(beta)` draws two of each family
on a beta / dtau grid.  The judges continue them through the report and score
W1, the area between the cumulative spectral weights on the fine grid `WG`
(exact step functions for the line spectra).

`JUDGE_DTAU` in the environment sets the tau step of the judged data (default
0.125).  Every truth gets the standardised noise pattern of seed `SEED`.
"""
import math
import os
import sys
import warnings

sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

import numpy as np
import torch

SEED, PER_FAMILY = 7, 2
DTAU = float(os.environ.get("JUDGE_DTAU", 0.125))      # the tau step of every judged dataset
WG = np.linspace(-30.0, 30.0, 60001)
DW = WG[1] - WG[0]
ME, INK = "#7d7c78", "#0b0b0b"


def w1_cdf(cdf_a, cdf_b):
    return float(np.abs(cdf_a - cdf_b).sum() * DW)


def tail_weights(A, far=1e6, n=4001):
    """Weight of a spectrum below and above the grid WG: the lattice spectra are broadened by a
    Lorentzian, and at small beta a few percent of their weight lies beyond +-30."""
    t = np.linspace(math.log(WG[-1]), math.log(far), n)
    w = np.exp(t)
    return (float(np.trapezoid(A(-w) * w, t)), float(np.trapezoid(A(w) * w, t)))


def make_truths(beta):
    from poleflow.data import exact_models as X
    from poleflow.evaluation.cases import Truth
    from poleflow.physics import PoleGreens, SpectralQuadrature
    quad = SpectralQuadrature.for_beta(beta)
    x = torch.linspace(0.0, 1.0, int(round(beta / DTAU)) + 1)
    K = PoleGreens(quad).kernel_matrix(x)
    nu = quad.nodes.double().numpy()
    out = []
    rng = torch.Generator().manual_seed(2026)
    for fam in X.EXACT_CONTINUUM:
        for k in range(PER_FAMILY):
            tr = X.sample_exact_truth(fam, beta, rng)
            A = torch.tensor(tr.A(nu / beta) / beta, dtype=torch.float32)
            Gc = ((A * quad.weights) @ K).unsqueeze(0)
            Aw = tr.A(WG)
            out.append({"family": fam, "kind": "continuum", "params": tr.params, "A_grid": Aw,
                        "cdf": np.cumsum(Aw) * DW, "tails": tail_weights(tr.A),
                        "truth": Truth(None, beta, x, quad, A.unsqueeze(0), Gc, None)})
    for fam in X.EXACT_DISCRETE:
        for k in range(PER_FAMILY):
            sp = X.sample_discrete_spectrum(fam, beta, rng)
            Gc = torch.tensor(sp.greens(x.double().numpy()), dtype=torch.float32).unsqueeze(0)
            out.append({"family": fam, "kind": "discrete", "params": sp.params, "spectrum": sp,
                        "cdf": sp.cdf(WG),
                        "truth": Truth(None, beta, x, quad, torch.zeros(1, quad.nodes.numel()), Gc, None)})
    return out
