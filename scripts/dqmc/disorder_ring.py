"""Sampled data with a smooth spectrum that is known: electrons on a ring in random site energies.

    H = -t sum_i (c+_i c_{i+1} + h.c.) + sum_i (v_i - mu) n_i,    t = 1, no interaction.

The site energies are drawn anew for every sample, v_i = D s_i + W g_i with
s_i = +1 or -1 and g_i a unit Gaussian.  For one draw G(k, tau) is exact.  A bin
is the mean over PER draws, as a bin of DQMC is a mean over auxiliary fields, so
the bins carry the noise of a real sampling of this model, with its
correlations along tau, and nothing is taken from another run.

The average over the draws has a smooth spectrum: the density of the levels
weighted by their overlap with the momentum orbital.  `exact` takes it from a
far larger set of independent draws (4 million by default, against 40 000 in a
run of 400 bins of 100) as a histogram of step 0.0005, kept as lines so that
`judge_ring_k.py` reads it like the spectrum of a cluster.

    python scripts/dqmc/disorder_ring.py exact OUT L W D MU [DRAWS=4000000]
    python scripts/dqmc/disorder_ring.py bins  OUT L W D MU BETA N_BINS PER SEED [DTAU=0.05]
    python scripts/dqmc/disorder_ring.py noisy OUT L W D MU BETA N_BINS SIGMA XI SEED [DTAU=0.05]

`exact` writes OUT/exact_disorder_ring<L>_W.._D.._mu...npz (it does not depend
on beta); `bins` writes OUT/s<seed - 1000>/disorder_ring<L>_W.._D.._mu.._b..-1
with bins.npz (k<m>: bins by time slices, momentum 2 pi m / L, m = 0 ... L / 2)
and model.json.

The noise of the sampled bins is smooth along tau: every draw is the G of a
static potential, so the bins differ in a handful of directions only.  The
noise of DQMC is rougher.  `noisy` makes bins of the same folder layout from
the exact G(k, tau) of `exact` plus Gaussian noise that is simulated: the mean
of the bins has the error bar SIGMA at every time slice, with the correlation
exp(-|tau - tau'| / XI) between slices.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

EDGES = np.linspace(-15.0, 15.0, 60001)
CHUNK = 20000


def case(L, W, D, mu):
    return f"disorder_ring{L}_W{W:.2f}_D{D:.2f}_mu{mu:.2f}"


def draws(rng, n, L, W, D, mu):
    """Levels of n draws and their overlaps with the momentum orbitals: E[n, a], p[n, m, a]."""
    H = np.zeros((n, L, L))
    i = np.arange(L)
    H[:, i, (i + 1) % L] += -1.0                             # a ring of two sites has its bond twice,
    H[:, (i + 1) % L, i] += -1.0                             # as the rings of hubbard_ring.jl do not: L >= 3
    v = W * rng.standard_normal((n, L))
    if D:
        v = v + D * rng.choice([-1.0, 1.0], size=(n, L))
    H[:, i, i] = v - mu
    E, V = np.linalg.eigh(H)
    orb = np.cos(2 * np.pi * np.outer(np.arange(L // 2 + 1), i) / L)
    orb /= np.linalg.norm(orb, axis=1, keepdims=True)
    return E, np.einsum("mi,nia->nma", orb, V) ** 2


def exact(out, L, W, D, mu, n_draws=4_000_000, seed=20261209):
    rng = np.random.default_rng(seed)
    hist = np.zeros((L // 2 + 1, EDGES.size - 1))
    lo, step = EDGES[0], EDGES[1] - EDGES[0]
    for start in range(0, n_draws, CHUNK):
        E, p = draws(rng, min(CHUNK, n_draws - start), L, W, D, mu)
        b = np.clip(((E - lo) / step).astype(np.int64), 0, EDGES.size - 2).ravel()
        for m in range(L // 2 + 1):
            hist[m] += np.bincount(b, weights=p[:, m, :].ravel(), minlength=EDGES.size - 1)
    centres = 0.5 * (EDGES[1:] + EDGES[:-1])
    f = Path(out) / f"exact_{case(L, W, D, mu)}.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.npz")
    keep = [h > 0 for h in hist]
    np.savez_compressed(tmp, draws=n_draws, **{f"e{m}": centres[k] for m, k in enumerate(keep)},
                        **{f"w{m}": hist[m][k] / hist[m].sum() for m, k in enumerate(keep)})
    os.replace(tmp, f)
    print(f"-> {f}: {n_draws} draws, {[int(k.sum()) for k in keep]} cells with weight")


def bins(out, L, W, D, mu, beta, n_bins, per, seed, dtau=0.05):
    rng = np.random.default_rng(seed)
    n_tau = int(round(beta / dtau)) + 1
    tau = np.linspace(0.0, beta, n_tau)
    G = np.zeros((n_bins, L // 2 + 1, n_tau))
    for b in range(n_bins):
        E, p = draws(rng, per, L, W, D, mu)
        # exp(-tau E) / (1 + exp(-beta E)), safe at both signs of E
        k = np.exp(-tau[None, None, :] * E[:, :, None] - np.logaddexp(0.0, -beta * E)[:, :, None])
        G[b] = np.einsum("nma,nat->mt", p, k) / per
    d = Path(out) / f"s{seed - 1000}" / f"{case(L, W, D, mu)}_b{beta:.2f}-1"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "bins.npz", tau=tau, **{f"k{m}": G[:, m, :] for m in range(L // 2 + 1)})
    json.dump({"L": L, "W": W, "D": D, "mu": mu, "beta": beta, "dtau": dtau, "n_bins": n_bins,
               "draws_per_bin": per, "seed": seed}, open(d / "model.json", "w"), indent=1)
    sem = G.std(axis=0, ddof=1) / np.sqrt(n_bins)
    print(f"-> {d}: {n_bins} bins of {per} draws, {n_tau} slices; largest error bar of the mean per momentum "
          f"{np.round(sem.max(axis=1), 5).tolist()}")


def noisy(out, L, W, D, mu, beta, n_bins, sigma, xi, seed, dtau=0.05):
    rng = np.random.default_rng(seed)
    n_tau = int(round(beta / dtau)) + 1
    tau = np.linspace(0.0, beta, n_tau)
    chol = np.linalg.cholesky(np.exp(-np.abs(tau[:, None] - tau[None, :]) / xi) + 1e-12 * np.eye(n_tau))
    d = Path(out) / f"s{seed - 1000}" / f"{case(L, W, D, mu)}_b{beta:.2f}-1"
    d.mkdir(parents=True, exist_ok=True)
    G = {}
    with np.load(Path(out) / f"exact_{case(L, W, D, mu)}.npz") as z:
        for m in range(L // 2 + 1):
            e, w = z[f"e{m}"], z[f"w{m}"]
            exact_G = (w[None, :] * np.exp(-tau[:, None] * e[None, :] - np.logaddexp(0.0, -beta * e)[None, :])).sum(1)
            G[f"k{m}"] = exact_G[None, :] + sigma * np.sqrt(n_bins) * rng.standard_normal((n_bins, n_tau)) @ chol.T
    np.savez_compressed(d / "bins.npz", tau=tau, **G)
    json.dump({"L": L, "W": W, "D": D, "mu": mu, "beta": beta, "dtau": dtau, "n_bins": n_bins,
               "draws_per_bin": None, "noise": {"sigma": sigma, "xi": xi}, "seed": seed},
              open(d / "model.json", "w"), indent=1)
    print(f"-> {d}: {n_bins} bins, {n_tau} slices, simulated noise: error bar of the mean {sigma:g}, "
          f"correlation length {xi:g}")


if __name__ == "__main__":
    a = sys.argv
    L, W, D, mu = int(a[3]), float(a[4]), float(a[5]), float(a[6])
    if a[1] == "exact":
        exact(a[2], L, W, D, mu, *(int(x) for x in a[7:8]))
    elif a[1] == "noisy":
        noisy(a[2], L, W, D, mu, float(a[7]), int(a[8]), float(a[9]), float(a[10]), int(a[11]),
              *(float(x) for x in a[12:13]))
    elif a[1] == "bins":
        bins(a[2], L, W, D, mu, float(a[7]), int(a[8]), int(a[9]), int(a[10]), *(float(x) for x in a[11:12]))
