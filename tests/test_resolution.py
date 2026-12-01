"""What the data resolve, and the windows matched to it."""

import math
import os

import numpy as np
import pytest
import torch

from poleflow.evaluation import cases as C
from poleflow.posterior import DEFAULT_WINDOWS, continue_posterior, prior_free_bounds
from poleflow.resolution import CELLS_PER_WINDOW, data_resolution


def _resolution(beta=8.0, rel=1e-3, n_tau=64):
    x = torch.linspace(0.0, 1.0, n_tau + 1, dtype=torch.float64)
    return data_resolution(x, beta, rel * 0.5 * torch.ones_like(x))


def test_the_resolution_follows_the_temperature_and_the_error_bars():
    wide, fine = _resolution(rel=1e-2), _resolution(rel=1e-4)
    for r in (wide, fine):
        d = r.describe()
        assert 0.5 < d["width_at_zero_over_pi_T"] < 1.3            # about pi/beta at omega = 0
        assert 0.25 < d["relative_width_away_from_zero"] < 1.0     # a fraction of |omega| away from it
    # smaller error bars: more independent numbers in the data, narrower cells
    assert fine.n_dof > wide.n_dof + 3
    assert fine.width(0.0) < wide.width(0.0) and fine.width(2.0) < wide.width(2.0)
    # the dimensionless problem is the same at every temperature: frequencies scale with 1/beta
    hot, cold = _resolution(beta=2.0), _resolution(beta=16.0)
    assert abs(hot.n_dof - cold.n_dof) < 1e-6
    assert abs(float(hot.width(0.0)) / float(cold.width(0.0)) - 8.0) < 1e-6
    # a time grid with fewer points than the kernel could use holds no more numbers than points
    assert _resolution(n_tau=8).n_dof <= 9.0 + 1e-9


def test_window_functions_are_non_negative_and_add_up_to_one():
    r = _resolution()
    wins = r.windows()
    edges = [hi for _, hi in wins[:-1]]
    assert edges == sorted(edges) and [-e for e in edges] == edges[::-1]          # symmetric
    w = np.concatenate([-np.logspace(4, -4, 200), [0.0], np.logspace(-4, 4, 200), [-np.inf, np.inf]])
    f = np.stack([r.window(w, lo, hi) for lo, hi in wins])
    assert (f >= -1e-12).all() and np.allclose(f.sum(0), 1.0, atol=1e-12)
    # weight far below every edge is in the first window, far above in the last
    assert f[0, -2] == 1.0 and f[-1, -1] == 1.0
    # each inner window holds about CELLS_PER_WINDOW cells between its edges
    u = r.coordinate(np.array(edges))
    assert abs((u[len(u) // 2] - u[len(u) // 2 - 1]) - CELLS_PER_WINDOW) < 0.15 * CELLS_PER_WINDOW
    with pytest.raises(ValueError):
        r.windows((1.0, -1.0))


def test_weights_of_pole_sets_match_direct_integration():
    r = _resolution()
    wins = r.windows()
    # two samples: broad and narrow Lorentzians with dispersive parts, and one with a zero-width line
    eps = np.array([[-1.2, 0.3, 2.0], [-0.5, 0.47, 3.0]])
    gam = np.array([[0.4, 0.05, 0.8], [0.02, 0.0, 0.5]])
    a = np.array([[0.3, 0.5, 0.2], [0.4, 0.35, 0.25]])
    b = np.array([[0.05, -0.08, 0.03], [0.02, 0.0, -0.02]])
    got = r.weights_of_poles(eps, gam, a, b, wins)
    assert np.allclose(got.sum(1), 1.0, atol=1e-9)
    # direct: the density on a grid fine enough for the narrowest pole; beyond it, the closed form
    w = np.linspace(-400.0, 400.0, 4_000_001)
    for i in range(2):
        A = np.zeros_like(w)
        for e, g, a_, b_ in zip(eps[i], gam[i], a[i], b[i]):
            if g > 0:
                A += (a_ * g - b_ * (w - e)) / (math.pi * ((w - e) ** 2 + g * g))
        want = np.array([np.trapezoid(A * r.window(w, lo, hi), w) for lo, hi in wins])
        from poleflow.physics.poles import cumulative_from_poles
        broad = gam[i] > 0
        cum = cumulative_from_poles(*(torch.tensor(v[i][broad]).reshape(1, -1) for v in (eps, gam, a, b)),
                                    torch.tensor([-400.0, 400.0]))[0]
        want[0] += float(cum[0])                             # weight below the grid, above it
        want[-1] += float(a[i][broad].sum() - cum[1])
        for e, g, a_ in zip(eps[i], gam[i], a[i]):
            if g == 0:                                       # a line counts by the window function at it
                want += a_ * np.array([float(r.window(e, lo, hi)) for lo, hi in wins])
        assert np.allclose(got[i], want / a[i].sum(), atol=2e-5), (got[i], want)
    # a spectrum of lines, both ways
    lines = r.weights_of_lines(np.array([-1.0, 0.2, 1.7]), np.array([0.2, 0.5, 0.3]), wins)
    same = r.weights_of_poles(np.array([[-1.0, 0.2, 1.7]]), np.zeros((1, 3)), np.array([[0.2, 0.5, 0.3]]),
                              np.zeros((1, 3)), wins)
    assert np.allclose(lines, same[0], atol=1e-12)


def test_the_data_alone_fix_the_weight_of_resolved_windows_for_a_band_of_many_lines():
    # 64 lines under a semicircle: sharp windows are a coin toss per line near an edge and the data
    # alone leave them wide open; the resolution-matched windows are fixed to a few percent
    beta, rng = 8.0, np.random.default_rng(5)
    e = np.sort(rng.uniform(-2.0, 2.0, 64))
    wt = np.sqrt(1.0 - (e / 2.0) ** 2) * rng.gamma(2.0, 0.5, 64)
    wt /= wt.sum()
    x = torch.linspace(0.0, 1.0, 65, dtype=torch.float64)
    G = sum(w_ * torch.exp(-x * beta * e_) / (1.0 + math.exp(-beta * e_)) for e_, w_ in zip(e, wt))
    sigma = 1e-3 * G.max() * torch.ones_like(G)
    G = G + sigma * torch.randn(G.shape, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    r = data_resolution(x, beta, sigma)
    wins = r.windows()
    soft = prior_free_bounds(G, x, beta, sigma, windows=wins, resolution=r)
    truth = r.weights_of_lines(e, wt, wins)
    for bnd, t in zip(soft, truth):
        assert bnd["feasible"] and bnd["lo"] - 1e-6 <= t <= bnd["hi"] + 1e-6, (bnd, t)
    sharp = prior_free_bounds(G, x, beta, sigma)
    width = lambda bnds: float(np.mean([b_["hi"] - b_["lo"] for b_ in bnds]))
    assert width(soft) < 0.06 and width(sharp) > 4.0 * width(soft)


def test_the_report_leads_with_the_resolved_windows():
    path = next((q for q in ("out/step3/F3L_60k_s1.pt", "out/flow/F_60k.pt") if os.path.exists(q)), None)
    if path is None:
        pytest.skip("no flow checkpoint present")
    from poleflow.models.flow import load_flow
    flow = load_flow(path).eval()
    inst = C.draw(C.realize("lorentz pair"), 1e-3, 7)
    rep = continue_posterior(flow, inst.G, inst.truth.x, 8.0, inst.sigma, inst.isr, n_samples=32,
                             generator=torch.Generator().manual_seed(1))
    rows = rep.resolved
    assert len(rows) >= 3 and abs(sum(w["mean"] for w in rows) - 1.0) < 1e-6
    assert math.isinf(rows[0]["window"][0]) and math.isinf(rows[-1]["window"][1])
    for w in rows:
        assert w["lo"] - 1e-9 <= w["q05"] <= w["q95"] <= w["hi"] + 1e-9      # inside what the data allow
    # the exact weights of the truth, in the report's own windows
    p = inst.truth.poles
    wins = [tuple(w["window"]) for w in rows]
    truth = rep.resolution.weights_of_poles(p.eps / 8.0, p.gamma / 8.0, p.a, p.b, wins)[0]
    assert all(w["lo"] - 1e-6 <= t <= w["hi"] + 1e-6 for w, t in zip(rows, truth))
    # the data alone say far more about these windows than about the sharp ones
    assert np.mean([w["hi"] - w["lo"] for w in rows]) < 0.3 * np.mean([w["hi"] - w["lo"] for w in rep.windows])
    text = rep.summary()
    assert text.index("edges as soft as that resolution") < text.index("with sharp edges")
    # the user's own edges, and no resolved table when it is switched off
    rep2 = continue_posterior(flow, inst.G, inst.truth.x, 8.0, inst.sigma, inst.isr, n_samples=16,
                              bounds=False, edges=(-1.0, 1.0), generator=torch.Generator().manual_seed(1))
    assert [w["window"] for w in rep2.resolved] == [(-math.inf, -1.0), (-1.0, 1.0), (1.0, math.inf)]
    rep3 = continue_posterior(flow, inst.G, inst.truth.x, 8.0, inst.sigma, inst.isr, n_samples=16,
                              bounds=False, resolved=False, generator=torch.Generator().manual_seed(1))
    assert rep3.resolved == [] and rep3.resolution is None and len(rep3.windows) == len(DEFAULT_WINDOWS)


def test_the_smoothed_band_of_the_report_carries_the_weights_of_the_resolved_windows():
    """`PosteriorReport.resolved_band`: every sample smoothed over one resolvable cell.  The area
    under the mean between two edges is the mean weight of the resolution-matched window between
    them, zero-width lines included, and the whole weight is on the grid."""
    from poleflow.physics.poles import PoleSet
    from poleflow.posterior import PosteriorReport

    beta = 8.0
    res = _resolution(beta, 1e-3)
    g = torch.Generator().manual_seed(3)
    n, k = 70, 5                                        # more samples than one chunk of 64
    eps = torch.tensor([-2.0, -0.6, 0.0, 0.9, 2.4]).repeat(n, 1) + 0.05 * torch.randn(n, k, generator=g)
    gamma = torch.tensor([0.3, 0.02, 0.0, 0.1, 0.5]).repeat(n, 1)      # one zero-width line
    a = torch.tensor([0.25, 0.2, 0.1, 0.25, 0.2]).repeat(n, 1)
    b = torch.tensor([0.02, -0.02, 0.0, 0.01, -0.01]).repeat(n, 1)
    omega = np.linspace(-8.0, 8.0, 801)
    rep = PosteriorReport(poles=PoleSet(eps, gamma, a, b), omega=omega, band={}, chi2=np.ones(n),
                          chi2_target=1.0, n_samples=n, n_accepted=n, n_kept_raw=0, resolution=res)
    sm = rep.resolved_band()
    assert set(sm) == {"mean", "q05", "q95"} and all(v.shape == omega.shape for v in sm.values())
    assert (sm["q05"] <= sm["q95"] + 1e-12).all()
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (sm["mean"][1:] + sm["mean"][:-1]) * np.diff(omega))])
    area = lambda lo, hi: float(np.interp(hi, omega, cum) - np.interp(lo, omega, cum))
    windows = [(-math.inf, -8.0), (-8.0, -1.5), (-1.5, -0.3), (-0.3, 0.5), (0.5, 1.5), (1.5, 8.0),
               (8.0, math.inf)]
    want = res.weights_of_poles(eps.numpy(), gamma.numpy(), a.numpy(), b.numpy(), windows).mean(0)
    for (lo, hi), wt in list(zip(windows, want))[1:-1]:
        assert abs(area(lo, hi) - wt) < 3e-3, (lo, hi, area(lo, hi), wt)
    assert abs(area(-8.0, 8.0) - want[1:-1].sum()) < 3e-3 and want[1:-1].sum() > 0.95
    # the line at zero is a peak one cell wide, not a spike
    assert sm["mean"].max() < 3.0
    # with a quarter of a cell, as the figure draws it, no peak moves: the narrow pole at 0.9
    fine = rep.resolved_band(cells=0.25)["mean"]
    near = (omega > 0.5) & (omega < 1.4)
    at_fine, at_cell = omega[near][np.argmax(fine[near])], omega[near][np.argmax(sm["mean"][near])]
    assert abs(at_fine - 0.9) < 0.07 and at_cell < at_fine - 0.05, (at_fine, at_cell)
    # a coarser grid gives the same curve
    coarse = rep.resolved_band(omega[::4])
    assert np.abs(coarse["mean"] - sm["mean"][::4]).max() < 0.02 * sm["mean"].max()
    assert PosteriorReport(poles=rep.poles, omega=omega, band={}, chi2=np.ones(n), chi2_target=1.0,
                           n_samples=n, n_accepted=n, n_kept_raw=0).resolved_band() is None
