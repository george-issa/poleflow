"""Tests for the real-DQMC reading path.

The file-format readers are skipped when the datasets are not present, but the
universal :func:`from_bins` entry point and the convention checks always run --
those are what a user hits when bringing their own data, and they are where the
silent mistakes live.
"""

import math
import os

import numpy as np
import pytest
import torch

from poleflow.data import MeasuredGreens, from_bins, read_holstein_cube
from poleflow.paths import data_path
from poleflow.physics import PoleGreens, PoleSet, SpectralQuadrature

CUBE = str(data_path("datasets", "real", "george_325.jld2"))
have_cube = os.path.exists(CUBE)


def synthetic_bins(n_bins=400, n_tau=41, beta=10.0, seed=0, sign=+1.0):
    """Bins from a known two-pole spectrum, with correlated noise."""
    quad = SpectralQuadrature(nu_c=beta * 20.0, h=0.09, dtype=torch.float64)
    poles = PoleSet(
        eps=torch.tensor([[-1.5 * beta, 1.8 * beta]], dtype=torch.float64),
        gamma=torch.tensor([[0.4 * beta, 0.5 * beta]], dtype=torch.float64),
        a=torch.tensor([[0.45, 0.55]], dtype=torch.float64),
        b=torch.zeros(1, 2, dtype=torch.float64),
    )
    tau = torch.linspace(0, beta, n_tau, dtype=torch.float64)
    clean = PoleGreens(quad)(poles, tau / beta)[0]
    g = torch.Generator().manual_seed(seed)
    d = (tau.reshape(-1, 1) - tau.reshape(1, -1)).abs() / beta
    R = 0.85 * torch.exp(-d / 0.1) + 0.15 * torch.eye(n_tau, dtype=torch.float64)
    L = torch.linalg.cholesky(R)
    noise = (torch.randn(n_bins, n_tau, generator=g, dtype=torch.float64) @ L.T) * 1e-3
    return sign * (clean.unsqueeze(0) + noise), tau, beta


def test_from_bins_reads_the_sum_rule():
    bins, tau, beta = synthetic_bins()
    mg = from_bins(bins, beta, tau=tau, dtype=torch.float64)
    sr = mg.check_sum_rule()
    assert sr["ok"], sr
    assert abs(sr["norm"] - 1.0) < 5e-3


def test_sum_rule_check_catches_a_forced_wrong_sign():
    """With detection overridden, the sum rule still flags the mistake."""
    bins, tau, beta = synthetic_bins(sign=-1.0)
    wrong = from_bins(bins, beta, tau=tau, sign_flip=False, dtype=torch.float64)
    assert not wrong.check_sum_rule()["ok"]
    assert wrong.check_sum_rule()["deviation"] > 1.5
    fixed = from_bins(bins, beta, tau=tau, sign_flip=True, dtype=torch.float64)
    assert fixed.check_sum_rule()["ok"]


def test_sum_rule_check_still_fails_when_neither_sign_works():
    """Detection must not paper over a dataset that is not a fermionic G."""
    bins, tau, beta = synthetic_bins()
    mg = from_bins(3.7 * bins, beta, tau=tau, dtype=torch.float64)
    assert not mg.check_sum_rule()["ok"]


def test_endpoint_dependence_is_excluded_from_the_covariance():
    bins, tau, beta = synthetic_bins(n_tau=41)
    mg = from_bins(bins, beta, tau=tau, dtype=torch.float64)
    assert mg.n_independent == mg.n_tau - 1
    cov = mg.covariance()
    assert cov["inv_sqrt_R"].shape == (mg.n_tau - 1, mg.n_tau - 1)
    assert cov["sigma"].numel() == mg.n_tau - 1


def test_chi2_target_approaches_one_when_bins_outnumber_slices():
    """The calibration is only trustworthy when N_bins >> L_tau."""
    bins, tau, beta = synthetic_bins(n_bins=4000, n_tau=21)
    mg = from_bins(bins, beta, tau=tau, dtype=torch.float64)
    assert mg.covariance()["chi2_target"] > 0.9

    # Same data, far fewer bins: the target falls away from 1, and a run
    # "reaching chi2 = 1" there would be reaching nothing in particular.
    starved = from_bins(bins[:22], beta, tau=tau, dtype=torch.float64)
    assert starved.covariance()["chi2_target"] < 0.85
    assert starved.covariance()["chi2_target"] < mg.covariance()["chi2_target"] - 0.1


def test_the_exact_G_is_not_rejected_when_the_covariance_comes_from_few_bins():
    """With few bins per time slice the exact G scores well above ``chi2_target`` of
    ``covariance``; ``calibration`` measures on held-out bins what it does score, and how far its residuals reach."""
    from poleflow.posterior import box_half_width

    L, beta = 60, 10.0
    tau = torch.linspace(0.0, beta, L + 2, dtype=torch.float64)[1:-1]
    # noise at tau correlated with the noise at beta - tau, as in particle-hole symmetric data:
    # not the exponential decay the estimator shrinks towards
    E = torch.exp(-(tau.reshape(-1, 1) - tau.reshape(1, -1)).abs())
    A = 0.8 * torch.eye(L, dtype=torch.float64) + 0.6 * torch.eye(L, dtype=torch.float64).flip(0)
    R = A @ E @ A.T
    R = R / (R.diagonal().sqrt().reshape(-1, 1) * R.diagonal().sqrt().reshape(1, -1))
    w, V = torch.linalg.eigh(R)
    root = V * w.clamp_min(0.0).sqrt()
    G = 0.5 * torch.exp(-tau) + 0.5 * torch.exp(-(beta - tau))

    def score(n_bins, seed):
        """chi2 of the exact G over the two targets, and its largest whitened residual over the box."""
        g = torch.Generator().manual_seed(seed)
        bins = G + 1e-3 * torch.randn(n_bins, L, generator=g, dtype=torch.float64) @ root.T
        mg = MeasuredGreens(bins=bins, tau=tau, beta=beta, includes_endpoints=False)
        cov, cal = mg.covariance(1e-10, method="structured"), mg.calibration(1e-10, method="structured")
        r = cov["inv_sqrt_R"] @ ((mg.mean - G) / (cov["sigma"] / math.sqrt(n_bins)))
        c = float((r ** 2).mean())
        return {"old": c / cov["chi2_target"], "new": c / cal["chi2_target"],
                "rejected_old": c / cov["chi2_target"] > 1.0 + 3.0 * math.sqrt(2.0 / L),
                "rejected": c / cal["chi2_target"] > 1.0 + 3.0 * cal["chi2_spread"],
                "outside": float(r.abs().max()) > max(cal["box_sigma"], box_half_width(L)), "cal": cal}

    few = [score(120, s) for s in range(16)]
    old, new = np.mean([f["old"] for f in few]), np.mean([f["new"] for f in few])
    assert old > 1.3 and sum(f["rejected_old"] for f in few) >= 4     # the target of the sample alone is too low
    assert 0.8 < new < 1.2
    assert sum(f["rejected"] for f in few) <= 1          # the exact G is accepted
    assert sum(f["outside"] for f in few) <= 1           # and is inside the box of the range from the data alone
    assert few[0]["cal"]["chi2_spread"] > math.sqrt(2.0 / L)

    cal = score(6000, 0)["cal"]                           # many bins: the values of a known covariance
    assert abs(cal["factor"] - 1.0) < 0.05
    assert abs(cal["chi2_spread"] - math.sqrt(2.0 / L)) < 0.03
    assert abs(cal["box_sigma"] - box_half_width(L)) < 0.4


def test_slices_whose_bins_were_rounded_away_are_left_out_of_the_fit():
    """Bins written with six decimals: where G is small most bins hold one value, the error bar
    comes from the few that differ and the mean is off by many of them.  Those slices are left
    out, and the exact G then scores what the held-out target says."""
    beta, L, N = 20.0, 81, 100
    tau = torch.linspace(0.0, beta, L, dtype=torch.float64)
    e = torch.tensor([-1.4, 1.4], dtype=torch.float64)
    G = (0.5 * torch.exp(-tau[:, None] * e - torch.nn.functional.softplus(-beta * e))).sum(-1)
    z = torch.randn(N, L, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    for k in range(1, L):
        z[:, k] = 0.8 * z[:, k - 1] + 0.6 * z[:, k]
    bins = (G + 2e-3 * (G + 1e-7) * z).numpy()

    full = from_bins(bins, beta, dtype=torch.float64)
    assert full.rounded_slices.numel() == 0 and full.statistical_slices.numel() == L - 1
    cut = from_bins(np.round(bins, 6), beta, dtype=torch.float64)
    gone = set(cut.rounded_slices.tolist())
    assert len(gone) >= 5
    cov, cal = cut.covariance(1e-10, method="structured"), cut.calibration(1e-10, method="structured")
    sl = cov["slices"]
    assert not gone & set(sl.tolist()) and sl.numel() >= 20
    assert 0.5 < cal["chi2_target"] < 3.0 and cal["box_sigma"] < 10.0      # was 6e23 and 2e13
    r = cov["inv_sqrt_R"] @ ((cut.mean[sl] - G[sl]) / (cov["sigma"] / math.sqrt(N)))
    assert float((r ** 2).mean()) < cal["chi2_target"] * (1.0 + 3.0 * cal["chi2_spread"])   # 60 with them
    # slices pinned by a symmetry are not counted as rounded
    pinned = from_bins(np.concatenate([np.full((N, 1), 0.5), bins[:, 1:-1], np.full((N, 1), 0.5)], axis=1), beta,
                       dtype=torch.float64)
    assert pinned.rounded_slices.numel() == 0
    # a slice where every bin holds the same rounded value is counted, and what the model is shown
    # as the error bar of the lost slices is that of the fitted ones, not that of the last digit
    from poleflow.posterior import check_measured, continue_measured
    flat = (np.round(bins, 6).std(0)[:-1] < 1e-15).sum()
    assert flat >= 5 and len(gone) + sl.numel() == L - 1
    seen = {}

    def spy(flow, G, x, beta_, sigma, *a, **kw):
        seen.update(sigma=sigma, notes=kw.get("notes"))

    import poleflow.posterior as P
    old, P.continue_posterior = P.continue_posterior, spy
    try:
        continue_measured(None, cut)
    finally:
        P.continue_posterior = old
    lost = torch.tensor(sorted(gone))
    shown, smallest = seen["sigma"][lost].double(), float(cov["sigma"].min()) / math.sqrt(N)
    assert smallest * (1 - 1e-9) <= float(shown.min()) and float(shown.max()) < 3.0 * smallest   # not a digit's
    rel = lambda s, mg: float((s / mg.mean.abs().max()).median())
    assert 0.5 < rel(seen["sigma"], cut) / rel(full.sigma_mean, full) < 2.0  # the error bar of the run
    assert f"at {len(gone)} of the {L - 1} time slices" in seen["notes"][0]
    # rounded until little or nothing is left: refused with the reason
    for digits, word in ((4, "only"), (2, "only|no time slice")):
        worse = from_bins(np.round(bins, digits), beta, dtype=torch.float64)
        with pytest.raises(ValueError, match=word):
            check_measured(worse)
    none = MeasuredGreens(bins=torch.full((8, 5), 0.25, dtype=torch.float64) , tau=torch.linspace(0, 1, 5), beta=1.0)
    with pytest.raises(ValueError, match="no time slice can be fitted"):
        none.covariance()


def test_bins_are_held_out_from_four_bins_up():
    from scipy.stats import t as student

    bins, tau, beta = synthetic_bins(n_bins=16, n_tau=41)
    for n in (2, 3):                                     # none can be held out: a known covariance
        cal = MeasuredGreens(bins=bins[:n], tau=tau, beta=beta).calibration(1e-10, method="structured")
        assert cal["box_sigma"] is None and cal["factor"] == 1.0
    for n in (4, 6, 10, 16):
        mg = MeasuredGreens(bins=bins[:n], tau=tau, beta=beta)
        cal = mg.calibration(1e-10, method="structured")
        assert math.isfinite(cal["chi2_target"]) and cal["factor"] > 1.0
        if n <= 14:                                      # one bin held out: only n splits, so not below
            L = int(mg.statistical_slices.numel())       # the box of a Student distribution
            assert cal["box_sigma"] >= float(student.isf(0.01 / (2 * L), n - 2)) - 1e-9


def test_eigenvalue_floor_bounds_the_whitener():
    """The floor caps the whitener's amplification at 1/sqrt(floor)."""
    bins, tau, beta = synthetic_bins(n_bins=45, n_tau=41)
    mg = from_bins(bins, beta, tau=tau, dtype=torch.float64)
    for f in (0.05, 0.25, 0.5):
        R_inv_sqrt = mg.covariance(f)["inv_sqrt_R"]
        lam = torch.linalg.eigvalsh(R_inv_sqrt)
        assert float(lam.max()) <= 1.0 / math.sqrt(f) + 1e-6
    unfloored = float(torch.linalg.eigvalsh(
        mg.covariance(0.0)["inv_sqrt_R"]).max())
    # Compare at a floor that actually binds for this dataset: the unfloored
    # amplification must exceed 1/sqrt(f), otherwise flooring is a no-op and
    # the strict inequality below would compare a number with itself.
    f_binding = 0.5
    assert unfloored > 1.0 / math.sqrt(f_binding), (
        "test data too well-conditioned for the floor to bind; raise f_binding")
    floored = float(torch.linalg.eigvalsh(
        mg.covariance(f_binding)["inv_sqrt_R"]).max())
    assert unfloored > floored


def test_bad_shapes_are_rejected():
    with pytest.raises(ValueError):
        MeasuredGreens(bins=torch.zeros(5), tau=torch.zeros(5), beta=1.0)
    with pytest.raises(ValueError):
        MeasuredGreens(bins=torch.zeros(4, 5), tau=torch.zeros(6), beta=1.0)
    with pytest.raises(ValueError):
        MeasuredGreens(bins=torch.zeros(1, 5), tau=torch.zeros(5), beta=1.0)


@pytest.mark.skipif(not have_cube, reason="site-Holstein cube not present")
@pytest.mark.parametrize("n_idx,expected_n", [(19, 1.00), (3, 0.20), (9, 0.50)])
def test_holstein_cube_conventions(n_idx, expected_n):
    """G(0) = 1 - n/2 and the sum rule, read straight off the file."""
    mg = read_holstein_cube(CUBE, n_idx=n_idx, omega_idx=1, beta_idx=5)
    assert mg.check_sum_rule()["ok"], mg.summary()
    assert abs(float(mg.mean[0]) - (1.0 - expected_n / 2)) < 5e-3
    assert mg.includes_endpoints
    assert mg.n_tau == int(round(mg.beta / 0.1)) + 1


@pytest.mark.skipif(not have_cube, reason="site-Holstein cube not present")
def test_holstein_cube_attaches_a_reference_spectrum():
    mg = read_holstein_cube(CUBE, n_idx=19, omega_idx=1, beta_idx=5)
    assert mg.reference is not None
    ws, A = mg.reference
    assert ws.numel() == A.numel()
    assert float(A.min()) > -1e-6, "reference DOS should be non-negative"
    norm = float(torch.trapezoid(A.double(), ws.double()))
    assert abs(norm - 1.0) < 0.05, f"reference DOS norm = {norm}"


def test_sign_convention_is_detected_by_default():
    """Neither convention is 'the' convention; the sum rule settles it."""
    bins, tau, beta = synthetic_bins()
    pos = from_bins(bins, beta, tau=tau, dtype=torch.float64)
    neg = from_bins(-bins, beta, tau=tau, dtype=torch.float64)
    assert pos.check_sum_rule()["ok"] and neg.check_sum_rule()["ok"]
    assert pos.meta["sign_flip"] is False
    assert neg.meta["sign_flip"] is True
    assert torch.allclose(pos.bins, neg.bins)
    # An explicit choice still wins over detection.
    forced = from_bins(-bins, beta, tau=tau, sign_flip=False, dtype=torch.float64)
    assert not forced.check_sum_rule()["ok"]


def test_ph_symmetric_pinned_slices_do_not_poison_chi2():
    """PH-symmetric DQMC pins G(0) = G(beta) = 1/2 to machine precision.

    Dividing a residual by that sigma ~ 1e-17 turned chi^2 into 1e27 on the
    real half-filled Hubbard dataset.  Pinned slices must be excluded from the
    whitened block, reported via pinned_deviation instead, and zero-weighted
    in the negativity stencils.
    """
    bins, tau, beta = synthetic_bins(n_bins=300, n_tau=41)
    # pin the endpoints exactly, as the algorithm does at half filling
    bins = bins.clone()
    bins[:, 0] = 0.5
    bins[:, -1] = 0.5
    mg = from_bins(bins, beta, tau=tau, dtype=torch.float64)

    sl = mg.statistical_slices
    assert 0 not in sl.tolist(), "pinned tau=0 slice must be excluded"
    assert mg.n_tau - 1 not in sl.tolist()
    cov = mg.covariance()
    assert cov["inv_sqrt_R"].shape == (sl.numel(), sl.numel())
    assert cov["n_independent"] == sl.numel()

    from poleflow.losses import chi2, negativity_stencil_weights
    G_pred = mg.mean.unsqueeze(0) + 1e-4      # imperfect but sane fit
    c = float(chi2(G_pred, mg.mean.unsqueeze(0), mg.sigma_mean.unsqueeze(0),
                   inv_sqrt_R=cov["inv_sqrt_R"], slices=cov["slices"]))
    assert c < 1e6, f"chi2 blew up on pinned data: {c}"

    dev = mg.pinned_deviation(G_pred)
    assert dev == pytest.approx(1e-4, rel=1e-6)

    w = negativity_stencil_weights(mg.sigma.pow(2))
    assert float(w["inv_var0"][0]) == 0.0 and float(w["inv_var0"][-1]) == 0.0
    assert float(w["inv_var0"][mg.n_tau // 2]) > 0.0

    # encoder-facing sigma is floored, raw sigma untouched
    assert float(mg.sigma_encoder[0]) >= 1e-6 * float(mg.sigma.max())
    assert float(mg.sigma[0]) < 1e-12


def test_structured_shrinkage_beats_lw_on_exp_correlated_bins():
    """Bins with a known exp-kernel correlation: the structured target should
    shrink hard (rho >> LW's) and calibrate chi2_target much nearer 1."""
    import torch
    from poleflow.data.noise import (ledoit_wolf_correlation,
                                   structured_shrunk_correlation, chi2_target)
    torch.manual_seed(0)
    L, N, xi_true = 60, 240, 0.8
    x = torch.linspace(0.0, 6.0, L, dtype=torch.float64)
    R_true = torch.exp(-(x[:, None] - x[None, :]).abs() / xi_true)
    Lch = torch.linalg.cholesky(R_true + 1e-10 * torch.eye(L, dtype=torch.float64))
    bins = (torch.randn(N, L, dtype=torch.float64) @ Lch.T) * 1e-3
    Z = (bins - bins.mean(0)) / bins.std(0)
    R_sample = (Z.T @ Z) / N
    _, R_lw, rho_lw = ledoit_wolf_correlation(bins)
    _, R_st, rho_st, xi_hat = structured_shrunk_correlation(bins, x)
    assert rho_st > 5 * max(rho_lw, 1e-3), (rho_st, rho_lw)
    assert abs(xi_hat - xi_true) / xi_true < 0.35, xi_hat
    t_lw = chi2_target(R_lw, R_sample)
    t_st = chi2_target(R_st, R_sample)
    assert abs(t_st - 1.0) < abs(t_lw - 1.0), (t_st, t_lw)
    assert 0.6 < t_st < 1.4, t_st


def test_autocorrelation_report_on_ar1_bins():
    """AR(1) bins with known correlation time: g must come back right, and
    independent bins must come back g ~ 1."""
    import math, torch
    from poleflow.data.real import autocorrelation_report
    torch.manual_seed(0)
    N, L, phi = 2000, 12, 0.7          # tau_int = (1+phi)/(2(1-phi)) ~ 2.83, g ~ 5.67
    base = torch.zeros(N)
    e = torch.randn(N)
    for i in range(1, N):
        base[i] = phi * base[i - 1] + e[i]
    bins = base.unsqueeze(1) + 0.3 * torch.randn(N, L)
    rep = autocorrelation_report(bins)
    g_true = (1 + phi) / (1 - phi)
    assert 0.5 * g_true < rep["g"] < 1.7 * g_true, rep["g"]
    rep0 = autocorrelation_report(torch.randn(N, L))
    assert rep0["g"] < 1.4, rep0["g"]
