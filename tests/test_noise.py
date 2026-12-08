"""The noise model of the training data and the covariance estimate of measured bins."""

import torch

from poleflow.data import (
    NoiseModel,
    correlation_matrix,
    expected_chi2,
    ledoit_wolf_correlation,
    sample_correlated_noise,
    whitener,
)

DT = torch.float64


def test_correlated_noise_has_the_requested_covariance():
    x = torch.linspace(0, 1, 40, dtype=DT)
    G = torch.ones(20_000, 40, dtype=DT)
    model = NoiseModel(scale=1.0, xi=0.15, proportional=0.0, nugget=0.2)
    rng = torch.Generator().manual_seed(0)
    noise, sigma, R = sample_correlated_noise(G, x, model, rng)
    emp = (noise.T @ noise) / noise.shape[0] / (sigma[0].reshape(-1, 1) * sigma[0].reshape(1, -1))
    assert (emp - R).abs().max() < 0.05


def test_nugget_keeps_the_whitener_conditioned():
    """Without an independent component the correlation matrix is near-singular.

    Worst for the smooth (Gaussian) kernel, whose eigenvalues decay
    exponentially -- whitening with its inverse then demands an essentially exact
    fit along directions carrying no information.
    """
    x = torch.linspace(0, 1, 100, dtype=DT)
    for kind, min_gain in (("gauss", 1e4), ("exp", 5.0)):
        lam_no = torch.linalg.eigvalsh(
            correlation_matrix(x, xi=0.4, kind=kind, nugget=1e-12))
        lam_yes = torch.linalg.eigvalsh(
            correlation_matrix(x, xi=0.4, kind=kind, nugget=0.15))
        cond_no = float(lam_no.max() / lam_no.clamp_min(1e-30).min())
        cond_yes = float(lam_yes.max() / lam_yes.min())
        assert cond_no / cond_yes > min_gain, (
            f"{kind}: cond {cond_no:.3g} -> {cond_yes:.3g}")
        # The smallest eigenvalue is floored by the nugget itself, so the
        # whitener can never amplify by more than 1/sqrt(nugget).
        assert float(lam_yes.min()) >= 0.15 - 1e-9


def test_whitener_inverts_the_correlation():
    x = torch.linspace(0, 1, 60, dtype=DT)
    R = correlation_matrix(x, xi=0.1, nugget=0.1)
    W = whitener(R)
    assert torch.allclose(W @ R @ W, torch.eye(60, dtype=DT), atol=1e-8)


def test_ledoit_wolf_recovers_the_correlation_and_shrinks_sensibly():
    x = torch.linspace(0, 1, 50, dtype=DT)
    R = correlation_matrix(x, xi=0.12, nugget=0.15)
    Lch = torch.linalg.cholesky(R)
    rng = torch.Generator().manual_seed(0)
    bins = torch.randn(4000, 50, generator=rng, dtype=DT) @ Lch.T * 1e-3
    sigma, R_lw, rho = ledoit_wolf_correlation(bins)
    assert 0.0 <= rho <= 1.0
    assert (sigma - 1e-3).abs().max() < 1e-4
    assert (R_lw - R).abs().max() < 0.15
    # With many bins the estimate is good, so shrinkage should be light.
    assert rho < 0.3


def test_expected_chi2_is_at_most_one_and_falls_with_shrinkage():
    x = torch.linspace(0, 1, 60, dtype=DT)
    R = correlation_matrix(x, xi=0.2, nugget=0.1)
    vals = [expected_chi2(R, rho) for rho in (0.0, 0.1, 0.3, 0.6)]
    assert abs(vals[0] - 1.0) < 1e-9
    assert all(v <= 1.0 + 1e-12 for v in vals)
    assert vals[1] > vals[2] > vals[3], "more shrinkage should pull the target lower"


# --------------------------------------------------------------------------- #
# Objectives
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# Batch generation
# --------------------------------------------------------------------------- #
