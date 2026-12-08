"""The evaluation suite: frozen cases, the shared scorer, statistics, the runner."""

import os

import numpy as np
import pytest
import torch

from poleflow.evaluation import cases as C
from poleflow.evaluation import methods as M
from poleflow.physics import PoleGreens
from poleflow.physics.poles import PoleSet


# ---------------------------------------------------------------- cases --- #
@pytest.mark.parametrize("name", list(C.CASES))
def test_every_case_realises_normalised(name):
    tr = C.realize(name)
    assert tr.A.shape == (1, tr.quad.nodes.numel())
    assert tr.G_clean.shape == (1, C.NTAU + 1)
    norm = float((tr.A * tr.quad.weights).sum())
    assert abs(norm - 1.0) < 2e-3, norm
    # fermionic sum rule G(0) + G(beta) = 1 on the endpoint grid
    assert abs(float(tr.G_clean[0, 0] + tr.G_clean[0, -1]) - 1.0) < 2e-3


def test_pole_cases_carry_their_count():
    for c in C.CASES.values():
        if isinstance(c.spec, C.PoleSpec):
            assert c.n_true == len(c.spec.eps)


def test_fano_band_matches_the_judge_construction():
    """The registry reproduces judge_map_screen.py's float path exactly."""
    beta, quad = 8.0, C.realize("fano band").quad
    ks = np.linspace(-1, 1, 5)
    eps = (0.3 + ks * 1.2).tolist()
    a, t = [0.2] * 5, np.clip(0.7 * ks, -0.45, 0.45).tolist()
    a_, t_ = np.array(a), np.array(t)
    b = a_ * (t_ - (a_ * t_).sum() / a_.sum())
    ps = PoleSet(eps=torch.tensor([eps]) * beta, gamma=torch.tensor([[0.5] * 5]) * beta,
                 a=torch.tensor([a]).double().float(), b=torch.tensor([b.tolist()]).float())
    x = torch.linspace(0.0, 1.0, 65)
    tr = C.realize("fano band")
    assert torch.equal(tr.A, ps.spectral(quad.nodes))
    assert torch.equal(tr.G_clean, PoleGreens(quad)(ps, x))


def test_noise_draws_are_deterministic_and_seeded():
    tr = C.realize("asym triplet")
    a, b, c = C.draw(tr, 1e-3, 7), C.draw(tr, 1e-3, 7), C.draw(tr, 1e-3, 8)
    assert torch.equal(a.G, b.G)
    assert not torch.equal(a.G, c.G)


# --------------------------------------------------------------- scorer --- #
def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        M.make_method("magic")


# ---------------------------------------------------------------- stats --- #
# --------------------------------------------------------------- runner --- #
def test_holstein_fixture_matches_pin():
    path = os.path.join(os.path.dirname(C.__file__), "fixtures", C.HOLSTEIN_FIXTURE["file"])
    if not os.path.exists(path):
        pytest.skip("Holstein fixture not built (scripts/dqmc/build_holstein_fixture.py)")
    mg = C.holstein_cell()
    assert mg.n_bins == 400 and mg.n_tau == 81
    assert mg.covariance(1e-10, method="structured")["chi2_target"] == pytest.approx(0.17529,
                                                                                      abs=1e-5)
