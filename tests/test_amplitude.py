"""The amplitude form: pole sets that cannot go negative."""

import math

import numpy as np
import torch

from poleflow.models.amplitude import (AmplitudeCoords, PositiveForm, amplitudes_from_poles,
                                       nearest_amplitudes)
from poleflow.models.flow import PoleCoords, negative_weight
from poleflow.physics.poles import PoleSet


def _residues(eps, gamma, c):
    E = eps - 1j * gamma
    M = -2j * np.pi / (E[:, None] - E.conj()[None, :])
    return c * (M @ c.conj())


def _spectrum(eps, gamma, a, b, w):
    d = w[:, None] - eps
    return ((a * gamma - b * d) / (np.pi * (d * d + gamma * gamma))).sum(1)


class _Model:
    P = 12

    def __init__(self, gamma_min=0.05):
        self.coords = PoleCoords(gamma_min)

    def nu_max(self, beta):
        return 160.0


def test_the_squared_modulus_is_the_spectrum_of_the_residues():
    rng = np.random.default_rng(0)
    eps, gamma = rng.normal(0, 5, 6), 0.2 + rng.exponential(1.0, 6)
    c = rng.normal(size=6) + 1j * rng.normal(size=6)
    r = _residues(eps, gamma, c)
    w = np.linspace(-40, 40, 2001)
    phi = (c / (w[:, None] - (eps - 1j * gamma))).sum(1)
    assert np.allclose(np.abs(phi) ** 2, _spectrum(eps, gamma, r.real, r.imag, w), rtol=1e-11, atol=1e-13)
    assert abs(r.imag.sum()) < 1e-12 * r.real.sum() and r.real.sum() > 0


def test_amplitudes_of_a_non_negative_pole_set_give_its_residues_back():
    rng = np.random.default_rng(1)
    for _ in range(50):
        n = int(rng.integers(1, 13))
        eps, gamma = rng.normal(0, 15, n), 0.1 + rng.exponential(2.0, n)
        c = rng.normal(size=n) + 1j * rng.normal(size=n)
        r = _residues(eps, gamma, c)
        back = _residues(eps, gamma, amplitudes_from_poles(eps, gamma, r.real, r.imag))
        assert np.abs(back - r).max() < 1e-9 * np.abs(r).max()


def test_a_dip_below_zero_is_closed_and_the_weight_kept():
    rng = np.random.default_rng(2)
    w = np.linspace(-300, 300, 600001)
    seen = 0
    for _ in range(40):
        n = int(rng.integers(2, 13))
        eps, gamma = rng.normal(0, 10, n), 0.1 + rng.exponential(1.5, n)
        a = rng.dirichlet(np.ones(n))
        d = 0.5 * np.tanh(0.2 * rng.normal(size=n))
        b = d - d.sum() * a
        A = _spectrum(eps, gamma, a, b, w)
        negative = -np.trapezoid(np.minimum(A, 0.0), w)
        r = _residues(eps, gamma, amplitudes_from_poles(eps, gamma, a, b))
        A2 = _spectrum(eps, gamma, r.real, r.imag, w)
        assert A2.min() > -1e-12 and abs(r.real.sum() - 1.0) < 1e-9
        if negative > 1e-3:
            seen += 1
    assert seen >= 5                                   # the draws do hold spectra with dips


def test_the_nearest_positive_spectrum_is_nearer_than_the_one_with_merged_zeros():
    rng = np.random.default_rng(6)
    w = np.linspace(-300, 300, 600001)
    dw = w[1] - w[0]
    nearer, seen = 0, 0
    for _ in range(30):
        n = int(rng.integers(3, 10))
        eps, gamma = rng.normal(0, 6, n), 0.1 + rng.exponential(1.0, n)
        a = rng.dirichlet(np.ones(n))
        d = 0.5 * np.tanh(0.3 * rng.normal(size=n))
        b = d - d.sum() * a
        A = _spectrum(eps, gamma, a, b, w)
        if -np.minimum(A, 0.0).sum() * dw < 1e-3:
            # nowhere negative: the amplitudes of the set itself
            c = nearest_amplitudes(eps, gamma, a, b)
            if A.min() >= 0:
                assert np.abs(_residues(eps, gamma, c) - (a + 1j * b)).max() < 1e-8
            continue
        seen += 1
        cut = np.maximum(A, 0.0)
        cut /= cut.sum() * dw
        dist = []
        for c in (amplitudes_from_poles(eps, gamma, a, b), nearest_amplitudes(eps, gamma, a, b)):
            r = _residues(eps, gamma, c)
            B = _spectrum(eps, gamma, r.real, r.imag, w)
            assert B.min() > -1e-12
            dist.append(np.abs(B / (B.sum() * dw) - cut).sum() * dw)
        nearer += dist[1] <= dist[0] + 1e-9
    assert seen >= 10 and nearer >= 0.9 * seen


def test_coordinates_decode_to_the_poles_they_were_made_from():
    rng = np.random.default_rng(3)
    for tail in (0, 1):
        form = PositiveForm(_Model(), tail=tail)
        N, P = 5, 12
        eps = torch.tensor(rng.normal(0, 10, (N, P)))
        gamma = torch.tensor(0.05 + rng.exponential(1.0, (N, P)))
        a, b = torch.zeros(N, P, dtype=torch.float64), torch.zeros(N, P, dtype=torch.float64)
        for i in range(N):
            n = 3 + i
            c = rng.normal(size=n) + 1j * rng.normal(size=n)
            c = c - c.mean() if tail else c           # tail = 1: the amplitudes sum to zero
            r = _residues(eps[i, :n].numpy(), gamma[i, :n].numpy(), c)
            r = 0.7 * r / r.real.sum()
            a[i, :n], b[i, :n] = torch.tensor(r.real), torch.tensor(r.imag)
            gamma[i, n], a[i, n] = 0.0, 0.3                              # one zero-width line
        z, line = form.start(PoleSet(eps, gamma, a, b))
        assert bool((line.sum(-1) == 1).all())
        out = form.coords.decode(z, norm=torch.ones(N, dtype=torch.float64), nu_max=160.0, lines=line)
        on = a != 0
        for k, want in (("eps", eps), ("gamma", gamma), ("a", a), ("b", b)):
            assert float(((getattr(out, k) - want) * on).abs().max()) < 1e-9
        assert float(out.a[~on].abs().max()) == 0.0


def test_any_coordinates_decode_to_a_normalised_spectrum_that_is_nowhere_negative():
    g = torch.Generator().manual_seed(4)
    for tail in (0, 1, 2):
        coords = AmplitudeCoords(PoleCoords(0.05), tail=tail)
        x = torch.randn(32, 12, 5, generator=g, dtype=torch.float64)
        lines = torch.rand(32, 12, generator=g) < 0.2
        norm = 0.5 + torch.rand(32, generator=g, dtype=torch.float64)
        ps = coords.decode(x, norm=norm, nu_max=160.0, lines=lines)
        assert float((ps.a.sum(-1) - norm).abs().max()) < 1e-12
        assert float(ps.b.sum(-1).abs().max()) < 1e-12
        assert float((negative_weight(ps) / norm).max()) < 1e-12
        assert bool((ps.a[ps.gamma == 0] >= 0).all())
        # the moments up to the 2 tail-th exist: sum_p r_p E_p^n is real (no omega^-(n+1) tail)
        wide = (ps.gamma > 0) & (ps.a != 0)
        E, r = torch.complex(ps.eps, -ps.gamma), torch.complex(ps.a, ps.b) * wide
        many = wide.sum(-1) > tail
        for n in range(1, 2 * tail + 1):
            mu = (r * E ** n).sum(-1)
            size = (r.abs() * E.abs() ** n).sum(-1)
            assert float((mu.imag / size)[many].abs().max()) < 1e-9


def test_the_decoded_poles_are_differentiable_in_the_coordinates():
    from poleflow.physics import rowwise_jacobian

    g = torch.Generator().manual_seed(5)
    coords = AmplitudeCoords(PoleCoords(0.05), tail=1)
    x = torch.randn(3, 6, 5, generator=g, dtype=torch.float64)
    x[..., 4] = 1.0
    norm = torch.ones(3, dtype=torch.float64)

    def poles(v):
        ps = coords.decode(v, norm=norm, nu_max=160.0)
        return torch.stack([ps.eps, ps.gamma, ps.a, ps.b], -1).reshape(3, -1)

    xg = x.clone().requires_grad_(True)
    J = rowwise_jacobian(poles(xg), xg)
    h = 1e-6
    for k in (0, 1, 2, 3, 7, 12, 13):
        up, down = x.clone(), x.clone()
        up.reshape(3, -1)[:, k] += h
        down.reshape(3, -1)[:, k] -= h
        fd = (poles(up) - poles(down)) / (2 * h)
        assert float((fd - J[:, :, k]).abs().max()) < 1e-6 * max(1.0, float(J[:, :, k].abs().max()))
    assert math.isfinite(float(J.abs().max()))
