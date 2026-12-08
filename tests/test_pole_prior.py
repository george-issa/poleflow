"""Pole-first training data and the Sinkhorn pole loss."""

import math

import pytest
import torch

from poleflow.data.pole_prior import PolePriorGenerator
from poleflow.physics import certify


def gen(seed=3):
    g = PolePriorGenerator(beta_range=(6.0, 10.0), P_max=12)
    g.seed_scalars(seed)
    return g


def test_labels_satisfy_every_constraint_and_are_canonical():
    g = gen()
    rng = torch.Generator().manual_seed(0)
    b = g.batch(24, rng)
    lab = b.poles_true
    for i in range(24):
        m = int(lab["n_true"][i])
        assert 1 <= m <= 12
        a = lab["a"][i]
        assert (a[m:] == 0).all(), "padding must carry zero weight"
        assert float(a[:m].sum()) == pytest.approx(1.0, rel=1e-5)
        assert float(lab["b"][i].sum()) == pytest.approx(0.0, abs=1e-6)
        assert (lab["b"][i, :m].abs() <= a[:m] * 0.5 + 1e-6).all()
        gam = lab["gamma"][i, :m]
        assert (gam >= 0.1 * math.pi).all(), "dimensionless width floor"
        # canonical: no sub-width pair survives
        e = lab["eps"][i, :m]
        for p in range(m):
            for q in range(p + 1, m):
                assert abs(float(e[p] - e[q])) >= 0.4 * min(float(gam[p]),
                                                            float(gam[q]))
        rep = certify(e.numpy() / b.beta, gam.numpy() / b.beta,
                      a[:m].numpy(), lab["b"][i, :m].numpy(), atol=1e-6)
        # Truths may dip slightly negative by design (no hard positivity in
        # training); the generator bounds the dip, it does not ban it.
        assert rep.is_positive or rep.negative_weight <= 5.5e-3


def test_batch_shape_and_consistency_with_forward_map():
    g = gen(5)
    rng = torch.Generator().manual_seed(1)
    b = g.batch(8, rng)
    assert b.meta["pole_labeled"]
    # A_true integrates to ~1 and G_clean endpoints obey the sum rule
    norms = b.quad.integrate(b.A_true)
    assert torch.allclose(norms, torch.ones_like(norms), atol=2e-3)
    ends = b.G_clean[:, 0] + b.G_clean[:, -1]
    assert torch.allclose(ends, torch.ones_like(ends), atol=2e-3)


def test_fixed_scalars_freezes_the_stream():
    g = gen(7)
    rng1 = torch.Generator().manual_seed(2)
    with g.fixed_scalars(99):
        b1 = g.batch(4, rng1)
    rng2 = torch.Generator().manual_seed(2)
    with g.fixed_scalars(99):
        b2 = g.batch(4, rng2)
    assert torch.equal(b1.poles_true["eps"], b2.poles_true["eps"])
    assert b1.beta == b2.beta


def test_motif_restriction_lorentz_only():
    import pytest
    with pytest.raises(ValueError):
        PolePriorGenerator(motifs=("lorentz", "nope"))
    g = PolePriorGenerator(beta_range=(8.0, 8.0), motifs=("lorentz",))
    g.seed_scalars(3)
    rng = torch.Generator().manual_seed(3)
    for _ in range(4):
        lab = g.batch(8, rng).poles_true
        # lorentz motifs emit one pole per feature: K <= 3, x2 if mirrored
        assert (lab["n_true"] <= 6).all()
        assert (lab["n_true"] >= 1).all()


def test_dispersive_prior_exercises_the_widened_channel():
    """M1's truths: the dispersive residue mode keeps every constraint and
    the 0.5% dip bound, and actually uses |b| > a (which the step-1 map
    structurally excludes) -- predominantly on clustered motifs, since an
    isolated pole's dispersive tail has nothing nearby to cancel it."""
    g = PolePriorGenerator(beta_range=(6.0, 10.0), residue_mode="dispersive")
    g.seed_scalars(11)
    rng = torch.Generator().manual_seed(11)
    ratios = []
    for _ in range(6):
        b = g.batch(16, rng)
        lab = b.poles_true
        for i in range(16):
            m = int(lab["n_true"][i])
            a = lab["a"][i, :m]
            bb = lab["b"][i, :m]
            assert float(a.sum()) == pytest.approx(1.0, rel=1e-5)
            assert float(bb.sum()) == pytest.approx(0.0, abs=1e-5)
            rep = certify((lab["eps"][i, :m] / b.beta).tolist(),
                          (lab["gamma"][i, :m] / b.beta).tolist(),
                          a.tolist(), bb.tolist(), atol=1e-6)
            assert rep.is_positive or rep.negative_weight <= 5.5e-3
            if m > 0:
                ratios.append(float((bb.abs() / a.clamp_min(1e-12)).max()))
    assert max(ratios) > 1.0, "widened channel never exercised"

    with pytest.raises(ValueError):
        PolePriorGenerator(residue_mode="nope")
