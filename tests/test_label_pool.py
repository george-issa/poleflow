"""The pool of training labels and the batches made from it."""

import pytest
import torch

from poleflow.data.label_bank import build_label_bank
from poleflow.data.label_pool import (LABEL_SETTINGS, LabelPool, PooledGenerator, build_pool,
                                      stream_seed)
from poleflow.data.pole_prior import PolePriorGenerator
from poleflow.physics import PoleGreens, PoleSet

KEYS = ("eps", "gamma", "a", "b")


def _build(**kw):
    return build_pool(**{**dict(n_motif=96, n_exact=32, betas=(2.0, 8.0), held_fraction=0.25, seed=4,
                                chunk=32), **kw})


@pytest.fixture(scope="module")
def pool():
    return _build()


@pytest.fixture(scope="module")
def bank8():
    return build_label_bank(n_per_family=2, seed=5, beta_range=(8.0, 8.0),
                            families=("semicircle", "gauss_mixture"), P_max=12)


def _same(p, q):
    return all(torch.equal(p.parts[b][name][k], q.parts[b][name][k])
               for b in p.parts for name in p.parts[b] for k in p.parts[b][name])


def test_labels_are_the_generators_own_draws(pool):
    assert pool.counts() == {"motif": 192, "motif_held": 48, "exact": 64, "exact_held": 16}
    gen = PolePriorGenerator(**LABEL_SETTINGS)
    gen.seed_scalars(stream_seed(4, "motif", 8.0, 1))             # the second chunk at beta = 8
    part = pool.parts[8.0]["motif"]
    for i in range(32, 38):
        e, g, a, b = gen.sample_poles(8.0)
        m = len(e)
        assert int(part["n_true"][i]) == m
        for k, v in zip(KEYS, (torch.tensor(e) * 8.0, torch.tensor(g) * 8.0, torch.tensor(a), torch.tensor(b))):
            assert torch.equal(part[k][i, :m], v)
        assert (part["a"][i, m:] == 0).all() and (part["gamma"][i, m:] == 1).all()
    for name in ("motif", "exact"):
        lab = pool.parts[2.0][name]
        assert torch.allclose(lab["a"].sum(-1), torch.ones(lab["a"].shape[0]), atol=1e-5)
        assert (lab["n_true"] >= 1).all() and (lab["n_true"] <= 12).all()
    assert int(pool.parts[2.0]["exact"]["family"].max()) < len(pool.meta["exact_families"])


def test_pool_is_the_same_whoever_draws_it(pool, tmp_path):
    assert _same(pool, _build(workers=2))
    assert not _same(pool, _build(seed=5))
    path = tmp_path / "pool.pt"
    pool.save(path)
    back = LabelPool.load(path)
    assert _same(pool, back) and back.meta["seed"] == 4 and back.betas == (2.0, 8.0)
    torch.save({"version": 0, "meta": {}, "parts": {}}, path)
    with pytest.raises(ValueError, match="version"):
        LabelPool.load(path)


def test_batches_are_pole_closed_and_mixed_as_asked(pool):
    g = PooledGenerator(pool, p_exact=0.3, dtau_choices=(0.125,), dtype=torch.float64,
                        noise_scale_range=(1e-5, 3e-2))
    g.seed_scalars(3)
    betas, n_exact, n = set(), 0, 0
    for k in range(12):
        b = g.batch(32, torch.Generator().manual_seed(k))
        betas.add(b.beta)
        n_exact += sum(f.startswith("exact:") for f in b.family)
        n += 32
        lab = b.poles_true
        assert b.G.shape == (32, int(round(b.beta / 0.125)) + 1) and b.meta["split"] == "train"
        assert sum(f == "pole_mixture" for f in b.family) == int(b.meta["picks"]["motif"][0].numel())
        # the data are the label's own Green's function
        own = PoleGreens(b.quad)(PoleSet(*(lab[k_] for k_ in KEYS)), b.x)
        assert float((own - b.G_clean).abs().max()) < 1e-10
        assert float((b.G_clean[:, 0] + b.G_clean[:, -1] - 1).abs().max()) < 2e-5
        assert 1e-5 * 0.99 <= b.meta["noise"].scale <= 3e-2 * 1.01
        assert (lab["n_true"] >= 1).all() and (lab["n_true"] <= 12).all()
    assert betas == {2.0, 8.0}
    assert 0.2 < n_exact / n < 0.4


def test_the_stream_is_the_seeds(pool):
    def one(seed):
        g = PooledGenerator(pool, p_exact=0.2)
        g.seed_scalars(seed)
        return g.batch(16, torch.Generator().manual_seed(1))
    a, b, c = one(7), one(7), one(8)
    assert torch.equal(a.G, b.G) and a.family == b.family
    assert a.G.shape != c.G.shape or not torch.equal(a.G, c.G)


def test_the_standardisation_sample_is_the_pools_not_the_runs(pool):
    """Two runs with different seeds, one of them part-way through, draw the same sample."""
    a = PooledGenerator(pool, p_exact=0.3)
    a.seed_scalars(1)
    b = PooledGenerator(pool, p_exact=0.3)
    b.seed_scalars(2)
    b.batch(16, torch.Generator().manual_seed(0))
    state = b._cpu_rng.get_state()
    sa, sb = a.label_sample(64), b.label_sample(64)
    assert torch.equal(state, b._cpu_rng.get_state())             # the run's own stream is left alone
    assert len(sa) == 2 and sa[0]["eps"].shape == (64, 12)
    assert all(torch.equal(x[k], y[k]) for x, y in zip(sa, sb) for k in x)
    assert not torch.equal(sa[0]["eps"], PooledGenerator(pool, p_exact=0.6).label_sample(64)[0]["eps"])


def test_held_labels_are_not_the_training_labels(pool):
    for beta in pool.betas:
        for kind in ("motif", "exact"):
            rows = lambda d: {tuple(r.tolist()) for r in torch.cat([d["eps"], d["gamma"], d["a"]], 1)}
            assert not rows(pool.parts[beta][kind]) & rows(pool.parts[beta][kind + "_held"])
    h = PooledGenerator(pool, split="held", p_exact=0.5, beta_choices=(8.0,))
    h.seed_scalars(0)
    b = h.batch(64, torch.Generator().manual_seed(0))
    held = pool.parts[8.0]["motif_held"]
    pos, pick = b.meta["picks"]["motif"]
    assert b.meta["split"] == "held" and int(pick.max()) < held["eps"].shape[0]
    assert torch.equal(b.poles_true["eps"][pos], held["eps"][pick])


def test_bank_entries_give_the_generators_data(bank8):
    """The same bank entry through the pool and through the generator: one label, one spectrum, one G."""
    pool = build_pool(bank=bank8, n_motif=8, n_exact=0, held_fraction=0.0)
    assert pool.betas == (8.0,) and pool.counts()["bank"] == len(bank8) and pool.counts()["bank_held"] == 0
    assert pool.meta["bank"]["entries"] == len(bank8)
    base = PolePriorGenerator(**LABEL_SETTINGS, beta_choices=(8.0,), dtau_choices=(0.125,),
                              smooth_bank=bank8, p_smooth=1.0)
    base.seed_scalars(3)
    b0 = base.batch(40, torch.Generator().manual_seed(2))
    g = PooledGenerator(pool, p_smooth=1.0, dtau_choices=(0.125,))
    g.seed_scalars(3)
    b1 = g.batch(40, torch.Generator().manual_seed(2))
    assert all(f.startswith("smooth:") for f in b1.family) and b1.meta["n_smooth"] == 40
    pos, pick = b1.meta["picks"]["bank"]
    row1 = pool.parts[8.0]["bank"]["row"][pick].tolist()
    matched = 0
    for i in range(40):
        m = int(b0.poles_true["n_true"][i])
        j = next(r for r in range(len(bank8)) if int(bank8.n_true[r]) == m
                 and torch.equal(b0.poles_true["eps"][i, :m], bank8.eps[r, :m] * 8.0))
        if j not in row1:
            continue
        i1 = int(pos[row1.index(j)])
        matched += 1
        assert b0.family[i] == b1.family[i1]
        for k in KEYS:
            assert torch.equal(b0.poles_true[k][i], b1.poles_true[k][i1])
        assert torch.allclose(b0.A_true[i], b1.A_true[i1], atol=1e-6)
        assert torch.allclose(b0.G_clean[i], b1.G_clean[i1], atol=1e-6)
    assert matched >= 20


def test_held_share_of_the_bank_stays_out_of_training(bank8):
    pool = build_pool(bank=bank8, n_motif=8, n_exact=0, held_fraction=0.5)
    bank = pool.parts[8.0]["bank"]
    held = set(torch.nonzero(bank["held"]).flatten().tolist())
    assert len(held) == 2                                          # one of the two of each family
    assert set(bank["family"][bank["held"]].tolist()) == set(bank["family"].tolist())
    for split, want in (("train", set(range(len(bank8))) - held), ("held", held)):
        g = PooledGenerator(pool, split=split, p_smooth=1.0)
        g.seed_scalars(1)
        seen = set()
        for k in range(4):
            seen |= set(g.batch(16, torch.Generator().manual_seed(k)).meta["picks"]["bank"][1].tolist())
        assert seen == want


def test_line_spectra_of_the_bank_keep_their_closed_form(tmp_path):
    import numpy as np
    from poleflow.data.label_bank import LabelBank, draw_bank_truths, extract_smooth_label
    beta = 8.0
    truths = draw_bank_truths(2, seed=11, families=("holstein_atom",), beta_choices=(beta,))
    labs = [extract_smooth_label(t, P_max=12) for t in truths]
    P, n = 12, len(truths)
    cols = {k: torch.zeros(n, P) for k in KEYS}
    cols["gamma"] += 1.0
    for row, lab in enumerate(labs):
        for k in cols:
            cols[k][row, :lab.n] = torch.tensor(getattr(lab, k)).float()
    bank = LabelBank(P_max=P, beta=torch.full((n,), beta), n_true=torch.tensor([lab.n for lab in labs]),
                     resid=torch.tensor([lab.resid for lab in labs]).float(),
                     neg_weight=torch.tensor([lab.neg_weight for lab in labs]).float(),
                     family=[t.family for t in truths], params=[t.params for t in truths],
                     ladders=[lab.ladder for lab in labs], meta={}, **cols)
    path = str(tmp_path / "bank.pt")
    bank.save(path)
    torch.save({row: (torch.tensor(t.energies), torch.tensor(t.weights / t.weights.sum()))
                for row, t in enumerate(truths)}, path + ".lines.pt")

    pool = build_pool(bank=path, n_motif=8, n_exact=0, held_fraction=0.0)
    assert pool.meta["bank"]["file"] == "bank.pt" and len(pool.meta["bank"]["sha256"]) == 64
    g = PooledGenerator(pool, p_smooth=1.0, dtau_choices=(0.125,), dtype=torch.float64)
    g.seed_scalars(0)
    b = g.batch(6, torch.Generator().manual_seed(0))
    assert all(f == "lines:holstein_atom" for f in b.family)
    rows = pool.parts[beta]["bank"]["row"][b.meta["picks"]["bank"][1]].tolist()
    assert set(rows) == {0, 1}
    x = b.x.double().numpy()
    for i, row in enumerate(rows):
        t = truths[row]
        assert np.abs(b.G_clean[i].numpy() - t.greens(x) / t.weights.sum()).max() < 1e-12
        assert abs(float((b.A_true[i] * b.quad.weights).sum()) - 1.0) < 1e-6


def test_what_the_pool_does_not_hold_is_refused(pool):
    with pytest.raises(ValueError, match="no labels at beta"):
        PooledGenerator(pool, beta_choices=(4.0,))
    with pytest.raises(ValueError, match="kind 'bank'"):
        PooledGenerator(pool, p_smooth=0.3)
    with pytest.raises(ValueError, match="belong to the pool"):
        PooledGenerator(pool, omega_c=10.0)
    with pytest.raises(ValueError, match="split"):
        PooledGenerator(pool, split="test")
    with pytest.raises(ValueError, match="sum of at most 1"):
        PooledGenerator(pool, p_exact=0.7, p_smooth=0.6)
