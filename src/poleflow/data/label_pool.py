r"""A pool of training labels built once, and batches made from it on the training device.

A training batch is made in two stages.  The first chooses the true pole sets:
a motif draw with its positivity certificate, an exactly diagonalised model,
or an entry of the label bank.  It is a Python loop over the samples, it takes
four fifths of the time of a batch, and it depends neither on the model that is
trained nor on the time grid or the noise.  The second turns the pole sets into
data: the spectrum on the quadrature nodes, :math:`G(\tau)` and two noise
draws.  It is tensor code over the whole batch.

The pool holds the output of the first stage for every :math:`\beta` of the
grid, so a training step only indexes it and runs the second stage on the
device.  Every run that reads the same pool trains on the same truths.

What a pool holds, per :math:`\beta`
-----------------------------------
``motif``, ``exact``
    Labels drawn by :meth:`PolePriorGenerator.sample_poles` and
    :func:`~poleflow.data.exact_models.sample_exact_poles`, dimensionless and
    padded as in a batch of the generator.  ``motif_held`` and ``exact_held``
    are further draws from streams of their own, never used for training.
``bank``
    The entries of the label bank at this :math:`\beta`: the label, the exact
    spectrum on the quadrature nodes, and for an exact line spectrum its
    lines, whose :math:`G(\tau)` is a closed form.  ``held`` marks the entries
    kept out of training, a fixed share of every family.

The streams are seeded per :math:`\beta`, kind and chunk, so a pool does not
depend on the number of processes that built it.
"""

from __future__ import annotations

import hashlib
import math
import os

import torch

from ..physics.forward import PoleGreens
from ..physics.kernel import fermi_kernel
from ..physics.poles import PoleSet
from .pole_prior import MOTIFS, PolePriorGenerator

__all__ = ["LabelPool", "PooledGenerator", "build_pool", "file_sha256"]

POOL_VERSION = 1
KEYS = ("eps", "gamma", "a", "b")
SPLITS = ("train", "held")

#: The settings of the label stage, as arguments of :class:`PolePriorGenerator`.  A pool is
#: read with the settings it was built with: they fix what a label is.
LABEL_SETTINGS = {
    "omega_c": 20.0,
    "gamma_min": 0.1 * math.pi,
    "P_max": 12,
    "dip_tol": 5e-3,
    "motifs": MOTIFS,
    "residue_mode": "dispersive",
    "rho_range": None,
    "quad_nodes_per_width": 3.5,
    "quad_tail_nodes": 32,
}


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stream_seed(seed: int, kind: str, beta: float, chunk: int) -> int:
    """The seed of one chunk of labels: a function of what the chunk is, not of who draws it."""
    h = hashlib.sha256(f"{int(seed)}|{kind}|{float(beta):.9g}|{int(chunk)}".encode()).digest()
    return int.from_bytes(h[:8], "little") >> 1


def _empty(n: int, P: int) -> dict:
    out = {k: torch.zeros(n, P) for k in KEYS}
    out["gamma"] += 1.0                              # inert padding widths, as in a batch
    out["n_true"] = torch.zeros(n, dtype=torch.long)
    return out


def draw_labels(job) -> dict:
    """``n`` labels of one kind at one beta, from the stream of their chunk."""
    kind, beta, n, seed, settings, families = job
    torch.set_num_threads(1)
    gen = PolePriorGenerator(**settings)
    gen.seed_scalars(seed)
    P = gen.P_max
    out = _empty(n, P)
    exact = kind.startswith("exact")
    if exact:
        from .exact_models import sample_exact_poles
        out["family"] = torch.zeros(n, dtype=torch.long)
    for i in range(n):
        if exact:
            e, g, a, b, fam = sample_exact_poles(beta, gen._cpu_rng, P_max=P, gamma_min=gen.gamma_min,
                                                 omega_c=gen.omega_c, families=families)
            out["family"][i] = families.index(fam)
        else:
            e, g, a, b = gen.sample_poles(beta)
        m = len(e)
        out["n_true"][i] = m
        out["eps"][i, :m] = torch.tensor(e) * beta   # dimensionless, the expressions of a batch
        out["gamma"][i, :m] = torch.tensor(g) * beta
        out["a"][i, :m] = torch.tensor(a)
        out["b"][i, :m] = torch.tensor(b)
    return out


def _bank_part(gen: PolePriorGenerator, beta: float, families: list[str], held_fraction: float,
               seed: int) -> dict:
    """The bank's entries at one beta: labels, exact node spectra, lines and the held-out mark."""
    bk = gen.smooth_bank
    rows = gen._bank_rows(beta).tolist()
    quad = gen.quadrature(beta)
    n = len(rows)
    out = _empty(n, gen.P_max)
    for r, j in enumerate(rows):
        m = int(bk.n_true[j])
        out["n_true"][r] = m
        out["eps"][r, :m] = bk.eps[j, :m] * beta
        out["gamma"][r, :m] = bk.gamma[j, :m] * beta
        out["a"][r, :m] = bk.a[j, :m]
        out["b"][r, :m] = bk.b[j, :m]
    out["A"] = torch.stack([gen._smooth_A_nodes(j, beta, quad) for j in rows]).float()
    gen._smooth_A.clear()
    out["row"] = torch.tensor(rows, dtype=torch.long)
    out["family"] = torch.tensor([families.index(bk.family[j]) for j in rows], dtype=torch.long)

    with_lines = [r for r, j in enumerate(rows) if j in gen._bank_lines]
    out["line_of"] = torch.full((n,), -1, dtype=torch.long)
    width = max([len(gen._bank_lines[rows[r]][0]) for r in with_lines], default=0)
    out["line_e"] = torch.zeros(len(with_lines), width, dtype=torch.float64)
    out["line_w"] = torch.zeros(len(with_lines), width, dtype=torch.float64)
    out["line_n"] = torch.zeros(len(with_lines), dtype=torch.long)
    for k, r in enumerate(with_lines):
        e, w = gen._bank_lines[rows[r]]
        out["line_of"][r] = k
        out["line_n"][k] = len(e)
        out["line_e"][k, :len(e)] = e.double()
        out["line_w"][k, :len(e)] = w.double()

    held = torch.zeros(n, dtype=torch.bool)
    g = torch.Generator().manual_seed(stream_seed(seed, "bank-held", beta, 0))
    for f in sorted(set(out["family"].tolist())):
        idx = torch.nonzero(out["family"] == f).flatten()
        k = min(max(int(round(held_fraction * idx.numel())), 1), idx.numel() - 1) if held_fraction > 0 else 0
        held[idx[torch.randperm(idx.numel(), generator=g)[:k]]] = True
    out["held"] = held
    return out


def build_pool(bank=None, n_motif: int = 4096, n_exact: int = 1024, betas=None,
               held_fraction: float = 0.05, seed: int = 1, workers: int = 0, chunk: int = 4096,
               settings: dict | None = None, exact_families=None, provenance: dict | None = None,
               progress=None) -> "LabelPool":
    """Draw the labels of a pool.

    ``n_motif`` and ``n_exact`` are per beta; ``held_fraction`` of as many again are drawn as
    held-out labels, and the same share of every family of the bank is marked held out.
    ``bank`` is the path of a label bank (with its ``.nodes.pt`` and ``.lines.pt``), a
    :class:`~poleflow.data.label_bank.LabelBank`, or None.
    ``betas`` defaults to the bank's.  ``workers`` processes draw the chunks; the result does
    not depend on their number.
    """
    from .exact_models import EXACT_DISCRETE
    settings = {**LABEL_SETTINGS, **(settings or {})}
    settings["motifs"] = tuple(settings["motifs"])
    families = tuple(exact_families or EXACT_DISCRETE)
    if not 0.0 <= held_fraction < 1.0:
        raise ValueError(f"held_fraction={held_fraction} outside [0, 1)")
    gen = bank_families = None
    if bank is not None:
        on_disk = isinstance(bank, (str, os.PathLike))
        gen = PolePriorGenerator(**settings, smooth_bank=str(bank) if on_disk else bank, p_smooth=1.0)
        bank_families = sorted(set(gen.smooth_bank.family))
        if betas is None:
            betas = sorted({round(float(b), 6) for b in gen.smooth_bank.beta})
    if betas is None:
        raise ValueError("give betas, or a bank to take them from")
    betas = [float(b) for b in betas]

    jobs, where = [], []
    for beta in betas:
        for kind, n in (("motif", n_motif), ("exact", n_exact)):
            for name, total in ((kind, n), (kind + "_held", int(math.ceil(held_fraction * n)))):
                for c, start in enumerate(range(0, total, chunk)):
                    jobs.append((name, beta, min(chunk, total - start), stream_seed(seed, name, beta, c),
                                 settings, families))
                    where.append((beta, name))
    if workers > 1:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            results = []
            for i, r in enumerate(ex.map(draw_labels, jobs)):
                results.append(r)
                if progress is not None:
                    progress(i + 1, len(jobs))
    else:
        results = []
        for i, job in enumerate(jobs):
            results.append(draw_labels(job))
            if progress is not None:
                progress(i + 1, len(jobs))

    parts = {}
    P = int(settings["P_max"])
    for beta in betas:
        part = {}
        for name in ("motif", "motif_held", "exact", "exact_held"):
            got = [r for r, w in zip(results, where) if w == (beta, name)]
            part[name] = ({k: torch.cat([r[k] for r in got]) for k in got[0]} if got
                          else {**_empty(0, P), **({"family": torch.zeros(0, dtype=torch.long)}
                                                   if name.startswith("exact") else {})})
        if gen is not None:
            part["bank"] = _bank_part(gen, beta, bank_families, held_fraction, seed)
        parts[round(beta, 6)] = part

    meta = {"seed": int(seed), "settings": settings, "betas": betas, "n_motif": int(n_motif),
            "n_exact": int(n_exact), "held_fraction": float(held_fraction), "chunk": int(chunk),
            "exact_families": list(families), "bank_families": bank_families, "bank": None,
            **(provenance or {})}
    if gen is not None:
        meta["bank"] = {"file": os.path.basename(str(bank)) if on_disk else None,
                        "sha256": file_sha256(bank) if on_disk else None,
                        "entries": len(gen.smooth_bank), "meta": dict(gen.smooth_bank.meta)}
    return LabelPool(parts, meta)


class LabelPool:
    """The labels of a pool, per beta, and their copies on a device."""

    def __init__(self, parts: dict, meta: dict) -> None:
        self.parts = parts
        self.meta = meta
        self._on: dict[tuple, dict] = {}

    @property
    def betas(self) -> tuple[float, ...]:
        return tuple(sorted(self.parts))

    def counts(self) -> dict:
        """Labels per kind and split, summed over beta."""
        out = {}
        for part in self.parts.values():
            for name in ("motif", "motif_held", "exact", "exact_held"):
                out[name] = out.get(name, 0) + int(part[name]["n_true"].numel())
            if "bank" in part:
                held = int(part["bank"]["held"].sum())
                out["bank"] = out.get("bank", 0) + int(part["bank"]["held"].numel()) - held
                out["bank_held"] = out.get("bank_held", 0) + held
        return out

    def save(self, path) -> None:
        torch.save({"version": POOL_VERSION, "meta": self.meta, "parts": self.parts}, path)

    @classmethod
    def load(cls, path) -> "LabelPool":
        d = torch.load(path, weights_only=False)
        if d.get("version") != POOL_VERSION:
            raise ValueError(f"pool version mismatch in {path}")
        return cls(d["parts"], d["meta"])

    def part(self, beta: float, device=None, dtype: torch.dtype = torch.float32) -> dict:
        """One beta's labels with the float tensors on ``device``; index tensors stay on the CPU."""
        key = (round(float(beta), 6), str(device), dtype)
        got = self._on.get(key)
        if got is None:
            if key[0] not in self.parts:
                raise ValueError(f"the pool has no labels at beta={beta:g} (it has {list(self.betas)})")
            got = {name: {k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v
                          for k, v in d.items()}
                   for name, d in self.parts[key[0]].items()}
            self._on[key] = got
        return got


class PooledGenerator(PolePriorGenerator):
    """Training batches from a :class:`LabelPool`: the labels are indexed, the data are computed.

    The interface is that of :class:`PolePriorGenerator`.  ``split`` is ``"train"`` or
    ``"held"``.  The shares ``p_smooth`` and ``p_exact`` and the grids of the batch are
    arguments; what a label is comes from the pool.
    """

    def __init__(self, pool, split: str = "train", p_smooth: float = 0.0, p_exact: float = 0.0,
                 beta_choices=None, device=None, dtype: torch.dtype = torch.float32, **batch_settings) -> None:
        if not isinstance(pool, LabelPool):
            pool = LabelPool.load(pool)
        if split not in SPLITS:
            raise ValueError(f"split={split!r}: one of {SPLITS}")
        clash = set(batch_settings) & (set(LABEL_SETTINGS) | {"smooth_bank", "exact_families"})
        if clash:
            raise ValueError(f"{sorted(clash)} belong to the pool, not to the batches drawn from it")
        betas = tuple(float(b) for b in (beta_choices or pool.betas))
        missing = [b for b in betas if round(b, 6) not in pool.parts]
        if missing:
            raise ValueError(f"the pool has no labels at beta in {missing} (it has {list(pool.betas)})")
        batch_settings.setdefault("cache_limit", len(betas))
        super().__init__(**pool.meta["settings"], beta_choices=betas, device=device, dtype=dtype,
                         **batch_settings)
        if not (0.0 <= p_smooth <= 1.0 and 0.0 <= p_exact <= 1.0 and p_smooth + p_exact <= 1.0):
            raise ValueError(f"p_exact={p_exact}, p_smooth={p_smooth}: need both in [0, 1] "
                             "with a sum of at most 1")
        self.pool, self.split = pool, split
        self.p_smooth, self.p_exact = float(p_smooth), float(p_exact)
        self.exact_families = tuple(pool.meta["exact_families"])
        # the rows of each kind this split draws from, per beta
        self._rows: dict[float, dict] = {}
        for b in betas:
            part = pool.parts[round(b, 6)]
            rows = {}
            for kind in ("motif", "exact"):
                rows[kind] = int(part[kind if split == "train" else kind + "_held"]["n_true"].numel())
            if "bank" in part:
                held = part["bank"]["held"]
                rows["bank"] = torch.nonzero(held if split == "held" else ~held).flatten()
            need = {"motif": 1.0 - self.p_smooth - self.p_exact, "bank": self.p_smooth, "exact": self.p_exact}
            for kind, share in need.items():
                n = rows.get(kind, 0)
                if share > 1e-12 and (n.numel() if torch.is_tensor(n) else n) == 0:
                    raise ValueError(f"the pool has no {split} labels of kind {kind!r} at beta={b:g}")
            self._rows[round(b, 6)] = rows

    def _draw(self, beta: float, batch_size: int):
        """The labels of one batch at ``beta``: which kind each is, and which entry of the pool."""
        key = round(float(beta), 6)
        part, rows = self.pool.part(beta, self.device, self.dtype), self._rows[key]
        B, P, dev = int(batch_size), self.P_max, self.device

        r = torch.rand(B, generator=self._cpu_rng)
        kind = torch.zeros(B, dtype=torch.long)      # 0 motif, 1 bank, 2 exact
        if self.p_smooth > 0.0:
            kind[r < self.p_smooth] = 1
        if self.p_exact > 0.0:
            kind[r >= 1.0 - self.p_exact] = 2

        lab = {k: torch.zeros(B, P, dtype=self.dtype, device=dev) for k in KEYS}
        n_true = torch.zeros(B, dtype=torch.long)
        family = ["pole_mixture"] * B
        picks = {}
        for code, name in enumerate(("motif", "bank", "exact")):
            pos = torch.nonzero(kind == code).flatten()
            if pos.numel() == 0:
                continue
            src = part[name if name == "bank" or self.split == "train" else name + "_held"]
            if name == "bank":
                pick = rows["bank"][torch.randint(rows["bank"].numel(), (pos.numel(),), generator=self._cpu_rng)]
                names = self.pool.meta["bank_families"]
                line = (src["line_of"][pick] >= 0).tolist()
                for i, f, ln in zip(pos.tolist(), src["family"][pick].tolist(), line):
                    family[i] = f"{'lines' if ln else 'smooth'}:{names[f]}"
            else:
                pick = torch.randint(rows[name], (pos.numel(),), generator=self._cpu_rng)
                if name == "exact":
                    for i, f in zip(pos.tolist(), src["family"][pick].tolist()):
                        family[i] = f"exact:{self.exact_families[f]}"
            pos_d, pick_d = pos.to(device=dev), pick.to(device=dev)
            for k in KEYS:
                lab[k][pos_d] = src[k][pick_d]
            n_true[pos] = src["n_true"][pick]
            picks[name] = (pos, pick, pos_d, pick_d)
        lab["n_true"] = n_true
        return lab, family, picks, part

    def label_sample(self, n_per_beta: int = 8192, seed: int = 10_000) -> list[dict]:
        """``n_per_beta`` labels at every beta of the grid, in the shares of a batch.

        The standardisation of the token coordinates is fitted on this sample.  It follows
        from the pool, the shares and the grid alone, not from the seed of a run or the size
        of a model, so models trained from one pool with one recipe share their coordinates
        and their losses can be set beside one another.
        """
        out = []
        with self.fixed_scalars(seed):
            for beta in self.beta_choices:
                lab = self._draw(beta, n_per_beta)[0]
                out.append({k: v.cpu() for k, v in lab.items()})
        return out

    def batch(self, batch_size: int, rng: torch.Generator):
        beta, x, quad = self._grid()
        dev = self.device
        lab, family, picks, part = self._draw(beta, batch_size)

        A_true = PoleSet(eps=lab["eps"], gamma=lab["gamma"], a=lab["a"], b=lab["b"]).spectral(quad.nodes)
        if "bank" in picks:                          # the exact spectra of the bank's truths
            pos, pick, pos_d, pick_d = picks["bank"]
            A_true[pos_d] = part["bank"]["A"][pick_d]
        K = PoleGreens(quad).kernel_matrix(x)
        G_clean = (A_true * quad.weights.to(A_true.dtype)) @ K
        if "bank" in picks:                          # exact line spectra: closed form
            bank = part["bank"]
            of = bank["line_of"][pick]
            sel = of >= 0
            if bool(sel.any()):
                k = of[sel]
                width = int(bank["line_n"][k].max())
                k_d = k.to(device=dev)
                e, w = bank["line_e"][k_d, :width], bank["line_w"][k_d, :width]
                G_clean[pos[sel].to(device=dev)] = (w.unsqueeze(-1) * fermi_kernel(
                    x.reshape(1, 1, -1).to(G_clean.dtype), (beta * e).unsqueeze(-1))).sum(1)

        return self._finish(G_clean, A_true, x, beta, quad, lab, family, rng,
                            n_smooth=int(picks["bank"][0].numel()) if "bank" in picks else 0,
                            split=self.split,
                            picks={name: (p[0], p[1]) for name, p in picks.items()})
