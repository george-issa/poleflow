r"""The fit stage of the report: the samples of the flow, brought onto the data.

:func:`fit_samples` takes the data as the fit sees them and a flow, and returns
pole sets that fit, with what was done to get them.  It makes no table, no
interval and no warning: those are :func:`poleflow.posterior.continue_posterior`,
which calls it.

The steps, in order:

1. **Proposals.**  The flow draws ``n_samples`` pole sets given the data.
2. **Redraws.**  Every sample gets its own redraw of the data: a bootstrap of
   the bins when there are bins, a draw from the noise model otherwise.
3. **First fit.**  Each sample is fitted to its redraw by least squares, held
   to its proposal by a tether (``lam``).  A sample that cannot reach the data
   is given up to ``max_births`` more poles.
4. **Narrow features.**  When a tenth of the weight sits on poles at the
   trained minimum width, the fit is repeated with a lower minimum, or with
   those poles as zero-width lines.
5. **Positive fit** (on request).  Each sample once more in the amplitude form
   of :mod:`poleflow.models.amplitude`, which cannot go negative.
6. **Firmer second fit** (where nothing narrow is flagged).  Each sample once
   more from its proposal with a stronger tether.

Everything the stage reads besides the data is in :class:`FitOptions`; it has
no module state of its own.  The values the report uses are documented in
:mod:`poleflow.posterior`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .physics import PoleGreens, SpectralQuadrature
from .physics.poles import PoleSet

__all__ = ["FLOOR_WITHIN", "weight_at_width_floor", "FitOptions", "FitResult", "fit_samples"]

#: A pole counts as sitting at the width floor when its half-width is within this factor of it.
FLOOR_WITHIN = 1.25

_KEYS = ("eps", "gamma", "a", "b")


def weight_at_width_floor(a: torch.Tensor, gamma: torch.Tensor, gamma_min: float,
                          within: float = FLOOR_WITHIN) -> float:
    """Share of spectral weight on poles sitting at the model's minimum width.

    ``a, gamma`` are ``(samples, poles)`` in dimensionless units; the result
    is the median over samples of the weight on poles with
    ``gamma <= within * gamma_min``.  A pole is pinned at the floor only when
    the data want a feature narrower than the model can draw: measured on
    the exactly solvable models it is 0.00 on every lattice spectrum (100
    runs over five settings) and 0.15-0.4 or more on isolated sharp lines --
    the spectra on which a method without a width floor is sharper.
    """
    a = a.double()
    tot = a.sum(-1).clamp_min(1e-300)
    return float(((a * (gamma.double() <= within * gamma_min)).sum(-1) / tot).median())


@dataclass
class FitOptions:
    """What the fit stage is asked to do.  The meaning of every field is that of the argument
    or the constant of the same name in :mod:`poleflow.posterior`."""

    # arguments of continue_posterior
    chi2_target: float = 1.0
    chi2_spread: float | None = None
    accept_sigma: float = 3.0
    lam: float = 10.0
    max_births: int = 2
    floor_factor: float | str = "auto"
    discrete: bool = False
    positive: bool | str = False
    firm: bool | str = "auto"
    #: the samples are resampled by a pole-count model afterwards: no positive and no firmer fit
    resampled: bool = False
    # constants of poleflow.posterior
    floor_trigger: float = 0.1
    floor_lowered_by: float = 4.0
    floor_within: float = FLOOR_WITHIN
    floor_follow: bool = True
    line_fit: bool = True
    peaks_fit_below: float = 0.5
    lines_viable: float = 0.25
    line_rounds: int = 2
    positive_tail: int = 0
    positive_viable: float = 0.5
    positive_iters: int = 40
    positive_penalty: float = 1e-3
    positive_largest_dip: float = 0.01
    firm_tethers: tuple = (100.0,)
    firm_viable: float = 0.5


@dataclass
class FitResult:
    """The samples after the fit stage, in the dimensionless units of the model.

    ``poles``, ``chi2`` and ``n_born`` have one row per proposal; ``accepted`` marks the rows
    that fit the measured data.  ``held`` (with ``held_chi2``) are the samples of the positive
    fit or of the firmer second fit, when one of them was made and is the one to report: the
    accepted rows of ``poles`` are then the samples of the first fit, which the flags and the
    intervals still use.
    """

    poles: PoleSet
    chi2: torch.Tensor
    n_born: torch.Tensor
    accepted: torch.Tensor
    held: PoleSet | None
    held_chi2: torch.Tensor | None
    #: samples reported exactly as the flow drew them
    kept_raw: torch.Tensor
    #: misfit of the proposals before any fit
    chi2_raw: torch.Tensor
    #: what the trained minimum width was divided by (1: not lowered)
    factor: float
    gamma_min_trained: float
    #: samples that fit at the trained minimum width, when the reported ones carry zero-width lines
    wide: PoleSet | None
    floor_diag: dict = field(default_factory=dict)
    line_diag: dict = field(default_factory=dict)
    positive_diag: dict = field(default_factory=dict)
    firm_diag: dict = field(default_factory=dict)

    @property
    def gamma_min_fit(self) -> float:
        return self.gamma_min_trained / self.factor


def fit_samples(flow, G, x, sigma, xf, Gf, sf, W, beta: float, bins, n_samples: int,
                generator: torch.Generator, opt: FitOptions) -> FitResult:
    """Draw ``n_samples`` pole sets from ``flow`` and fit each to the data.

    ``G, x, sigma`` (shapes ``(1, L0)``, ``(L0,)``, ``(1, L0)``) are what the encoder of the
    flow is shown; ``xf, Gf, sf`` and the whitening matrix ``W`` are the slices that are
    fitted, their values, their error bars and the inverse square root of their correlation
    matrix.  ``bins`` (``(n_bins, L)`` or ``None``) are the bins on the fitted slices.  The
    random numbers come from ``generator``, in a fixed order.
    """
    from .models.flow import LoweredFloor, add_pole, refine_samples

    g = generator
    L = xf.numel()
    S = int(n_samples)
    chi2_target, lam, max_births = opt.chi2_target, opt.lam, opt.max_births
    fwd0 = PoleGreens(SpectralQuadrature.for_beta(float(beta), gamma_min=flow.coords.gamma_min))

    def chi2_with(fwd, ps):
        d = (fwd(ps, xf) - Gf) / sf
        d = d @ W.T.to(d.dtype)
        return (d * d).mean(-1)

    z, norm = flow.sample_coords(G, x, beta, sigma=sigma, n_samples=S, generator=g,
                                 inv_sqrt_R=W, x_fit=xf, G_fit=Gf, sigma_fit=sf)
    raw = flow.coords.decode(z, norm=norm, nu_max=flow.nu_max(beta))
    c_raw = chi2_with(fwd0, raw)
    spread = math.sqrt(2.0 / L) if opt.chi2_spread is None else float(opt.chi2_spread)
    band_edge = chi2_target * (1.0 + opt.accept_sigma * spread)
    # each sample's own redraw of the data: a bootstrap of the bins when there are bins,
    # a draw from the noise model otherwise
    if bins is not None:
        idx = torch.randint(bins.shape[0], (S, bins.shape[0]), generator=g)
        target = bins[idx].mean(1)
    else:
        xi = torch.randn(S, L, generator=g)
        target = Gf + sf * (xi @ torch.linalg.inv(W).T)
    # a raw sample that already fits the measured data is a posterior draw as it stands
    fits_raw = c_raw <= chi2_target * (1.0 + 2.0 * spread)

    def fit(model, z_start, lines=None, tether=None):
        """The fit in the coordinates of ``model``: the flow, or a LoweredFloor on it.
        With ``lines`` (samples, poles), those poles are fitted as zero-width lines, in float64."""
        fwd = fwd0 if model is flow else PoleGreens(
            SpectralQuadrature.for_beta(float(beta), gamma_min=model.coords.gamma_min))
        nrm, sig = norm, sf.expand(S, -1)
        lam_ = lam if tether is None else float(tether)
        if lines is not None:
            z_start, nrm, lines = z_start.double(), norm.double(), lines.clone()
        ps, _, u = refine_samples(model, z_start, nrm, beta, xf, target, sig, W, lam_,
                                  anneal_from=1e-2, return_coords=True, lines=lines)
        if lines is None:
            ps = PoleSet(*(torch.where(fits_raw.unsqueeze(-1), getattr(raw, k).to(getattr(ps, k).dtype),
                                       getattr(ps, k)) for k in _KEYS))
        c2 = chi2_with(fwd, ps)
        # births: a sample that cannot reach the data gets one more pole, borrowed from a
        # sample that fits, and a second fit from where the first one ended
        zc = torch.cat([u, z_start[..., 4:5]], -1)
        n_born = torch.zeros(S, dtype=torch.long)
        for _ in range(int(max_births)):
            bad = c2 > band_edge
            if not bool(bad.any()) or bool(bad.all()) and S < 2:
                break
            good = ~bad
            pool = PoleSet(*(getattr(ps, k)[good if bool(good.any()) else slice(None)]
                             for k in _KEYS))
            if lines is None:
                z_new, born = add_pole(model, zc, pool, generator=g)
                ln_new = None
            else:
                z_new, born, ln_new = add_pole(model, zc, pool, generator=g, lines=lines)
            did = born & bad
            if not bool(did.any()):
                break
            ps2, _, u2 = refine_samples(model, z_new[did], nrm[did], beta, xf, target[did], sig[did], W, lam_,
                                        lm_iters=60, return_coords=True,
                                        lines=None if ln_new is None else ln_new[did])
            c_new = chi2_with(fwd, ps2)
            better = c_new < c2[did]
            rows = torch.nonzero(did).flatten()[better]
            for k in _KEYS:
                getattr(ps, k)[rows] = getattr(ps2, k)[better].to(getattr(ps, k).dtype)
            zc[rows] = torch.cat([u2, z_new[did][..., 4:5]], -1)[better]
            c2[rows] = c_new[better]
            n_born[rows] += 1
            if ln_new is not None:
                lines[rows] = ln_new[rows]
        if lines is None:
            return ps, c2, n_born
        # a pole the fit has narrowed below the trained floor is tried as a line as well; the
        # change is kept for a sample when it then fits the data, or fits them better than before
        for _ in range(int(opt.line_rounds)):
            more = (ps.gamma > 0) & (ps.gamma <= opt.floor_within * gmin_trained) & (ps.a != 0)
            did = more.any(-1)
            if not bool(did.any()):
                break
            ln_new = lines | more
            ps2, _, u2 = refine_samples(model, zc[did], nrm[did], beta, xf, target[did], sig[did], W, lam_,
                                        lm_iters=60, return_coords=True, lines=ln_new[did])
            c_new = chi2_with(fwd, ps2)
            better = (c_new <= band_edge) | (c_new < c2[did])
            rows = torch.nonzero(did).flatten()[better]
            if rows.numel() == 0:
                break
            for k in _KEYS:
                getattr(ps, k)[rows] = getattr(ps2, k)[better]
            zc[rows, :, :4] = u2[better]
            c2[rows] = c_new[better]
            lines[rows] = ln_new[rows]

        def settled(p, c):
            """Fits the data, with no pole left that is narrower than the trained floor yet not a line."""
            return (c <= band_edge) & ~((p.gamma > 0) & (p.gamma <= opt.floor_within * gmin_trained)
                                        & (p.a != 0)).any(-1)
        good = settled(ps, c2)
        info = {"fraction": float(good.float().mean()), "restarted": torch.zeros(S, dtype=torch.bool)}
        # a sample the fit left elsewhere starts again from one that settled (its poles and which
        # of them are lines) and is fitted to its own redraw of the data
        bad = ~good
        if info["fraction"] >= opt.lines_viable and bool(bad.any()):
            src = torch.nonzero(good).flatten()
            src = src[torch.randint(src.numel(), (int(bad.sum()),), generator=g)]
            ps2, _, u2 = refine_samples(model, zc[src], nrm[bad], beta, xf, target[bad], sig[bad], W, lam_,
                                        lm_iters=60, return_coords=True, lines=lines[src])
            c_new = chi2_with(fwd, ps2)
            took = settled(ps2, c_new)
            rows = torch.nonzero(bad).flatten()[took]
            for k in _KEYS:
                getattr(ps, k)[rows] = getattr(ps2, k)[took]
            c2[rows] = c_new[took]
            n_born[rows] = n_born[src][took]
            info["restarted"][rows] = True
            good = settled(ps, c2)
        info["settled"] = good
        return ps, c2, n_born, info

    def floor_share(ps, c2, gamma_min):
        ok = c2 <= band_edge
        ok = ok if bool(ok.any()) else torch.ones_like(ok)
        return weight_at_width_floor(ps.a[ok], ps.gamma[ok], gamma_min), float(ok.float().mean())

    # ---- the first fit, and what follows when narrow features are flagged
    floor_factor = opt.floor_factor
    auto = isinstance(floor_factor, str)
    if auto and floor_factor != "auto":
        raise ValueError(f"floor_factor={floor_factor!r}; expected a number >= 1 or 'auto'")
    gmin_trained = flow.coords.gamma_min
    factor, floor_diag, line_diag, wide, usable = 1.0, {}, {}, None, None
    kept_raw = fits_raw.clone()                     # samples reported exactly as the flow drew them
    flagged = False
    if auto or float(floor_factor) == 1.0:
        ps, c2, n_born = fit(flow, z)
        share, frac_trained = floor_share(ps, c2, gmin_trained)
        frac_peaks = float((c2 <= band_edge).float().mean())    # 0 when no sample fits at this floor
        if auto and share >= opt.floor_trigger:
            flagged, factor = True, opt.floor_lowered_by
            floor_diag = {"weight_at_trained_width_floor": share,
                          "accepted_fraction_trained_floor": frac_trained,
                          "chi2_median_trained_floor": float(c2.median())}
    else:
        factor = float(floor_factor)
    if factor != 1.0:
        low = LoweredFloor(flow, factor)
        z_low = low.recode(z, follow_within=opt.floor_within if opt.floor_follow else None)
        if flagged and opt.line_fit and (opt.discrete or frac_peaks < opt.peaks_fit_below):
            # the samples put weight on poles at the model's minimum width, and either the user
            # states that the spectrum is a set of lines or peaks of that width do not reach the
            # data.  A Lorentzian of any width has tails, and at small error bars a sharp line
            # cannot be fitted with one: fit the same proposals, against the same redraws, with
            # the poles the flow pinned at its floor as zero-width lines (the other poles may
            # narrow to the lowered floor)
            ok1 = c2 <= band_edge
            wide = PoleSet(*(getattr(ps, k)[ok1].double() for k in _KEYS))
            pinned = (raw.gamma <= opt.floor_within * gmin_trained) & (raw.a != 0)
            ps_l, c2_l, born_l, info = fit(low, z_low, lines=pinned)
            ok_l = info["settled"]
            line_diag = {"accepted_fraction_as_lines": info["fraction"],
                         "samples_restarted": int((info["restarted"] & ok_l).sum()),
                         "samples_fitting_at_trained_floor": int(ok1.sum())}
            kept_raw = kept_raw & ~ok_l
            if info["fraction"] >= opt.lines_viable:
                ps, c2, n_born, usable = ps_l, c2_l, born_l, ok_l
            else:                           # lines do not reach the data: the lowered floor, as before,
                ps, c2, n_born = fit(low, z_low)        # and the line fit for the samples it settled
                line_diag["accepted_fraction_lowered_floor"] = float((c2 <= band_edge).float().mean())
                pick = ok_l.unsqueeze(-1)
                ps = PoleSet(*(torch.where(pick, getattr(ps_l, k), getattr(ps, k).double())
                               for k in _KEYS))
                c2 = torch.where(ok_l, c2_l, c2.to(c2_l.dtype))
                n_born = torch.where(ok_l, born_l, n_born)
                line_diag["samples_mixed"] = bool(ok_l.any())
        else:
            ps, c2, n_born = fit(low, z_low)
    gmin_fit = gmin_trained / factor
    acc = (c2 <= band_edge) if usable is None else usable
    held, held_c2, pos_diag = None, None, {}
    # the flag of the report for narrow features: a tenth of the weight on poles no wider than
    # the trained floor
    narrow_flag = bool(acc.any()) and (
        factor != 1.0 or floor_diag.get("weight_at_trained_width_floor", 0.0) >= opt.floor_trigger
        or weight_at_width_floor(ps.a[acc], ps.gamma[acc], gmin_trained) >= opt.floor_trigger)

    # ---- the positive fit
    wanted = opt.positive
    if isinstance(wanted, str):
        if wanted != "auto":
            raise ValueError(f"positive={wanted!r}; expected True, False or 'auto'")
        # where the data favour narrow features (the flag of the report: a tenth of the weight
        # on poles no wider than the trained floor), and nowhere else
        wanted = narrow_flag
        pos_diag["positive_auto"] = bool(wanted)
    if wanted and bool(acc.any()) and not opt.resampled:
        from .models.amplitude import PositiveForm
        from .models.flow import negative_weight

        base = flow if factor == 1.0 else low
        fwd_fit = fwd0 if factor == 1.0 else PoleGreens(
            SpectralQuadrature.for_beta(float(beta), gamma_min=gmin_fit))
        rows = torch.nonzero(acc).flatten()
        n_rows = rows.numel()
        fitted = PoleSet(*(getattr(ps, k)[rows].double() for k in _KEYS))
        share = lambda p: negative_weight(p) / p.a.sum(-1)
        narrow = lambda p: ((p.gamma > 0) & (p.gamma <= opt.floor_within * gmin_trained) & (p.a != 0)).any(-1)
        # 1. the samples with dips larger than the tolerance, once more as they are with it
        start = PoleSet(*(getattr(fitted, k).clone() for k in _KEYS))
        todo = torch.nonzero(share(fitted) > opt.positive_penalty).flatten()
        if todo.numel():
            part = fitted[todo]
            is_ln = (part.gamma == 0) & (part.a != 0)
            z_fit = base.coords.encode({k: getattr(part, k) for k in _KEYS}).double()
            ps_t, _ = refine_samples(base, z_fit, norm[rows][todo].double(), beta, xf, target[rows][todo],
                                     sf.expand(todo.numel(), -1), W, lam, lm_iters=int(opt.positive_iters),
                                     lines=is_ln if bool(is_ln.any()) else None,
                                     negative_tolerance=float(opt.positive_penalty))
            for k in _KEYS:
                getattr(start, k)[todo] = getattr(ps_t, k)
        c_s, dips = chi2_with(fwd_fit, start), share(start)
        # 2. each sample in the amplitude form, from the positive spectrum nearest to it on its
        #    own poles, fitted to its own redraw of the data
        form = PositiveForm(base, tail=opt.positive_tail)
        z_pos, ln = form.start(start)
        ps_p, _ = refine_samples(form, z_pos, norm[rows].double(), beta, xf, target[rows],
                                 sf.expand(n_rows, -1), W, lam, lm_iters=int(opt.positive_iters),
                                 lines=ln if bool(ln.any()) else None)
        c_p = chi2_with(fwd_fit, ps_p)
        ok = c_p <= band_edge
        if usable is not None:                  # as in the first fit: no pole left narrower than the trained floor
            ok = ok & ~narrow(ps_p)
        exact = ok.clone()
        chi2_q = [float(v) / chi2_target for v in torch.quantile(
            c_p.double(), torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))]
        # 3. a sample the amplitude form does not bring onto the data is reported from the fit
        #    before it, where that fits and its dips are small
        back = ~ok & (c_s <= band_edge) & (dips <= opt.positive_largest_dip)
        if usable is not None:
            back = back & ~narrow(start)
        for k in _KEYS:
            getattr(ps_p, k)[back] = getattr(start, k)[back]
        c_p = torch.where(back, c_s.to(c_p.dtype), c_p)
        ok = ok | back
        pos_diag.update(positive_fit=False, positive_accepted=float(ok.float().mean()),
                        positive_exact=float(exact.float().mean()), positive_tail=int(opt.positive_tail),
                        positive_chi2_over_target=chi2_q)
        if pos_diag["positive_accepted"] >= opt.positive_viable:
            pos_diag["positive_fit"] = True
            # the samples of the first fit stay what the flags, the warnings and the intervals
            # are made from; these are the samples of the curve, the means and the report
            held = PoleSet(*(getattr(ps_p, k)[ok].double() for k in _KEYS))
            held_c2 = c_p[ok]

    # ---- a second, firmer fit: the samples held closer to their proposals (TRAINING.md (li), (liii))
    firm_diag = {}
    want_firm = opt.firm
    if isinstance(want_firm, str):
        if want_firm != "auto":
            raise ValueError(f"firm={want_firm!r}; expected True, False or 'auto'")
        want_firm = not narrow_flag
    tethers = sorted(float(v) for v in opt.firm_tethers if float(v) > lam)
    # not when the positive fit is asked for: where that fit did not take, the firmer one was worse
    if (want_firm and not wanted and held is None and factor == 1.0 and usable is None
            and not opt.resampled and bool(acc.any()) and tethers):
        ps_f = PoleSet(*(getattr(ps, k).clone() for k in _KEYS))
        c_f, level = c2.clone(), torch.full((S,), float(lam))
        for t in tethers:                           # a firmer fit that reaches the data replaces a looser one
            p_t, c_t, _ = fit(flow, z, tether=t)
            took = (c_t <= band_edge) & acc
            for k in _KEYS:
                getattr(ps_f, k)[took] = getattr(p_t, k)[took].to(getattr(ps_f, k).dtype)
            c_f[took] = c_t[took].to(c_f.dtype)
            level[took] = t
        share = float((level[acc] > lam).float().mean())
        firm_diag.update(firm_fit=False, firm_share=share, firm_tethers=tethers,
                         firm_tether_median=float(level[acc].median()))
        if share >= opt.firm_viable:
            firm_diag["firm_fit"] = True
            held = PoleSet(*(getattr(ps_f, k)[acc].double() for k in _KEYS))
            held_c2 = c_f[acc]
    return FitResult(poles=ps, chi2=c2, n_born=n_born, accepted=acc, held=held, held_chi2=held_c2,
                     kept_raw=kept_raw, chi2_raw=c_raw, factor=factor, gamma_min_trained=gmin_trained,
                     wide=wide, floor_diag=floor_diag, line_diag=line_diag, positive_diag=pos_diag,
                     firm_diag=firm_diag)
