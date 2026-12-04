r"""The posterior, as the tool reports it: one band, its evidence, its warnings.

What a user gets from :func:`continue_posterior`
------------------------------------------------
1. **Samples that fit the data.**  Flow samples are refined against the exact
   likelihood by least squares, each against its own redraw of the noise
   (a bootstrap of the bins when bins are given, the noise model otherwise);
   a raw sample that already fits the measured data within noise is kept as
   drawn; a refined sample whose misfit is implausible for a posterior draw
   is rejected.  The band is the spread of what remains.
2. **A statement of the prior.**  The band is the posterior *under the
   training prior of the checkpoint*, and says so.  It is not a property of
   the data alone -- no continuation is.
3. **How much of the answer the prior supplied.**  For each frequency window
   the report sets the posterior interval of the spectral weight next to the
   **prior-free bracket**: the smallest and largest weight any non-negative,
   normalised spectrum can put in that window while every whitened residual
   stays within :func:`box_half_width` standard deviations (3.5 to 4.2: the
   true spectrum satisfies it with probability 0.99).  That bracket uses the
   kernel, the data and the error bars, and nothing learned.  The ratio of
   the two widths (the *share*) is how much of the bracket the posterior
   still spans; one minus it is the localisation the prior supplied.  It is
   reported as a number, not as a warning: measured on in-prior truths the
   posterior is correct at shares of 0.1-0.2, because hard-edged window
   weights are something the kernel never determines well.
4. **Narrow lines, flagged.**  Every pole has a width of at least the
   trained floor.  When a tenth or more of the weight sits at it, the fit is
   repeated with the floor lowered, and the window intervals span both
   readings of those poles -- as fitted, and as sharp lines -- because the
   data do not fix the shape of a line that narrow.
5. **Warnings**, each tied to something measured on this dataset: too few
   samples survive the accept step, the samples sit at the model's pole-slot
   cap, the inputs fall outside the range the checkpoint was trained on.

Measured limits (TRAINING.md (xxii), (xxiii)).  On draws of the prior and
on exact lattice spectra the window intervals hold the truth at their stated
rate.  On exactly diagonalised line spectra they hold it at 0.54 / 0.92 (for
0.50 / 0.90) where narrow lines are flagged and at 0.29 / 0.64 where the
lines are too dense to be flagged; for a spectrum that may be discrete the
prior-free bracket is the statement to use -- it held in every window.

None of this makes the answer right when the truth lies outside the prior.
It makes visible *where* the answer rests on the prior, which is the part a
physicist has to judge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .physics import PoleGreens, SpectralQuadrature
from .physics.poles import PoleSet, line_density

__all__ = ["PosteriorReport", "continue_posterior", "prior_free_bounds", "BOX_SIGMA", "BOX_CONFIDENCE",
           "box_half_width",
           "DEFAULT_WINDOWS", "BAND_TARGETS", "band_levels", "fit_band_table",
           "weight_at_width_floor", "FLOOR_TRIGGER", "FLOOR_FACTOR", "FLOOR_WITHIN", "FLOOR_FOLLOW",
           "central_interval", "continue_measured", "DISCRETE_DRAWS", "BOUNDS_TIME_LIMIT",
           "LINE_FIT", "LINES_VIABLE", "LINE_ROUNDS", "PEAKS_FIT_BELOW"]


#: A pole counts as sitting at the width floor when its half-width is within this factor of it.
FLOOR_WITHIN = 1.25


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

#: Coverages the reported bands are stated at.
BAND_TARGETS = (0.5, 0.68, 0.9, 0.95)

#: Share of weight at the width floor (:func:`weight_at_width_floor`) from which the report
#: says the data favour narrower lines, and ``floor_factor="auto"`` lowers the fit's floor.
FLOOR_TRIGGER = 0.1
#: What ``floor_factor="auto"`` divides the trained width floor by.
FLOOR_FACTOR = 4.0
#: Line positions drawn per pole and sample for the discrete reading of ``continue_posterior``.
DISCRETE_DRAWS = 16
#: When narrow lines are flagged, ``floor_factor="auto"`` can fit the poles the flow pinned at
#: its width floor as zero-width lines (delta functions): it does when the spectrum is stated to
#: be discrete, and when peaks of the minimum width reach the data for fewer than
#: :data:`PEAKS_FIT_BELOW` of the samples (the data themselves ask for something narrower).
#: ``False`` never does, which is the report judged in TRAINING.md (xxii)-(xxx): narrow poles
#: as Lorentzians of a quarter of the floor.
LINE_FIT = True
#: Share of samples below which the fit at the trained width floor counts as rejected by the data.
PEAKS_FIT_BELOW = 0.5
#: Share of the flow's proposals that must settle on the data with zero-width lines for that
#: fit to be the one reported; below it the lowered floor is fitted as well.
LINES_VIABLE = 0.25
#: How many times the line fit turns poles it has narrowed below the trained floor into lines.
LINE_ROUNDS = 2
#: In a fit with a lowered floor, poles the flow pinned at its trained floor start pinned at the
#: lowered one (``LoweredFloor.recode(follow_within=FLOOR_WITHIN)``).  ``False`` starts every
#: pole at the width the flow gave it, which is what TRAINING.md (xxii) judged.
FLOOR_FOLLOW = True


def band_levels(table: dict | None, rel_noise: float, beta: float) -> dict:
    r"""Central level of the sample ensemble that holds the truth with each target probability.

    The samples are over-dispersed: measured on held-out draws of the training
    prior, the central 90% of their spectral weight in a frequency window
    holds the truth about 93-96% of the time.  A band table, fitted and
    tested on such draws (:func:`fit_band_table`,
    ``scripts/step3/fit_band_calibration.py``) and shipped beside the
    checkpoint, says which central level to quote for each target, per
    stratum of relative error bar (and beta).  Without a table the levels
    are the targets themselves.

    The table is for *window weights*, the quantity it is fitted and tested
    on.  It is not applied to the pointwise band of :math:`A(\omega)`:
    measured on exact lattice spectra, plain sample quantiles hold
    :math:`A(\omega)` at 0.90-0.99 of frequencies at the 90% level, and the
    table's narrower levels fall to 0.83 at beta = 16.
    """
    if not table:
        return {t: t for t in BAND_TARGETS}
    i = int(np.searchsorted(np.asarray(table.get("noise_edges", []), float), rel_noise, side="right"))
    k = int(np.searchsorted(np.asarray(table.get("beta_edges", []), float), beta, side="right"))
    return {float(t): float(v) for t, v in zip(table["targets"], table["levels"][i][k])}


def central_interval(w, level: float) -> tuple[float, float]:
    """Sample quantiles between which one more draw falls with probability ``level``.

    Among ``n`` exchangeable draws a further one lands between two order
    statistics ``k`` ranks apart with probability ``k / (n + 1)``, whereas
    the central ``level`` of the sample quantiles spans ``level * (n - 1)``
    ranks.  So the quantiles are taken at the central
    ``level * (n + 1) / (n - 1)`` -- the convention the band table is fitted
    in (ranks among ``n + 1`` slots).  With 200 samples the 90% interval is
    the central 90.9%; with 30 it is the central 96.2%; below
    ``(1 + level) / (1 - level)`` samples (19 at 90%) the level cannot be
    reached and the interval is the range of the samples.
    """
    w = np.asarray(w, float)
    n = w.shape[0]
    c = min(float(level) * (n + 1) / max(n - 1, 1), 1.0)
    return float(np.quantile(w, 0.5 - c / 2.0)), float(np.quantile(w, 0.5 + c / 2.0))


def fit_band_table(need, rel_noise, beta, noise_edges=(), beta_edges=(), targets=BAND_TARGETS,
                   min_truths: int = 100) -> dict:
    """Band table from held-out truths.

    ``need`` is ``(n_truths, n_stats)``: for every truth and statistic, the
    central level of its sample ensemble at which the truth is just covered,
    ``|2 PIT - 1|``.  The level to quote for a target coverage ``t`` is the
    ``t``-quantile of ``need`` in the stratum; a stratum with fewer than
    ``min_truths`` truths takes the pooled value.
    """
    need, rel_noise, beta = np.asarray(need, float), np.asarray(rel_noise, float), np.asarray(beta, float)
    pooled = [float(np.quantile(need, t)) for t in targets]
    ni = np.searchsorted(np.asarray(noise_edges, float), rel_noise, side="right")
    bi = np.searchsorted(np.asarray(beta_edges, float), beta, side="right")
    levels, counts = [], []
    for i in range(len(noise_edges) + 1):
        levels.append([])
        counts.append([])
        for k in range(len(beta_edges) + 1):
            sel = (ni == i) & (bi == k)
            counts[-1].append(int(sel.sum()))
            levels[-1].append([float(np.quantile(need[sel], t)) for t in targets]
                              if sel.sum() >= min_truths else list(pooled))
    return {"targets": [float(t) for t in targets], "noise_edges": [float(v) for v in noise_edges],
            "beta_edges": [float(v) for v in beta_edges], "levels": levels, "pooled": pooled,
            "truths": counts}

#: Smallest half-width, in standard deviations, of the per-residual box that defines
#: "consistent with the data" for the prior-free bracket (:func:`box_half_width`).
BOX_SIGMA = 3.5
#: Probability that every residual of the true spectrum is inside the box, for Gaussian noise.
#: A fixed 3.5 gave 0.97 with 65 residuals but 0.91 with 201 and 0.83 with 401: on one dataset
#: in ten no spectrum, or not the true one, was inside (TRAINING.md (xli)).
BOX_CONFIDENCE = 0.99
#: Share of the time slices with heavy-tailed bins (:func:`poleflow.data.real.bin_statistics`)
#: from which the report warns that the error bars cannot be relied on.  Gaussian bins give 0 at
#: any bin count; the DQMC runs whose intervals hold give 0.02 to 0.15; those at beta = 8 whose
#: subsets fail give 0.35 to 0.86 (TRAINING.md (xxxv), (xxxviii)).
HEAVY_BINS_SHARE = 0.25
#: What the report says about the posterior intervals of the resolution-matched windows.  They
#: are plain sample quantiles: a table fitted on draws of the prior would narrow them, and on
#: spectra unlike the prior the narrowed ones hold too rarely (TRAINING.md (xxxix)).
RESOLVED_INTERVALS_NOTE = ("sample quantiles; on spectra with exact answers the 5-95% interval held the "
                           "exact weight 0.94 to 0.97 of the time, 0.89 to 1.00 in single settings")
#: Accuracy of the range the data alone allow: it is computed for a measure on a frequency grid.
#: A posterior interval is said to contradict the data only when it is outside by more than this
#: (the largest distance of an exact weight from the range, over all judges, is 4e-5).
RANGE_TOLERANCE = 1e-4
#: Seconds one linear program of :func:`prior_free_bounds` may take before its window is given up
#: (a third of it for the simplex method, then all of it for the interior-point method).
BOUNDS_TIME_LIMIT = 30.0
#: Resolvable cells of the data over which :meth:`PosteriorReport.plot` smooths each sample.
FIGURE_CELLS = 0.25
#: Fewest bins :func:`continue_measured` takes.  With fewer, no bin can be held out to measure
#: what the exact G scores, and error bars taken as known reject the exact G (TRAINING.md (xlvii)).
MIN_BINS = 4
#: Whether the samples that fit are fitted once more in a form that cannot go negative (the
#: amplitude form, :mod:`poleflow.models.amplitude`) and those become the samples of the report:
#: ``False``, ``True``, or "auto" (where the report flags narrow features: a tenth of the weight
#: on poles no wider than the trained floor).  A positive form of a few poles fitted to noisy data
#: ends near a few sharp peaks, in every sample at the same places.  That is right for lines and
#: narrow peaks and wrong for broad ones, and the data do not tell the two apart where a feature
#: is narrower than they resolve: no reading of the first fit separated them (TRAINING.md (lii)).
#: So it is off unless asked for.  Measured with "auto" against the first fit, W1 of the mean
#: where the positive fit was made: ACT100 narrow peaks 0.48 (14 of 20 tests, error bars 1e-3)
#: and 0.57 (17 of 20, 1e-4); exactly diagonalised line spectra 0.73 to 0.89 at beta >= 2 and
#: error bars up to 1e-3, 0.91 to 1.19 at beta = 1; Gaussians narrower than the data resolve
#: 1.23 (30 of 70 basic spectra at beta = 2), 1.14, 0.77 and 1.03 (5, 5 and 4 at beta = 8 and
#: 16).  Made everywhere, Gaussian peaks of ACT100 0.95 and 1.10.
POSITIVE_FIT = False
#: Conditions on the tail of the positive form: with 1 the amplitudes sum to zero, every sample
#: falls off as omega^-4 and has a first and a second moment.  0: none.  With 1 the error on
#: Lorentzians was three to six times larger (basic spectra, beta = 2: W1 0.04 -> 0.17), and
#: within a tenth of the error with 0 on ACT100.
POSITIVE_TAIL = 0
#: Share of the samples that fit which must fit in the positive form as well for it to be reported.
POSITIVE_VIABLE = 0.5
#: Iterations of the positive fit.
POSITIVE_ITERS = 40
#: Before the positive fit, a sample with more negative weight than this share of its norm is
#: fitted once more as it is, with this tolerance.  The positive form starts from the sample
#: with its dips cut off, which is far from the data when the dips are large.
POSITIVE_PENALTY = 1e-3
#: Largest negative weight (share of the norm) of a sample reported from that fit, when the
#: amplitude form does not bring it onto the data.  Samples with more are left out.
POSITIVE_LARGEST_DIP = 0.01
#: A second, firmer fit: every sample is fitted again from its proposal, held to it with the
#: tether of :data:`FIRM_TETHERS` in place of ``lam``, and reported from that fit when it reaches
#: the data (from the first fit when it does not).  ``True``, ``False`` or "auto": where the
#: report does not flag narrow features.  How far a sample may move from its proposal while it
#: fits its redraw of the data is what limits broad spectra (TRAINING.md (li)).  Measured against
#: the first fit alone, W1 of the mean (TRAINING.md (liii)): Gaussian peaks of ACT100 0.79 and
#: 0.81 (error bars 1e-3 and 1e-4); lattice spectra with exact answers 0.85 to 0.95; basic
#: spectra 0.91 (234 spectra; two Lorentzians 1.12 and 1.26 at two of four settings).  The intervals span both fits.  Not made where narrow features are
#: flagged: with a tether of 100 everywhere those spectra were a tenth worse.
FIRM_FIT = "auto"
#: Tethers of the firmer fit, each stronger than the ``lam`` of the first fit; with more than
#: one, a sample is reported from the firmest that reaches the data.  300 and the ladder
#: (100, 300, 1000) gave no more than 100 at error bars of 1e-3 and worse window weights.
FIRM_TETHERS = (100.0,)
#: Share of the accepted samples that must fit at a firmer tether for that fit to be reported.
FIRM_VIABLE = 0.5
#: A sample with less negative weight than this share of its norm counts as nowhere negative
#: (the integral is a sum on a grid).
NOWHERE_NEGATIVE = 1e-9
#: Default frequency windows (physical units) for weights and brackets.
DEFAULT_WINDOWS = ((-float("inf"), -3.0), (-3.0, -1.5), (-1.5, -0.5), (-0.5, 0.5),
                   (0.5, 1.5), (1.5, 3.0), (3.0, float("inf")))


def box_half_width(n_residuals: int) -> float:
    """Half-width of the box in standard deviations: with Gaussian noise all ``n_residuals``
    residuals of the true spectrum are inside it with probability :data:`BOX_CONFIDENCE`.
    3.5 up to 21 residuals, 3.8 at 65, 4.1 at 201, 4.2 at 401."""
    from scipy.stats import norm

    return max(BOX_SIGMA, float(norm.isf((1.0 - BOX_CONFIDENCE) / (2.0 * max(int(n_residuals), 1)))))


class _DataAlone:
    """The linear programs behind :func:`prior_free_bounds` for one dataset: a non-negative
    measure on the frequency nodes ``om`` (physical units; the last two are -inf and +inf),
    of total weight ``N``, with every whitened residual inside the box."""

    def __init__(self, G, x, beta, sigma, inv_sqrt_R=None, box_sigma: float | None = None,
                 norm: float | None = None, omega_max: float = 20.0):
        from .physics.kernel import fermi_kernel

        G = torch.as_tensor(G, dtype=torch.float64).reshape(-1)
        x = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
        s = torch.as_tensor(sigma, dtype=torch.float64).reshape(-1)
        quad = SpectralQuadrature.for_beta(float(beta), dtype=torch.float64)
        nu = quad.nodes
        use = (nu.abs() <= omega_max * beta)
        K = PoleGreens(quad).kernel_matrix(x)[use]                   # (M, L)
        far = omega_max * torch.logspace(0.0, 4.0, 49, dtype=torch.float64)[1:]
        far = torch.cat([-far.flip(0), far])
        at_inf = torch.stack([(x == 1.0), (x == 0.0)]).to(K.dtype)   # weight at -inf, at +inf
        K = torch.cat([K, fermi_kernel(x.reshape(1, -1), (far * beta).reshape(-1, 1)), at_inf])
        big = float(np.finfo(float).max)                             # +-inf, inside the open-ended windows
        self.om = np.concatenate([(nu[use] / beta).numpy(), far.numpy(), [-big, big]])
        Wm = torch.eye(G.numel(), dtype=torch.float64) if inv_sqrt_R is None \
            else torch.as_tensor(inv_sqrt_R, dtype=torch.float64)
        # whitened residual r = W ((G - a K) / sigma);  |r_i| <= box_sigma
        B = (Wm @ (K / s).T).numpy()                                 # (L, M): r = d - B a
        d = (Wm @ (G / s)).numpy()
        box_sigma = box_half_width(d.size) if box_sigma is None else float(box_sigma)
        self.box_sigma = box_sigma
        self.N = float(G[0] + G[-1]) if norm is None else float(norm)
        self.A_ub = np.vstack([B, -B])
        self.b_ub = np.concatenate([d + box_sigma, box_sigma - d])
        self.A_eq, self.b_eq = np.ones((1, self.om.size)), np.array([self.N])

    def range(self, c) -> dict:
        """Smallest and largest value of ``sum_m c_m a_m / N``: ``lo``, ``hi``, ``feasible``."""
        from scipy.optimize import linprog

        res = {"feasible": True}
        for key, sign in (("lo", 1.0), ("hi", -1.0)):
            # The simplex method can stall on these programs (many are degenerate: the bound is
            # zero); the interior-point method then finishes in seconds, with the same value.
            for method, limit in (("highs", BOUNDS_TIME_LIMIT / 3.0), ("highs-ipm", BOUNDS_TIME_LIMIT)):
                r = linprog(sign * np.asarray(c, float), A_ub=self.A_ub, b_ub=self.b_ub, A_eq=self.A_eq,
                            b_eq=self.b_eq, bounds=(0, None), method=method, options={"time_limit": limit})
                if r.status in (0, 2):
                    break
            if r.status != 0:
                res["feasible"] = False
                res[key] = float("nan")
                # 2: no non-negative spectrum satisfies the box; anything else: not solved in time
                res["no_spectrum"] = res.get("no_spectrum", False) or r.status == 2
            else:
                res[key] = float(sign * r.fun / self.N)
        return res


def prior_free_bounds(G, x, beta, sigma, inv_sqrt_R=None, windows=DEFAULT_WINDOWS,
                      box_sigma: float | None = None, norm: float | None = None,
                      omega_max: float = 20.0, resolution=None) -> list[dict]:
    r"""Smallest and largest spectral weight per window allowed by the data alone.

    Two linear programs per window over a non-negative measure on the
    quadrature nodes, :math:`\sum_m a_m = N`, with every whitened residual of
    :math:`G - \sum_m a_m K(x, \nu_m)` inside :math:`\pm` ``box_sigma``.  No
    prior, no smoothness, no pole structure: any positive spectrum the data
    cannot exclude is admitted.  For windows with sharp edges that is why
    the brackets are wide -- they are the honest statement of what the data
    alone determine.  With ``resolution`` (a
    :class:`poleflow.resolution.Resolution`) the windows have edges as soft
    as the data's resolution, and the brackets are narrow: measured at
    beta = 8, error bars 1e-3, 0.02-0.03 of the total weight against 0.3
    for sharp edges, and the exact weight inside in every window
    (TRAINING.md (xxxix)).

    No bound on the support either: beyond the quadrature (``|omega| <=
    omega_max``) the measure may sit on log-spaced frequencies out to
    ``1e4 * omega_max`` and at :math:`\pm\infty`, where it reaches only
    :math:`G(0)` or :math:`G(\beta)`.  Without those nodes a spectrum with
    weight outside the quadrature is excluded by construction: measured on a
    lattice spectrum with a Lorentzian tail at beta = 1 (7% of its weight
    beyond ``omega_max``), the exact weight of a window lay outside its
    bracket (TRAINING.md (xxviii)).

    Returns one dict per window: ``lo``, ``hi`` (fractions of the total
    weight), ``window`` and ``feasible``.  ``feasible`` is false, and the
    bounds NaN, when a program has no solution or is not solved: the
    simplex method is given a third of :data:`BOUNDS_TIME_LIMIT` seconds,
    then the interior-point method all of it (the simplex method stalls on
    some of these programs, which the other solves in seconds to the same
    value within 4e-6).  Left unsolved after that, on a DQMC dataset of 384
    runs: windows of 19 runs with relative error bars of 2e-6 to 7e-5, where
    the whitened problem spans twelve orders of magnitude
    (TRAINING.md (xlv)).
    """
    prob = _DataAlone(G, x, beta, sigma, inv_sqrt_R, box_sigma, norm, omega_max)
    out = []
    for lo_w, hi_w in windows:
        c = (((prob.om >= lo_w) & (prob.om < hi_w)).astype(float) if resolution is None
             else resolution.window(prob.om, lo_w, hi_w))
        out.append({"window": (float(lo_w), float(hi_w)), **prob.range(c)})
    return out


def _window_name(lo: float, hi: float) -> str:
    """A window between two soft edges, in words."""
    if math.isinf(lo):
        return f"below {hi:g}"
    if math.isinf(hi):
        return f"above {lo:g}"
    return f"{lo:g} to {hi:g}"


@dataclass
class PosteriorReport:
    """What :func:`continue_posterior` returns."""

    poles: PoleSet                       # accepted samples, physical units; gamma == 0 marks a
    #                                      zero-width line (a delta function of weight a)
    omega: np.ndarray
    band: dict                           # q05, q16, q25, q50, q75, q84, q95, mean, lines on omega.
    #                                      The quantiles are plain sample quantiles of A(omega),
    #                                      pointwise (the band table applies to `windows` only),
    #                                      of everything but the zero-width lines, which have no
    #                                      height.  `lines` is the mean weight those lines put on
    #                                      each grid node (zero without them); `mean` is the
    #                                      posterior-mean density with that weight included, so
    #                                      its integral over the grid is the total weight.
    chi2: np.ndarray                     # accepted samples, per point, vs the measured data
    chi2_target: float
    n_samples: int
    n_accepted: int
    n_kept_raw: int                      # accepted samples that needed no refinement
    windows: list = field(default_factory=list)      # windows with sharp edges
    resolved: list = field(default_factory=list)     # windows with edges as soft as the data's
    #                                                  resolution: the table the report leads with
    resolution: object = None                        # what the data resolve: a
    #                                                  poleflow.resolution.Resolution (None without
    #                                                  the resolved table).  Its `weights_of_density`
    #                                                  gives the weight of any other spectrum -- a
    #                                                  theory curve, another method's answer -- in
    #                                                  the same windows.
    warnings: list = field(default_factory=list)
    prior: str = ""
    diagnostics: dict = field(default_factory=dict)

    def summary(self) -> str:
        acc = self.n_accepted / max(self.n_samples, 1)
        lines = [
            (f"NO sample fits the data: the {self.n_samples} samples below are the unfitted ensemble"
             if self.diagnostics.get("no_sample_fits") else
             f"posterior from {self.n_accepted} of {self.n_samples} samples "
             f"({acc:.0%} accepted, {self.n_kept_raw} needed no refinement, "
             f"{self.diagnostics.get('samples_given_a_pole', 0)} were given an extra pole"
             + (f", {self.diagnostics['samples_restarted']} were restarted from a sample that fits"
                if self.diagnostics.get("samples_restarted") else "") + ")"),
            f"  fit      : chi2 / target median "
            f"{np.median(self.chi2) / self.chi2_target:.2f} "
            f"[{np.quantile(self.chi2, 0.05) / self.chi2_target:.2f}, "
            f"{np.quantile(self.chi2, 0.95) / self.chi2_target:.2f}]",
            f"  prior    : {self.prior}",
        ]
        if self.diagnostics.get("firm_fit"):
            lines.insert(-1, f"  firmer   : the samples were fitted a second time, held more firmly to the proposals "
                             f"of the flow ({self.diagnostics['firm_share']:.0%} of them fit the data that "
                             "way and are reported from it). The intervals span both fits")
        neg = self.diagnostics.get("negative_weight")
        if neg and not self.diagnostics.get("no_sample_fits"):
            if self.diagnostics.get("positive_fit"):
                rest = ("" if neg["samples_without"] == 1.0 else
                        f"; the others dip below zero by at most {neg['largest']:.1%} of their weight")
                lines.append(f"  positive : {neg['samples_without']:.0%} of the samples are nowhere negative"
                             f"{rest}. The intervals span these samples and the samples before the "
                             "positive fit")
            else:
                why = (" (the positive fit reached the data for "
                       f"{self.diagnostics['positive_accepted']:.0%} of them only, and is not reported)"
                       if "positive_accepted" in self.diagnostics else
                       " (that fit was asked for where narrow features are flagged, and none are)"
                       if self.diagnostics.get("positive_auto") is False else "")
                lines.append(f"  positive : the samples are not held positive{why}: a sample dips below zero by "
                             f"{neg['median']:.1%} of its weight (median; largest {neg['largest']:.1%}). "
                             "The mean curve and the window weights are what to read")
        lev = self.diagnostics.get("band_levels") or {}
        if self.diagnostics.get("band_calibrated"):
            how = (f"  intervals: sharp-window weights calibrated on held-out draws of that prior (the "
                   f"90% interval is the central {lev.get(0.9, 0.9):.0%} of the samples); the A(omega) "
                   "band is plain sample quantiles")
        elif self.diagnostics.get("band_table_withheld"):
            how = ("  intervals: plain sample quantiles; the checkpoint's band table is not applied "
                   + ("to a spectrum stated to be discrete" if self.diagnostics.get("discrete_reading")
                      else "when the data favour narrow features")
                   + " (it was calibrated on spectra without them)")
        else:
            how = ("  intervals: plain sample quantiles, not calibrated (measured conservative: a "
                   "90% window interval holds the truth about 93-96% of the time)")
        if not self.resolved:
            lines.append(how)
        if self.resolved:
            r = self.resolution.describe()
            lines.append(f"  resolution: the data hold {r['degrees_of_freedom']:.0f} independent numbers about "
                         f"the spectrum. They resolve {r['width_at_zero']:.2g} in frequency at omega = 0 "
                         f"({r['width_at_zero_over_pi_T']:.2f} pi/beta) and "
                         f"{r['relative_width_away_from_zero']:.0%} of |omega| away from it.")
            lines.append("  weight per window, edges as soft as that resolution (the +- after an edge is its "
                         "width):")
            lines.append("    window" + " " * 30 + "allowed by the data alone  |  posterior 5-95%")
            for w in self.resolved:
                lo, hi = w["window"]
                s_lo, s_hi = w["edge_widths"]
                edge = lambda e, sd: f"{e:g} ± {sd:.2g}"
                name = (f"below {edge(hi, s_hi)}" if math.isinf(lo) else
                        f"above {edge(lo, s_lo)}" if math.isinf(hi) else
                        f"{edge(lo, s_lo)} to {edge(hi, s_hi)}")
                lines.append(f"    {name:36s}"
                             + (f"{w['lo']:.3f}-{w['hi']:.3f}" if w["lo"] == w["lo"] else "not computed")
                             + f"              |  {w['q05']:.3f}-{w['q95']:.3f}")
            lines.append("    the first range holds for any non-negative spectrum that fits the data; the "
                         "second adds the prior"
                         + (" (calibrated on held-out draws of it)"
                            if self.diagnostics.get("resolved_band_calibrated") else
                            f" ({RESOLVED_INTERVALS_NOTE})"))
        if self.windows:
            if self.resolved:
                lines.append("  weight per window with sharp edges. The data do not fix on which side of a "
                             "sharp edge weight near it sits: these intervals rest on the prior, and are too "
                             "narrow for a spectrum with more structure than it holds (many close lines).")
                lines.append(how)
            if self.diagnostics.get("discrete_reading"):
                lines.append("  the spectrum was stated to be discrete: "
                             + (f"{self.diagnostics.get('weight_on_lines', 0.0):.0%} of the weight is on "
                                "zero-width lines, and " if self.diagnostics.get("line_fit") else "")
                             + "the window intervals span both readings of every other pole, as fitted and "
                               "as one sharp line within its half-width")
            elif self.diagnostics.get("line_fit"):
                lines.append(f"  {self.diagnostics.get('weight_on_lines', 0.0):.0%} of the weight is on "
                             "zero-width lines, fitted because peaks of the model's minimum width do not "
                             "reach the data")
            elif self.diagnostics.get("line_shape_readings"):
                lines.append("  the window intervals span both readings of the narrow poles: as fitted, "
                             "and as sharp lines")
            lines.append("    window          posterior 5-95%  |  allowed by the data alone  "
                         "|  share of the bracket")
            for w in self.windows:
                lo, hi = w["window"]
                name = f"[{lo:g}, {hi:g})".replace("inf", "∞")
                lines.append(f"    {name:14s} {w['q05']:.3f}-{w['q95']:.3f}  |  "
                             + (f"{w['lo']:.3f}-{w['hi']:.3f}  |  {w['share']:.2f}" if w["lo"] == w["lo"]
                                else "not computed"))
            sh = [w["share"] for w in self.windows if w["share"] == w["share"]]
            if sh:
                lines.append(f"    the posterior spans a median {np.median(sh):.0%} of what the data alone "
                             "allow per sharp window; the rest of the localisation is the prior's")
        for msg in self.warnings:
            lines.append(f"  WARNING  : {msg}")
        if not self.warnings:
            lines.append("  warnings : none")
        return "\n".join(lines)

    def line_cells(self, n: int = 240, omega_max: float | None = None):
        """The zero-width lines for drawing: ``(centres, weight)`` of ``n`` equal cells over
        ``[-omega_max, omega_max]`` (default: the grid), the mean weight the lines put in each."""
        w = np.asarray(self.omega)
        lim = float(np.abs(w).max()) if omega_max is None else float(omega_max)
        edges = np.linspace(-lim, lim, int(n) + 1)
        cells = np.histogram(w, bins=edges, weights=np.asarray(self.band.get("lines", np.zeros_like(w))))[0]
        return 0.5 * (edges[1:] + edges[:-1]), cells

    def resolved_band(self, omega=None, cells: float | None = None) -> dict | None:
        r"""A(omega) with every sample smoothed over ``cells`` resolvable cells of the data.

        The samples draw features more sharply than the data fix them, and at slightly
        different places, so their mean is jagged where the data resolve nothing.  Here the
        cumulative weight of each sample, known in closed form, is smoothed with a Gaussian
        in the coordinate that counts resolvable cells (:mod:`poleflow.resolution`) and
        differentiated.  Zero-width lines are included, each as a peak ``cells`` wide.

        With ``cells`` = 1 (the default: the width of the edges of the resolution-matched
        windows) the area under a curve between two frequencies is the weight of the sample
        in the resolution-matched window between them, the quantity the first table of the
        report states.  A peak narrower than the resolution is then drawn skewed: the cells
        are narrower towards omega = 0, so its maximum sits below its position, by a factor
        exp(-c^2) where the cells are c times |omega| wide (0.77 at c = 0.5), while half of
        its weight stays on either side of the position.  Read positions from a curve with
        a small ``cells``; :meth:`plot` draws 0.25.

        Returns ``{"mean", "q05", "q95"}`` on ``omega`` (default: the grid of the report), the
        mean and the plain 5% and 95% quantiles of the smoothed samples at each frequency, or
        ``None`` for a report without a resolution.
        """
        if self.resolution is None:
            return None
        from scipy.ndimage import gaussian_filter1d

        from .physics.poles import cumulative_from_poles

        res = self.resolution
        s = float(res.edge_cells if cells is None else cells)
        w = np.asarray(self.omega if omega is None else omega, float)
        u = res.coordinate(w)
        du = s / 20.0
        ug = np.arange(float(u.min()) - 8.0 * s, float(u.max()) + 8.0 * s + du, du)
        grid = torch.as_tensor(res.frequency(ug))
        eps, gamma, a, b = (getattr(self.poles, k).double() for k in ("eps", "gamma", "a", "b"))
        slope = np.gradient(u, w) if w.size > 1 else np.ones_like(w)      # cells per unit frequency
        dens = np.empty((eps.shape[0], w.size))
        for i in range(0, eps.shape[0], 32):                               # bounded memory
            sl = slice(i, i + 32)
            C = cumulative_from_poles(eps[sl], gamma[sl], a[sl], b[sl], grid).numpy()
            C = gaussian_filter1d(C, s / du, axis=-1, mode="nearest")
            dC = np.gradient(C, du, axis=-1)
            dens[sl] = np.stack([np.interp(u, ug, row) for row in dC]) * slope
        q05, q95 = np.quantile(dens, [0.05, 0.95], axis=0)
        return {"mean": dens.mean(0), "q05": q05, "q95": q95}

    def curve(self) -> dict:
        r"""The spectrum to draw, on the grid of the report: ``{"mean", "q05", "q95"}``.

        ``mean`` is the mean of the samples and carries the whole spectral weight (the
        zero-width lines included).  With a resolution it is :meth:`resolved_band` at
        :data:`FIGURE_CELLS`, what :meth:`plot` draws; without one it is ``band["mean"]``.

        A quantile curve is not a spectrum.  The quantiles are taken at each frequency
        separately, and where the samples put a narrow peak at slightly different places the
        median at each frequency is far below the mean: the area under ``band["q50"]`` was 0.24
        to 0.96 on the known answers at beta = 8.  Draw ``mean``; ``q05`` and ``q95`` are a band
        around it.
        """
        if getattr(self, "_curve", None) is None:
            smooth = self.resolved_band(cells=FIGURE_CELLS)
            if smooth is None:
                smooth = {k: np.asarray(self.band[k], float) for k in ("mean", "q05", "q95")}
            self._curve = smooth
        return self._curve

    def save(self, path) -> None:
        """Write the report to ``path`` (.npz) and ``path + ".json"``.

        The .json holds the resolution of the data, the window tables (``resolved_windows``:
        edges as soft as the resolution; ``windows``: sharp edges), the warnings, the
        diagnostics and the text of :meth:`summary`.
        The .npz holds the frequency grid, the spectrum to draw (``A_curve``, with
        ``A_curve_q05`` and ``A_curve_q95``: :meth:`curve`, what :meth:`plot` draws), the
        pointwise band (``A_mean``: the mean of the samples as they are; ``A_q05`` ...
        ``A_q95``: quantiles at each frequency, which are not spectra and do not have the
        area of one; ``A_lines``: the weight of the zero-width lines per grid node), the
        accepted pole sets (one row per sample, physical units; a half-width of zero
        marks a zero-width line) and their misfits.
        """
        import json

        p = self.poles
        c = self.curve()
        np.savez(str(path), omega=self.omega, **{f"A_{k}": np.asarray(v) for k, v in self.band.items()},
                 A_curve=c["mean"], A_curve_q05=c["q05"], A_curve_q95=c["q95"],
                 poles_omega=p.eps.double().numpy(), poles_gamma=p.gamma.double().numpy(),
                 residues_re=p.a.double().numpy(), residues_im=p.b.double().numpy(),
                 chi2=self.chi2, chi2_target=self.chi2_target)
        plain = (int, float, str, bool, dict, list, tuple, type(None))
        with open(str(path) + ".json", "w") as fh:
            json.dump({"n_samples": self.n_samples, "n_accepted": self.n_accepted,
                       "chi2_over_target_median": float(np.median(self.chi2) / self.chi2_target),
                       "prior": self.prior, "warnings": self.warnings,
                       "resolution": self.resolution.describe() if self.resolution is not None else None,
                       "resolved_windows": self.resolved, "windows": self.windows,
                       "diagnostics": {k: v for k, v in self.diagnostics.items() if isinstance(v, plain)},
                       "summary": self.summary()}, fh, indent=1, default=float)

    def plot(self, path, title: str | None = None, omega_max: float | None = None) -> None:
        """Draw the report: the band of A(omega), the misfit of the samples, the window weights."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        blue, ink, pale = "#2a78d6", "#0b0b0b", "#d9d8d3"
        w, b = np.asarray(self.omega), self.band
        has_lines = bool(np.any(np.asarray(b.get("lines", 0.0)) > 0))
        if omega_max is None:                      # the range holding all but 1% of the mean weight
            c = np.cumsum(b["mean"])
            c = c / max(c[-1], 1e-300)
            omega_max = 1.25 * max(abs(w[np.searchsorted(c, 0.005)]),
                                   abs(w[min(np.searchsorted(c, 0.995), len(w) - 1)]), 1e-6)
        m = np.abs(w) <= omega_max
        st = slice(None, None, max(1, int(m.sum() // 3000)))
        if self.resolved:
            f = plt.figure(figsize=(15.5, 8.6), constrained_layout=True)
            gs = f.add_gridspec(2, 6)
            a0, a1 = f.add_subplot(gs[0, :4]), f.add_subplot(gs[0, 4:])
            a3, a2 = f.add_subplot(gs[1, :3]), f.add_subplot(gs[1, 3:])
        else:
            f, (a0, a1, a2) = plt.subplots(1, 3, figsize=(17, 4.6), constrained_layout=True,
                                           gridspec_kw={"width_ratios": [1.6, 0.8, 1.3]})
            a3 = None
        if has_lines:
            # zero-width lines have no height: the band is that of the rest of the spectrum, and
            # the lines are drawn as the mean weight they put in each of 240 cells (right-hand axis)
            centres, cells = self.line_cells(240, omega_max)
            ar = a0.twinx()
            on = cells > 1e-4 * max(float(cells.max()), 1e-300)
            ar.vlines(centres[on], 0.0, cells[on], color=ink, lw=1.6)
            ar.set_ylabel("weight of the zero-width lines, per cell")
            ar.spines["top"].set_visible(False)
            a0.plot([], [], color=ink, lw=1.6, label="zero-width lines (right axis)"
                    + (", also in the curve" if self.resolution is not None else ""))
        # the mean of the samples: it carries the whole spectral weight.  The median at each
        # frequency does not where the samples put a narrow peak at slightly different places
        # (0.42 of the weight on the Hubbard dimer at beta = 8).
        smooth = self.curve() if self.resolution is not None else None
        if smooth is None:
            mean = np.asarray(b["mean"], float)
            if has_lines:                          # the lines are drawn on their own axis
                cell = np.gradient(w) if w.size > 1 else np.ones_like(w)
                cell[[0, -1]] *= 0.5 if w.size > 1 else 1.0
                mean = mean - np.asarray(b["lines"], float) / cell
            a0.fill_between(w[m][st], b["q05"][m][st], b["q95"][m][st], color=blue, alpha=0.25, lw=0,
                            label="90% band (plain sample quantiles)" + (" of the rest" if has_lines else ""))
            a0.plot(w[m][st], mean[m][st], color=blue, lw=1.5,
                    label="mean of the samples" + (", without the lines" if has_lines else ""))
            top = max(float(b["q95"][m].max()), float(mean[m].max()), 1e-6)
            a0.set_ylim(-0.03 * top, 1.15 * top)
        else:
            # The samples put narrow features at slightly different places, so their mean is
            # jagged on a scale far below what the data resolve.  Each sample is smoothed over a
            # quarter of a resolvable cell first: that removes the jaggedness and moves no peak
            # (smoothing over a whole cell would draw narrow peaks skewed towards omega = 0, see
            # `resolved_band`).  What a whole cell is, is drawn as bars under the axis.
            a0.fill_between(w[m][st], smooth["q05"][m][st], smooth["q95"][m][st], color=blue, alpha=0.25,
                            lw=0, label="90% band (plain sample quantiles)")
            a0.plot(w[m][st], smooth["mean"][m][st], color=blue, lw=1.5,
                    label="mean of the samples, each smoothed over a quarter of what the data resolve")
            top = max(float(smooth["q95"][m].max()), float(smooth["mean"][m].max()), 1e-6)
            res = self.resolution
            at = np.linspace(-0.8 * omega_max, 0.8 * omega_max, 5)
            half = 0.5 * res.edge_cells
            lo_b, hi_b = res.frequency(res.coordinate(at) - half), res.frequency(res.coordinate(at) + half)
            a0.hlines(np.full(at.size, -0.07 * top), lo_b, hi_b, color=ink, lw=1.3)
            a0.plot(np.concatenate([lo_b, hi_b]), np.full(2 * at.size, -0.07 * top), ls="", marker="|",
                    ms=6, color=ink)
            a0.plot([], [], color=ink, lw=1.3, marker="|", ms=6,
                    label="width the data resolve at that frequency")
            a0.set_ylim(-0.12 * top, 1.38 * top)                  # room for the legend above the curve
        if has_lines:                              # the two axes share their zero
            lo_y, hi_y = a0.get_ylim()
            k = max(float(cells.max()), 1e-6) / top
            ar.set_ylim(lo_y * k, hi_y * k)
        a0.set_xlabel(r"$\omega$")
        a0.set_ylabel(r"$A(\omega)$")
        a0.set_title("spectrum; NO sample fits the data, this is the unfitted ensemble"
                     if self.diagnostics.get("no_sample_fits") else
                     f"spectrum; {self.n_accepted} of {self.n_samples} samples fit the data", fontsize=9.5)
        a0.legend(fontsize=8, frameon=False, loc="upper left")
        r = self.chi2 / self.chi2_target
        a1.hist(r, bins=np.linspace(min(0.6, r.min()), max(1.6, r.max()), 28), color=blue, alpha=0.75)
        a1.axvline(1.0, color=ink, lw=1.2)
        a1.set_xlabel(r"$\chi^2$ / value the exact $G(\tau)$ would score")
        a1.set_ylabel("accepted samples")
        a1.set_title(f"misfit of each sample (median {np.median(r):.2f}); line = the exact G", fontsize=9.5)
        def table(ax, rows, names):
            y = np.arange(len(rows))[::-1]
            for yy, row in zip(y, rows):
                if row["lo"] == row["lo"]:
                    ax.plot([row["lo"], row["hi"]], [yy, yy], color=pale, lw=9, solid_capstyle="butt")
                ax.plot([row["q05"], row["q95"]], [yy, yy], color=blue, lw=9, alpha=0.45, solid_capstyle="butt")
                ax.plot([row["q25"], row["q75"]], [yy, yy], color=blue, lw=9, solid_capstyle="butt")
            ax.set_yticks(y, names, fontsize=8.5)
            ax.set_xlabel("spectral weight in the frequency window")
            ax.plot([], [], color=pale, lw=7, label="allowed by the data alone")
            ax.plot([], [], color=blue, lw=7, alpha=0.45, label="posterior 90% interval")
            ax.plot([], [], color=blue, lw=7, label="posterior 50% interval")
            ax.legend(fontsize=8, frameon=False, loc="best")

        table(a2, self.windows, [f"[{lo:g}, {hi:g})".replace("inf", "∞") for lo, hi in
                                 (row["window"] for row in self.windows)])
        d = self.diagnostics
        kind = ("calibrated intervals" if d.get("band_calibrated") else
                "zero-width lines fitted" if d.get("line_fit") else
                "both readings of the narrow lines" if d.get("line_shape_readings") else "plain sample quantiles")
        a2.set_title(f"weight per window with sharp edges ({kind})"
                     + ("; these rest on the prior" if self.resolved else ""), fontsize=9.5)
        if a3 is not None:
            table(a3, self.resolved, [_window_name(*row["window"]) for row in self.resolved])
            r = self.resolution.describe()
            a3.set_title("weight per window, edges as soft as the data resolve "
                         f"({r['width_at_zero']:.2g} at 0, {r['relative_width_away_from_zero']:.0%} of "
                         r"$|\omega|$ away from it)", fontsize=9.5)
        for ax in (a0, a1, a2) + ((a3,) if a3 is not None else ()):
            ax.grid(color="#e4e3df", lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        n = len(self.warnings)
        f.suptitle((title + "  |  " if title else "") + ("no warnings" if n == 0 else
                   f"{n} warning{'s' if n > 1 else ''}: see the printed report"), fontsize=10.5)
        f.savefig(str(path), dpi=150)
        plt.close(f)


def continue_posterior(flow, G, x, beta: float, sigma, inv_sqrt_R=None, bins=None,
                       n_samples: int = 200, omega=None, chi2_target: float = 1.0,
                       windows=DEFAULT_WINDOWS, bounds: bool = True, accept_sigma: float = 3.0,
                       lam: float = 10.0, generator: torch.Generator | None = None,
                       x_fit=None, G_fit=None, sigma_fit=None,
                       max_births: int = 2, sigma_floor: float | None = None,
                       count_model=None, count_floor: float = 0.02,
                       band_calibration="auto", floor_factor="auto",
                       discrete: bool = False, resolved: bool = True, edges=None,
                       chi2_spread: float | None = None, box_sigma: float | None = None,
                       notes=(), positive: bool | str | None = None,
                       firm: bool | str | None = None) -> PosteriorReport:
    r"""Posterior over spectra for one dataset, with its evidence and warnings.

    Parameters
    ----------
    flow
        A trained :class:`~poleflow.models.flow.FlowPosterior`.
    G, x, sigma
        The measured :math:`G(\tau)`, :math:`x = \tau/\beta` and the standard
        errors of the mean, on the full grid (what the encoder sees).
    inv_sqrt_R
        Whitener of the noise correlation on the fitted slices (identity if
        omitted).
    bins
        ``(N_bins, L_fit)`` raw bins on the fitted slices.  When given, each
        sample is refined against a bootstrap mean of the bins -- the noise
        the measurement actually shows -- instead of a draw from the noise
        model.
    x_fit, G_fit, sigma_fit
        The fitted slices when they differ from the encoder's grid (real
        cells drop exactly pinned slices); default: the full grid.
    chi2_target
        The per-point :math:`\chi^2` a perfect fit scores under this whitener
        (1 for synthetic data; :meth:`MeasuredGreens.calibration` measures it
        for bins).
    accept_sigma
        A sample is accepted when its misfit is within this many standard
        deviations (:math:`\sqrt{2/L}` per point, or ``chi2_spread``) of the
        target.
    chi2_spread, box_sigma
        For a covariance estimated from bins
        (:meth:`MeasuredGreens.calibration`): the relative standard deviation
        of the per-point :math:`\chi^2` of the exact :math:`G`, and the
        half-width of the box of :func:`prior_free_bounds`.  Default: the
        values for a known covariance, :math:`\sqrt{2/L}` and
        :func:`box_half_width`.  With few bins per time slice those reject
        the exact :math:`G` itself (TRAINING.md (xlv)).
    notes
        Sentences about the input to print among the warnings
        (:func:`continue_measured` says there which time slices it left out).
    lam
        How firmly each sample is held at the flow's own proposal while it is
        fitted to the data (weight of :math:`\tfrac12\lambda\|u-u_k\|^2` in
        the flow's normalised pole coordinates).  The data fix a few
        directions; this decides who sets the rest, the flow or the
        least-squares path.  Measured at 1, 10 and 100: 10 lowers the error
        on exactly solvable models by about a third and leaves the misfit
        calibrated; at 100 the samples no longer fit the data as well as
        the truth does (data-fit rank 0.29).
    sigma_floor
        A systematic-error floor, relative to :math:`\max|G|`, added in
        quadrature to every error bar (same correlation structure).  DQMC
        data carry a Trotter error of order :math:`\Delta\tau^2` that the
        statistical error bars do not contain; below about 1e-4 relative it
        is usually the larger of the two, and fitting to the statistical
        error alone then fits the discretisation.  Off by default; the
        report warns when the error bars are that small and no floor is set.
    band_calibration
        The band table that turns sample quantiles of the window weights into
        intervals of stated coverage (:func:`band_levels`).  ``"auto"`` uses
        the one shipped with the checkpoint
        (``flow.meta["band_calibration"]``) if there is one; ``None`` reports
        plain sample quantiles.  The samples (``poles``) and the pointwise
        band of :math:`A(\omega)` are never changed by it.
    count_model
        A :class:`~poleflow.models.count.CountPosterior`.  When given, the
        accepted samples are resampled so that their pole counts follow the
        classifier's :math:`p(n \mid G)` instead of the flow's own, which
        barely depends on the data (``count_floor`` mixes in a uniform share
        to bound the weights).  The effective sample size is reported in
        ``diagnostics``.
    floor_factor
        The fit's width floor, as a divisor of the trained one
        (:class:`~poleflow.models.flow.LoweredFloor`).  ``"auto"`` (default)
        fits as trained first and, when :func:`weight_at_width_floor` of the
        accepted samples reaches :data:`FLOOR_TRIGGER` -- the data favour
        lines narrower than the model draws -- fits the same proposals
        again, against the same noise redraws, with the floor divided by
        :data:`FLOOR_FACTOR`, and reports that fit.  ``1`` always fits with
        the floor the flow was trained with; a number above 1 always lets
        the fit narrow a pole down to the trained floor divided by it, on a
        quadrature that much finer.  The flow's proposals are the same in
        every case; in the second fit a pole the flow pinned at its floor
        starts pinned at the lowered one (:data:`FLOOR_FOLLOW`).  Measured
        (TRAINING.md (xxii), (xxiii)): the second fit is run on none of 100
        exact lattice spectra and on 10% of held-out prior draws, where it
        changes neither error nor coverage; on exact line spectra it is run
        on 4 in 10 and lowers the error on those by 18% on average, at four
        to five times the fitting time.

        Whenever a tenth or more of the weight is on poles no wider than
        :data:`FLOOR_WITHIN` trained floors, the window intervals span both
        readings of those poles -- as fitted, and as sharp lines at their
        positions -- and the band table is not applied: the data do not fix
        the shape of a line that narrow, and the weight of a window with
        such a line near its edge depends on it.

        *Zero-width lines.*  A Lorentzian of any width has tails, and at
        error bars near 1e-5 the data see them: a sharp line then cannot
        be fitted with one, half the samples are rejected, and the tails
        are most of the error.  So when the narrow poles are flagged and
        the fit at the trained floor reaches the data for fewer than
        :data:`PEAKS_FIT_BELOW` of the samples -- the data themselves ask
        for something narrower -- the poles the flow pinned at its floor
        are fitted as zero-width lines instead (delta functions: a position
        and a weight; ``gamma == 0`` in the reported poles), with the other
        poles free to narrow to the lowered floor; a pole the fit then
        narrows below the trained floor is tried as a line too.  If at least
        :data:`LINES_VIABLE` of the flow's proposals settle on the data that
        way, the rest are started again from one that did and that fit is
        the report; otherwise the lowered floor is fitted as before.  The
        same is done whenever ``discrete`` is set.  Window intervals of a
        report with lines are never narrower than the relative error bar of
        the data.  Measured (TRAINING.md (xxxi)) on exact line spectra at
        beta = 8, error bars 1e-5: W1 0.105 -> 0.043 against MaxEnt's 0.068.
    positive
        Whether the samples that fit are fitted once more in a form that
        cannot go negative, and those reported: ``False``, ``True`` or
        "auto" (where the report flags narrow features).  Default:
        :data:`POSITIVE_FIT`, ``False``.  A sample of the first fit is a set
        of poles with complex residues and can dip below zero between two
        peaks.  For the positive fit a sample with dips larger than
        :data:`POSITIVE_PENALTY` is first fitted again with that tolerance;
        each sample is then written as the squared modulus of a sum of
        poles (:mod:`poleflow.models.amplitude`), which is positive
        whatever its coordinates, starting from the positive spectrum
        nearest to it, and fitted to its own redraw of the data in those
        coordinates.  Where that fit does not reach the data the sample of
        the fit with the tolerance is kept (dips of at most
        :data:`POSITIVE_LARGEST_DIP` of the weight).  The curve, the band,
        the samples and the means of the report are then those of the
        positive samples.  The flags, the warnings and the intervals stay
        those of the first fit, and every interval is widened to span the
        positive samples as well (``second_fit`` and ``first_fit`` in each
        row hold the two): no interval is narrower than without the
        positive fit.  The positive samples alone are too close to one
        another; their 90% intervals held the truth 0.67 to 0.85 of the
        time on ACT100.  When fewer than :data:`POSITIVE_VIABLE` of the
        samples reach the data in the positive form the first fit is
        reported as it is, and the summary says so.  Not done with a
        ``count_model``.  Use it for spectra of a few lines or narrow
        peaks: there the error of the mean spectrum was 0.5 to 0.9 of
        that of the first fit.  A broad peak narrower than the data
        resolve is drawn as a few sharp ones (error 1.1 to 1.4 times),
        see :data:`POSITIVE_FIT`.
    firm
        Whether every sample is fitted a second time, held more firmly to
        its proposal (:data:`FIRM_TETHERS` in place of ``lam``), and
        reported from that fit where it reaches the data: ``True``,
        ``False`` or "auto" (default, :data:`FIRM_FIT`: where the report
        does not flag narrow features).  A sample of the first fit moves
        away from its proposal to follow the noise of its redraw of the
        data; on broad spectra the mean of the samples is closer to the
        truth when they move less.  The curve, the band, the samples and
        the means are then those of the second fit, and every interval
        spans both fits (``second_fit`` and ``first_fit`` in each row), so
        none is narrower than without it.  When fewer than
        :data:`FIRM_VIABLE` of the samples reach the data at the firmer
        tether the first fit is reported as it is.  Not made with the
        positive fit, with a lowered width floor, with zero-width lines
        or with a ``count_model``.  It costs one more
        fit, about as long as the first.
    discrete
        State that the spectrum is a set of discrete lines (an atom, a
        molecule, a finite cluster).  Poles the flow pins at its width
        floor are then fitted as zero-width lines whenever narrow lines are
        flagged (see ``floor_factor``), whether or not the data could tell
        a line from a narrow peak; the other samples are fitted as always.
        The window intervals span both readings of every pole that is not
        a fitted line -- as
        fitted, and as one sharp line somewhere within one half-width of
        its centre (drawn uniformly, :data:`DISCRETE_DRAWS` times per
        sample) -- and the band table is not applied.  In the second
        reading a pole that straddles a window edge puts all of its weight
        on one side; that reading is not checked against the data, so its
        interval is cut to the range the data alone allow when that range
        is computed (``bounds``).  Without this statement a spectrum of
        many close lines is indistinguishable from a continuous one in the
        data, the prior favours the continuous one, and the intervals are
        too narrow for the lines, with nothing to flag.  Measured
        (TRAINING.md (xxx)) on exact line spectra the report does not
        flag: the stated 50% / 90% intervals hold 0.34 / 0.62 without the
        statement and 0.67 / 0.95 with it (0.29 / 0.61 and 0.70 / 0.94 at
        settings not used to choose the reading), at 2.6 times the width;
        the 50% interval is conservative.  On a continuous spectrum the
        statement is wrong and costs intervals ten times wider than
        needed.  The band of :math:`A(\omega)` is not changed.
    resolved, edges
        ``resolved`` (default) adds the table the report leads with: the
        weight in windows whose edges are as soft as the resolution of
        these data (:mod:`poleflow.resolution`), with the range the data
        alone allow and the posterior interval.  ``edges`` are the edge
        frequencies of those windows, ascending; by default they are placed
        so that every window holds :data:`poleflow.resolution.CELLS_PER_WINDOW`
        resolvable cells.  The weight of such a window does not depend on
        which side of an edge a line falls, so the table needs no statement
        about lines: measured (TRAINING.md (xxxix)) its intervals hold on
        bands of 4 to 512 lines as they do on continuous spectra, where the
        intervals of the sharp windows hold 0.35 / 0.75.
    max_births
        A sample that cannot reach the data is given up to this many extra
        poles, one at a time, each placed where a sample that does fit has
        one, and refitted (the refinement itself never changes a sample's
        pole count).  Measured on held-out truths: the share of samples that
        fit rises from 0.68 to 0.88 at noise 3e-5 and to 1.00 above 3e-4.
    """
    from .models.flow import LoweredFloor, add_pole, refine_samples

    if resolved and edges is not None:              # before the fit, not after it
        from .resolution import check_edges
        edges = check_edges(edges)
    g = generator or torch.Generator().manual_seed(0)
    G = torch.as_tensor(G, dtype=torch.float32).reshape(1, -1)
    x = torch.as_tensor(x, dtype=torch.float32).reshape(-1)
    sigma = torch.as_tensor(sigma, dtype=torch.float32).reshape(1, -1)
    xf = x if x_fit is None else torch.as_tensor(x_fit, dtype=torch.float32).reshape(-1)
    Gf = G if G_fit is None else torch.as_tensor(G_fit, dtype=torch.float32).reshape(1, -1)
    sf = sigma if sigma_fit is None else torch.as_tensor(sigma_fit, dtype=torch.float32).reshape(1, -1)
    L = xf.numel()
    rel_stat = float((sigma / G.abs().amax()).median())           # as measured, before any floor
    if sigma_floor:
        fl = float(sigma_floor) * float(G.abs().amax())
        sigma, sf = torch.sqrt(sigma ** 2 + fl ** 2), torch.sqrt(sf ** 2 + fl ** 2)
    W = torch.eye(L) if inv_sqrt_R is None else torch.as_tensor(inv_sqrt_R, dtype=torch.float32)
    S = int(n_samples)
    fwd0 = PoleGreens(SpectralQuadrature.for_beta(float(beta), gamma_min=flow.coords.gamma_min))

    def chi2_with(fwd, ps):
        d = (fwd(ps, xf) - Gf) / sf
        d = d @ W.T.to(d.dtype)
        return (d * d).mean(-1)

    z, norm = flow.sample_coords(G, x, beta, sigma=sigma, n_samples=S, generator=g,
                                 inv_sqrt_R=W, x_fit=xf, G_fit=Gf, sigma_fit=sf)
    raw = flow.coords.decode(z, norm=norm, nu_max=flow.nu_max(beta))
    c_raw = chi2_with(fwd0, raw)
    spread = math.sqrt(2.0 / L) if chi2_spread is None else float(chi2_spread)
    band_edge = chi2_target * (1.0 + accept_sigma * spread)
    # each sample's own redraw of the data: a bootstrap of the bins when there are bins,
    # a draw from the noise model otherwise
    if bins is not None:
        bins = torch.as_tensor(bins, dtype=torch.float32)
        idx = torch.randint(bins.shape[0], (S, bins.shape[0]), generator=g)
        target = bins[idx].mean(1)
    else:
        xi = torch.randn(S, L, generator=g)
        target = Gf + sf * (xi @ torch.linalg.inv(W).T)
    # a raw sample that already fits the measured data is a posterior draw as it stands
    fits_raw = c_raw <= chi2_target * (1.0 + 2.0 * spread)

    def fit(model, z_start, lines=None, tether=None):
        """The fit stage in the coordinates of ``model``: the flow, or a LoweredFloor on it.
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
                                       getattr(ps, k)) for k in ("eps", "gamma", "a", "b")))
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
                             for k in ("eps", "gamma", "a", "b")))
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
            for k in ("eps", "gamma", "a", "b"):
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
        for _ in range(int(LINE_ROUNDS)):
            more = (ps.gamma > 0) & (ps.gamma <= FLOOR_WITHIN * gmin_trained) & (ps.a != 0)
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
            for k in ("eps", "gamma", "a", "b"):
                getattr(ps, k)[rows] = getattr(ps2, k)[better]
            zc[rows, :, :4] = u2[better]
            c2[rows] = c_new[better]
            lines[rows] = ln_new[rows]

        def settled(p, c):
            """Fits the data, with no pole left that is narrower than the trained floor yet not a line."""
            return (c <= band_edge) & ~((p.gamma > 0) & (p.gamma <= FLOOR_WITHIN * gmin_trained)
                                        & (p.a != 0)).any(-1)
        good = settled(ps, c2)
        info = {"fraction": float(good.float().mean()), "restarted": torch.zeros(S, dtype=torch.bool)}
        # a sample the fit left elsewhere starts again from one that settled (its poles and which
        # of them are lines) and is fitted to its own redraw of the data
        bad = ~good
        if info["fraction"] >= LINES_VIABLE and bool(bad.any()):
            src = torch.nonzero(good).flatten()
            src = src[torch.randint(src.numel(), (int(bad.sum()),), generator=g)]
            ps2, _, u2 = refine_samples(model, zc[src], nrm[bad], beta, xf, target[bad], sig[bad], W, lam_,
                                        lm_iters=60, return_coords=True, lines=lines[src])
            c_new = chi2_with(fwd, ps2)
            took = settled(ps2, c_new)
            rows = torch.nonzero(bad).flatten()[took]
            for k in ("eps", "gamma", "a", "b"):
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
        if auto and share >= FLOOR_TRIGGER:
            flagged, factor = True, FLOOR_FACTOR
            floor_diag = {"weight_at_trained_width_floor": share,
                          "accepted_fraction_trained_floor": frac_trained,
                          "chi2_median_trained_floor": float(c2.median())}
    else:
        factor = float(floor_factor)
    if factor != 1.0:
        low = LoweredFloor(flow, factor)
        z_low = low.recode(z, follow_within=FLOOR_WITHIN if FLOOR_FOLLOW else None)
        if flagged and LINE_FIT and (discrete or frac_peaks < PEAKS_FIT_BELOW):
            # the samples put weight on poles at the model's minimum width, and either the user
            # states that the spectrum is a set of lines or peaks of that width do not reach the
            # data.  A Lorentzian of any width has tails, and at small error bars a sharp line
            # cannot be fitted with one: fit the same proposals, against the same redraws, with
            # the poles the flow pinned at its floor as zero-width lines (the other poles may
            # narrow to the lowered floor)
            ok1 = c2 <= band_edge
            wide = PoleSet(*(getattr(ps, k)[ok1].double() for k in ("eps", "gamma", "a", "b")))
            pinned = (raw.gamma <= FLOOR_WITHIN * gmin_trained) & (raw.a != 0)
            ps_l, c2_l, born_l, info = fit(low, z_low, lines=pinned)
            ok_l = info["settled"]
            line_diag = {"accepted_fraction_as_lines": info["fraction"],
                         "samples_restarted": int((info["restarted"] & ok_l).sum()),
                         "samples_fitting_at_trained_floor": int(ok1.sum())}
            kept_raw = kept_raw & ~ok_l
            if info["fraction"] >= LINES_VIABLE:
                ps, c2, n_born, usable = ps_l, c2_l, born_l, ok_l
            else:                           # lines do not reach the data: the lowered floor, as before,
                ps, c2, n_born = fit(low, z_low)        # and the line fit for the samples it settled
                line_diag["accepted_fraction_lowered_floor"] = float((c2 <= band_edge).float().mean())
                pick = ok_l.unsqueeze(-1)
                ps = PoleSet(*(torch.where(pick, getattr(ps_l, k), getattr(ps, k).double())
                               for k in ("eps", "gamma", "a", "b")))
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
        factor != 1.0 or floor_diag.get("weight_at_trained_width_floor", 0.0) >= FLOOR_TRIGGER
        or weight_at_width_floor(ps.a[acc], ps.gamma[acc], gmin_trained) >= FLOOR_TRIGGER)
    wanted = POSITIVE_FIT if positive is None else positive
    if isinstance(wanted, str):
        if wanted != "auto":
            raise ValueError(f"positive={wanted!r}; expected True, False or 'auto'")
        # where the data favour narrow features (the flag of the report: a tenth of the weight
        # on poles no wider than the trained floor), and nowhere else
        wanted = narrow_flag
        pos_diag["positive_auto"] = bool(wanted)
    if wanted and bool(acc.any()) and count_model is None:
        from .models.amplitude import PositiveForm
        from .models.flow import negative_weight

        base = flow if factor == 1.0 else low
        fwd_fit = fwd0 if factor == 1.0 else PoleGreens(
            SpectralQuadrature.for_beta(float(beta), gamma_min=gmin_fit))
        rows = torch.nonzero(acc).flatten()
        n_rows = rows.numel()
        fitted = PoleSet(*(getattr(ps, k)[rows].double() for k in ("eps", "gamma", "a", "b")))
        share = lambda p: negative_weight(p) / p.a.sum(-1)
        narrow = lambda p: ((p.gamma > 0) & (p.gamma <= FLOOR_WITHIN * gmin_trained) & (p.a != 0)).any(-1)
        # 1. the samples with dips larger than the tolerance, once more as they are with it
        start = PoleSet(*(getattr(fitted, k).clone() for k in ("eps", "gamma", "a", "b")))
        todo = torch.nonzero(share(fitted) > POSITIVE_PENALTY).flatten()
        if todo.numel():
            part = fitted[todo]
            is_ln = (part.gamma == 0) & (part.a != 0)
            z_fit = base.coords.encode({k: getattr(part, k) for k in ("eps", "gamma", "a", "b")}).double()
            ps_t, _ = refine_samples(base, z_fit, norm[rows][todo].double(), beta, xf, target[rows][todo],
                                     sf.expand(todo.numel(), -1), W, lam, lm_iters=int(POSITIVE_ITERS),
                                     lines=is_ln if bool(is_ln.any()) else None,
                                     negative_tolerance=float(POSITIVE_PENALTY))
            for k in ("eps", "gamma", "a", "b"):
                getattr(start, k)[todo] = getattr(ps_t, k)
        c_s, dips = chi2_with(fwd_fit, start), share(start)
        # 2. each sample in the amplitude form, from the positive spectrum nearest to it on its
        #    own poles, fitted to its own redraw of the data
        form = PositiveForm(base, tail=POSITIVE_TAIL)
        z_pos, ln = form.start(start)
        ps_p, _ = refine_samples(form, z_pos, norm[rows].double(), beta, xf, target[rows],
                                 sf.expand(n_rows, -1), W, lam, lm_iters=int(POSITIVE_ITERS),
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
        back = ~ok & (c_s <= band_edge) & (dips <= POSITIVE_LARGEST_DIP)
        if usable is not None:
            back = back & ~narrow(start)
        for k in ("eps", "gamma", "a", "b"):
            getattr(ps_p, k)[back] = getattr(start, k)[back]
        c_p = torch.where(back, c_s.to(c_p.dtype), c_p)
        ok = ok | back
        pos_diag.update(positive_fit=False, positive_accepted=float(ok.float().mean()),
                        positive_exact=float(exact.float().mean()), positive_tail=int(POSITIVE_TAIL),
                        positive_chi2_over_target=chi2_q)
        if pos_diag["positive_accepted"] >= POSITIVE_VIABLE:
            pos_diag["positive_fit"] = True
            # the samples of the first fit stay what the flags, the warnings and the intervals
            # are made from; these are the samples of the curve, the means and the report
            held = PoleSet(*(getattr(ps_p, k)[ok].double() for k in ("eps", "gamma", "a", "b")))
            held_c2 = c_p[ok]
    # a second, firmer fit: the samples held closer to their proposals (TRAINING.md (li), (liii))
    firm_diag = {}
    want_firm = FIRM_FIT if firm is None else firm
    if isinstance(want_firm, str):
        if want_firm != "auto":
            raise ValueError(f"firm={want_firm!r}; expected True, False or 'auto'")
        want_firm = not narrow_flag
    tethers = sorted(float(v) for v in FIRM_TETHERS if float(v) > lam)
    if (want_firm and held is None and factor == 1.0 and usable is None and count_model is None
            and bool(acc.any()) and tethers):
        ps_f = PoleSet(*(getattr(ps, k).clone() for k in ("eps", "gamma", "a", "b")))
        c_f, level = c2.clone(), torch.full((S,), float(lam))
        for t in tethers:                           # a firmer fit that reaches the data replaces a looser one
            p_t, c_t, _ = fit(flow, z, tether=t)
            took = (c_t <= band_edge) & acc
            for k in ("eps", "gamma", "a", "b"):
                getattr(ps_f, k)[took] = getattr(p_t, k)[took].to(getattr(ps_f, k).dtype)
            c_f[took] = c_t[took].to(c_f.dtype)
            level[took] = t
        share = float((level[acc] > lam).float().mean())
        firm_diag.update(firm_fit=False, firm_share=share, firm_tethers=tethers,
                         firm_tether_median=float(level[acc].median()))
        if share >= FIRM_VIABLE:
            firm_diag["firm_fit"] = True
            held = PoleSet(*(getattr(ps_f, k)[acc].double() for k in ("eps", "gamma", "a", "b")))
            held_c2 = c_f[acc]
    warnings = []
    no_fit = not bool(acc.any())
    if no_fit:
        warnings.append("NO sample fits the data within noise; the band below is the unfitted "
                        "ensemble and should not be used. Either the data are outside what this "
                        "checkpoint can represent, or their error bars are too small (see any "
                        "warning about the bins below).")
        acc = torch.ones_like(acc)
    warnings.extend(str(v) for v in notes)
    if bins is not None:
        from .data.real import bin_statistics
        bin_stats = bin_statistics(bins)
        if bin_stats["n_bins"] >= 16 and bin_stats["heavy_share"] >= HEAVY_BINS_SHARE:
            warnings.append(
                f"the bins are far from Gaussian: at {bin_stats['heavy_share']:.0%} of the time slices "
                f"a few bins carry the variance (a single bin up to "
                f"{bin_stats['largest_bin_share']:.0%} of it). Error bars taken from such bins are "
                "unreliable and tend to be too small, and so are the intervals of this report. On DQMC "
                "runs like this, continued from 25 to 200 bins, the stated 90% intervals held the exact "
                "weight 0.59 to 0.98 of the time in the first table and 0.55 to 0.95 with sharp edges; "
                "the range from the data alone held it in every window. "
                f"This run has {bin_stats['n_bins']}; more bins, or longer ones, are the remedy.")
        elif bin_stats["n_bins"] < 16:
            warnings.append(f"{bin_stats['n_bins']} bins are too few to check whether the bins are near "
                            "enough to Gaussian for their error bars to hold (16 are needed)."
                            + (" With fewer than 8 the misfit a sample may have is set loosely: samples "
                               "that fit several times worse than the exact G(tau) are accepted, and "
                               "the intervals are wider than more bins would give."
                               if bin_stats["n_bins"] < 8 else ""))
    else:
        bin_stats = None
    frac = float(acc.float().mean())
    if 0.0 < frac < 0.5:
        warnings.append(f"only {frac:.0%} of samples could be brought onto the data; the rest "
                        "were rejected. The data sit at the edge of the training prior.")
    sel = PoleSet(*(getattr(ps, k)[acc] for k in ("eps", "gamma", "a", "b")))
    n_pres = (sel.a != 0).sum(-1)
    chi2_sel = c2[acc]
    count_diag = {}
    if count_model is not None:
        from .models.count import resample_by_count
        p_n = count_model.probs(G, x, beta, sigma=sigma)[0]
        before = float(n_pres.float().mean())
        take, count_diag = resample_by_count(p_n, n_pres, generator=g, floor=count_floor)
        sel = PoleSet(*(getattr(sel, k)[take] for k in ("eps", "gamma", "a", "b")))
        n_pres, chi2_sel = n_pres[take], chi2_sel[take]
        count_diag.update(count_mean_before=before, count_mean_after=float(n_pres.float().mean()))
        if count_diag["count_mass_covered"] < 0.5:
            warnings.append(f"the samples contain pole counts holding only "
                            f"{count_diag['count_mass_covered']:.0%} of the count posterior; "
                            "draw more samples.")
        elif count_diag["count_ess"] < 8:
            warnings.append(f"only {count_diag['count_ess']:.0f} effective samples after matching "
                            "the pole-count posterior; draw more samples.")
    if float(n_pres.float().median()) >= flow.P:
        warnings.append(f"the accepted samples use all {flow.P} pole slots; the spectrum may need "
                        "more structure than the model can place.")
    is_line = sel.gamma == 0
    on_lines = float(((sel.a.double() * is_line).sum(-1) / sel.a.double().sum(-1).clamp_min(1e-300)).median())
    at_floor = weight_at_width_floor(torch.where(is_line, torch.zeros_like(sel.a), sel.a), sel.gamma, gmin_fit)
    # what the data resolve (poleflow.resolution): the windows the report leads with, and the
    # scale against which a feature at the model's minimum width is read
    reso = None
    if resolved:
        from .resolution import data_resolution

        reso = data_resolution(xf, beta, sf[0], W, norm=float(G[0, 0] + G[0, -1]))
    pinned_w = torch.where(sel.gamma <= FLOOR_WITHIN * gmin_trained, sel.a, torch.zeros_like(sel.a)).double()
    where = ""
    if reso is not None and float(pinned_w.sum()) > 0:
        pos = (sel.eps.double().abs() / float(beta)).flatten().numpy()
        order = np.argsort(pos)
        cw = np.cumsum(pinned_w.flatten().numpy()[order])
        e0 = float(pos[order][np.searchsorted(cw, 0.5 * cw[-1])])
        where = (f" Half of that weight is within |omega| = {e0:.2g}, where the data resolve "
                 f"{float(reso.width(e0)):.2g}.")
    undetermined = ("a line, a narrow Gaussian and a narrow peak with Lorentzian tails fit these data "
                    "alike")
    narrower = ("a feature narrower than the model draws, or narrower than the data resolve at its "
                "frequency, is drawn that way. Its position and weight are usable; its width and shape "
                f"are not determined by the data ({undetermined}), and MaxEnt would draw it broader."
                + where)
    if factor != 1.0:
        a64 = sel.a.double()
        floor_diag["weight_below_trained_width_floor"] = float(
            ((a64 * (sel.gamma.double() < gmin_trained)).sum(-1) / a64.sum(-1).clamp_min(1e-300)).median())
        if bool(is_line.any()):
            n1 = line_diag["samples_fitting_at_trained_floor"]
            msg = (f"{floor_diag['weight_at_trained_width_floor']:.0%} of the spectral weight sat on poles at "
                   f"the model's minimum width ({gmin_trained / float(beta):.3g} at this beta)")
            if n1 < PEAKS_FIT_BELOW * S:
                msg += (f", and peaks of that width fit the data for {n1} of {S} samples only: the data ask "
                        "for narrower features, so those poles were fitted as zero-width lines "
                        f"({line_diag['accepted_fraction_as_lines']:.0%} of the samples fit the data that way).")
            else:
                msg += (". The spectrum was stated to be discrete, so those poles were fitted as zero-width "
                        f"lines ({line_diag['accepted_fraction_as_lines']:.0%} of the samples fit the data "
                        f"that way); peaks of the minimum width fit as well ({n1} of {S} samples), so the "
                        "data alone would not tell a line from a narrow peak here.")
            msg += (" The flow was trained on nothing that narrow: the positions and weights of those lines "
                    "are set by the fit to the data.")
            if line_diag.get("samples_mixed"):
                msg += (f" With the minimum width divided by {factor:g} instead, "
                        f"{line_diag['accepted_fraction_lowered_floor']:.0%} of the samples fit; a sample "
                        "is reported with lines where that settled and with narrow peaks otherwise.")
            warnings.append(msg)
        elif floor_diag.get("weight_at_trained_width_floor") is not None:
            warnings.append(f"{floor_diag['weight_at_trained_width_floor']:.0%} of the spectral weight sat "
                            f"on poles at the model's minimum width, so the samples were fitted again "
                            f"with that minimum divided by {factor:g} ({gmin_fit / float(beta):.3g} at "
                            "this beta). The flow was trained on nothing that narrow: those features are "
                            "placed by the fit to the data, not by the learned prior, and their shape "
                            f"is not determined: {undetermined}." + where)
        if at_floor >= FLOOR_TRIGGER:
            warnings.append(f"{at_floor:.0%} of the spectral weight still sits at the lowered minimum "
                            f"width ({gmin_fit / float(beta):.3g} at this beta): " + narrower)
    elif at_floor >= FLOOR_TRIGGER:
        warnings.append(f"{at_floor:.0%} of the spectral weight sits on poles at the model's minimum "
                        f"width ({gmin_fit / float(beta):.3g} at this beta): " + narrower
                        + " floor_factor='auto' fits again with a lower minimum.")
    # narrow lines: a tenth or more of the weight on poles no wider than the trained floor.  The
    # data do not fix the shape of such a line, and the weight of a window with one near its edge
    # depends on it, so the window intervals below span both readings: as fitted, and as sharp lines
    narrow_share = weight_at_width_floor(sel.a, sel.gamma, gmin_trained)
    line_shape = (narrow_share >= FLOOR_TRIGGER
                  or floor_diag.get("weight_at_trained_width_floor", 0.0) >= FLOOR_TRIGGER)
    if line_shape and not discrete:
        warnings.append("if this system is an atom, a molecule or a finite cluster, its spectrum is a set of "
                        "lines: state it (--discrete on the command line, discrete=True in Python). The "
                        "intervals are then taken over lines. On exactly diagonalised line spectra the 90% "
                        "intervals with sharp edges then held the exact weight 0.92 to 0.98 of the time, "
                        "against 0.67 to 0.92 without the statement.")
    recipe = getattr(flow, "meta", {}).get("recipe", {}) or {}
    if rel_stat < 1e-4 and not sigma_floor:
        warnings.append(f"statistical error bars are {rel_stat:.0e} relative. Systematic errors "
                        "(the Trotter error of DQMC, of order dtau^2) are usually larger than "
                        "that and are not in the error bars; consider sigma_floor.")
    rel = float((sigma / G.abs().amax()).median())
    lo_n, hi_n = recipe.get("noise_lo", 3e-5), recipe.get("noise_hi", 3e-2)
    if not lo_n * 0.5 <= rel <= hi_n * 2.0:
        warnings.append(f"relative error bar {rel:.1e} is outside the range this checkpoint was "
                        f"trained on ({lo_n:g} to {hi_n:g}).")
    betas = recipe.get("beta_choices") or [8.0]
    if not min(betas) * 0.45 <= float(beta) <= max(betas) * 2.2:
        warnings.append(f"beta = {beta:g} is outside the range this checkpoint was trained on "
                        f"({min(betas):g} to {max(betas):g}).")
    # the time grid: the flow reads one token per slice and has seen grids up to max_ntau slices
    n_tau, max_ntau = int(G.shape[-1]), recipe.get("max_ntau")
    dtaus = recipe.get("dtau_choices")
    if max_ntau and n_tau > max_ntau:
        warnings.append(f"{n_tau} time slices is more than this checkpoint was trained on (up to "
                        f"{max_ntau}); results on longer grids are not covered by the tests against "
                        "exact answers.")
    elif dtaus and n_tau > 1:
        dtau = float(beta) / (n_tau - 1)
        if not min(dtaus) * 0.95 <= dtau <= max(dtaus) * 1.05:
            warnings.append(f"dtau = {dtau:.3g} is outside the range this checkpoint was trained on "
                            f"({min(dtaus):g} to {max(dtaus):g}).")

    omega = np.linspace(-8.0, 8.0, 801) if omega is None else np.asarray(omega, float)
    nu = torch.tensor(omega * beta, dtype=torch.float64)
    p64 = PoleSet(*(getattr(sel, k).double() for k in ("eps", "gamma", "a", "b")))
    from .models.flow import negative_weight

    shown = p64 if held is None else held
    dip = (negative_weight(shown) / shown.a.sum(-1).clamp_min(1e-300)).numpy()
    pos_diag["negative_weight"] = {"median": float(np.median(dip)), "q90": float(np.quantile(dip, 0.9)),
                                   "largest": float(dip.max()),
                                   "samples_without": float((dip <= NOWHERE_NEGATIVE).mean())}
    A = (shown.spectral(nu) * beta).numpy()                # everything but the zero-width lines
    A_lines = (line_density(shown.eps, shown.gamma, shown.a, nu) * beta).numpy().mean(0)
    table = (getattr(flow, "meta", {}).get("band_calibration") if isinstance(band_calibration, str)
             else band_calibration)
    # the table is fitted and tested on draws of the prior, where the samples are over-dispersed;
    # on line spectra they are not (TRAINING.md (xxii)), so it is withheld when lines are flagged
    table_all = table
    withheld = bool(table) and (factor != 1.0 or line_shape or bool(discrete))
    if withheld:
        table = None
    lev = band_levels(table, rel_stat, float(beta))
    n_sel = int(sel.a.shape[0])
    lev_first = (band_levels(table_all.get("resolved") if isinstance(table_all, dict) else None,
                             rel_stat, float(beta))[0.9] if resolved else 0.0)
    if max(lev[0.9], lev_first) * (n_sel + 1) > n_sel - 1:
        which = "window intervals" if lev[0.9] * (n_sel + 1) > n_sel - 1 else "intervals of the first table"
        warnings.append(f"only {n_sel} samples to form the intervals from: the 90% {which} "
                        "are the range of the samples and hold less than that. Draw more samples.")
    q = np.quantile(A, [0.05, 0.16, 0.25, 0.5, 0.75, 0.84, 0.95], axis=0)
    if held is not None:
        # the band spans the samples of the first fit as well, and is not below zero
        q1 = np.quantile((p64.spectral(nu) * beta).numpy(), [0.05, 0.16, 0.25, 0.5, 0.75, 0.84, 0.95], axis=0)
        q[:3], q[4:] = np.maximum(np.minimum(q[:3], q1[:3]), 0.0), np.maximum(q[4:], q1[4:])
    cell = np.gradient(omega) if omega.size > 1 else np.ones_like(omega)
    cell[[0, -1]] *= 0.5 if omega.size > 1 else 1.0        # trapezoid cells, as line_density uses
    band = dict(zip(("q05", "q16", "q25", "q50", "q75", "q84", "q95"), q), mean=A.mean(0) + A_lines,
                lines=A_lines * cell)

    win = []
    problem = (_DataAlone(Gf[0], xf, beta, sf[0], W, box_sigma=box_sigma, norm=float(G[0, 0] + G[0, -1]))
               if bounds and (windows or resolved) else None)
    # samples made of lines can agree on a window's weight exactly (no line in it: zero), but
    # weight below the error bar of the data is invisible to them: no interval is narrower
    pad = rel_stat if bool(is_line.any()) else 0.0

    def spanning(row, w, levels):
        """The row with the mean of the samples of the second fit (their weights ``w``) and
        intervals that span them and the samples of the first fit: no interval is narrower than
        without the second fit, so it holds the truth at least as often."""
        (lo9, hi9), (lo5, hi5) = central_interval(w, levels[0.9]), central_interval(w, levels[0.5])
        first = (row["q05"], row["q25"], row["q75"], row["q95"])
        row.update(mean=float(w.mean()), second_fit=(lo9, lo5, hi5, hi9), first_fit=first)
        if "as_fitted" in row:                      # the reading without the statement spans both fits too
            row["as_fitted"] = (min(row["as_fitted"][0], lo9), max(row["as_fitted"][1], hi9))
        row.update(q05=min(lo9, first[0]), q25=min(lo5, first[1]), q75=max(hi5, first[2]),
                   q95=max(hi9, first[3]))
        return row

    def close(row, bnd, name):
        """Cut a stated interval to the possible range and set it beside what the data alone allow.

        A weight is not negative, and it is not outside what the data alone allow.  The samples
        can say otherwise: a pole with an asymmetric residue dips below zero in its tail, and
        the sharp-line readings were not fitted.  The exact weight is in that range (in every
        one of 1539 sharp windows judged), so the cut cannot remove it."""
        if pad:
            row.update(q05=row["q05"] - pad, q95=row["q95"] + pad, q25=row["q25"] - pad,
                       q75=row["q75"] + pad)
        cut_lo, cut_hi, outside = 0.0, float("inf"), False
        if bnd is not None and bnd["feasible"]:
            # a posterior interval that leaves the bracket altogether contradicts the data
            # (a weight the samples put below zero, by the tails of asymmetric poles, reads as zero;
            # the range itself is good to RANGE_TOLERANCE)
            outside = (max(row["q95"], 0.0) < bnd["lo"] - RANGE_TOLERANCE
                       or row["q05"] > bnd["hi"] + RANGE_TOLERANCE)
            cut_lo, cut_hi = max(bnd["lo"], 0.0), bnd["hi"]
        if outside:
            cut_lo, cut_hi = 0.0, float("inf")
        row.update({k: float(min(max(row[k], cut_lo), cut_hi)) for k in ("q05", "q25", "q75", "q95")})
        if "mean" in row:                       # the mean of the samples, read the same way: not below zero
            row["mean"] = float(max(row["mean"], 0.0))
        if bnd is not None and bnd["feasible"]:
            width = max(bnd["hi"] - bnd["lo"], 1e-12)
            row.update(lo=bnd["lo"], hi=bnd["hi"],
                       share=float((row["q95"] - row["q05"]) / width))
            if outside:
                warnings.append(f"the posterior weight in {name} lies outside "
                                "what the data allow; do not use this window.")
        else:
            row.update(lo=float("nan"), hi=float("nan"), share=float("nan"))
        return row

    def unsolved_warnings(bnds, n_rows, what):
        unsolved = sum(b is not None and not b["feasible"] for b in bnds)
        none = sum(b is not None and b.get("no_spectrum", False) for b in bnds)
        if none:
            warnings.append(f"no non-negative spectrum fits these data within {problem.box_sigma:.2g} error bars "
                            f"({none} of {n_rows} {what}): the error bars are too small for the "
                            "data (few bins, or bins far from Gaussian), or this is not a fermionic "
                            "single-particle G. The intervals of this report rest on those error bars.")
        if unsolved - none > 0:
            warnings.append(f"the range the data alone allow could not be computed for {unsolved - none} "
                            f"of {n_rows} {what} (the linear program did not finish); "
                            "the posterior intervals of those windows are not checked against it.")

    if windows:
        # exact window weights of each sample from the pole CDF
        eps, gam, a, b = (getattr(p64, k) for k in ("eps", "gamma", "a", "b"))

        def weights(p, lo_w, hi_w, sharp=False):
            """Share of each sample's weight in [lo_w, hi_w); with ``sharp``, a pole no wider than
            the trained floor is read as a line at its position (a zero-width line is one anyway)."""
            line = p.gamma == 0
            step = (line | (p.gamma <= FLOOR_WITHIN * gmin_trained)) if sharp else line
            gs = torch.where(line, torch.ones_like(p.gamma), p.gamma)

            def cdf(w):
                if math.isinf(w):
                    return torch.zeros(p.eps.shape[0], dtype=torch.float64) if w < 0 else p.a.sum(-1)
                u = w * beta - p.eps
                absorptive = torch.where(step, (u > 0).to(p.a.dtype), torch.atan(u / gs) / math.pi + 0.5)
                disp = torch.where(line, torch.zeros_like(u), torch.log(u * u + gs * gs))
                return (p.a * absorptive - p.b * disp / (2.0 * math.pi)).sum(-1)
            return ((cdf(hi_w) - cdf(lo_w)) / p.a.sum(-1)).numpy()

        # when the reported samples hold fitted lines, the fit at the trained floor is the other
        # reading of the same features, where it reaches the data for at least half the samples
        other = wide if (wide is not None and bool(is_line.any()) and not discrete
                         and 2 * wide.eps.shape[0] >= S) else None

        if discrete:
            # every pole as one sharp line, uniformly within one half-width of its centre: all
            # of its weight on one side of a window edge in any one draw.  Chosen on the exact
            # line spectra of five settings against wider and heavier-tailed placements and
            # against two or three lines per pole, scored on six others (TRAINING.md (xxx))
            t = 2.0 * torch.rand((DISCRETE_DRAWS,) + tuple(eps.shape), generator=g, dtype=torch.float64) - 1.0
            pos = eps + gam * t                                    # (draws, samples, poles)

            def cdf_lines(w):
                if math.isinf(w):
                    one = torch.zeros(eps.shape[0], dtype=torch.float64) if w < 0 else a.sum(-1)
                    return one.expand(DISCRETE_DRAWS, -1)
                u = w * beta - eps
                disp = torch.where(gam == 0, torch.zeros_like(u), torch.log(u * u + gam * gam))
                return (a * (w * beta > pos).to(a.dtype) - b * disp / (2.0 * math.pi)).sum(-1)

        tot = a.sum(-1)
        pf = ([{"window": (float(lo_w), float(hi_w)),
                **problem.range((problem.om >= lo_w) & (problem.om < hi_w))} for lo_w, hi_w in windows]
              if problem is not None else [None] * len(windows))
        for (lo_w, hi_w), bnd in zip(windows, pf):
            wgt = weights(p64, lo_w, hi_w)
            (q05, q95), (q25, q75) = central_interval(wgt, lev[0.9]), central_interval(wgt, lev[0.5])
            row = {"window": (float(lo_w), float(hi_w)), "mean": float(wgt.mean()),
                   "q05": q05, "q95": q95, "q25": q25, "q75": q75}
            if line_shape:
                ws = weights(p64, lo_w, hi_w, sharp=True)
                (s05, s95), (s25, s75) = central_interval(ws, lev[0.9]), central_interval(ws, lev[0.5])
                row.update(as_fitted=(q05, q95), sharp_lines=(s05, s95), q05=min(q05, s05),
                           q95=max(q95, s95), q25=min(q25, s25), q75=max(q75, s75))
                if other is not None:
                    wo = weights(other, lo_w, hi_w)
                    (o05, o95), (o25, o75) = central_interval(wo, lev[0.9]), central_interval(wo, lev[0.5])
                    row.update(minimum_width_peaks=(o05, o95), q05=min(row["q05"], o05),
                               q95=max(row["q95"], o95), q25=min(row["q25"], o25), q75=max(row["q75"], o75))
            if discrete:
                wd = ((cdf_lines(hi_w) - cdf_lines(lo_w)) / tot).reshape(-1).numpy()
                (d05, d95), (d25, d75) = central_interval(wd, lev[0.9]), central_interval(wd, lev[0.5])
                if bnd is not None and bnd["feasible"]:        # the line placements were not fitted
                    d05, d25, d75, d95 = (min(max(v, bnd["lo"]), bnd["hi"]) for v in (d05, d25, d75, d95))
                row.update(as_fitted=(q05, q95), discrete_lines=(d05, d95), q05=min(row["q05"], d05),
                           q95=max(row["q95"], d95), q25=min(row["q25"], d25), q75=max(row["q75"], d75))
            if held is not None:
                row = spanning(row, weights(held, lo_w, hi_w), lev)
            win.append(close(row, bnd, f"[{lo_w:g}, {hi_w:g})"))
        unsolved_warnings(pf, len(win), "windows with sharp edges")

    # windows whose edges are as soft as the resolution of these data: their weights do not
    # depend on which side of an edge a line falls, so the data alone fix them for any spectrum
    res_rows, lev_r, rtable = [], None, None
    if resolved:
        rwin = reso.windows(edges)
        wr = reso.weights_of_poles(p64.eps / beta, p64.gamma / beta, p64.a, p64.b, rwin)
        wr_pos = (reso.weights_of_poles(held.eps / beta, held.gamma / beta, held.a, held.b, rwin)
                  if held is not None else None)
        rtable = (table_all or {}).get("resolved") if isinstance(table_all, dict) else None
        lev_r = band_levels(rtable, rel_stat, float(beta))
        inner = [hi for _, hi in rwin[:-1]]
        wid = dict(zip(inner, (float(v) for v in reso.width(inner))))
        bnds = []
        for k, (lo_w, hi_w) in enumerate(rwin):
            (q05, q95), (q25, q75) = central_interval(wr[:, k], lev_r[0.9]), central_interval(wr[:, k], lev_r[0.5])
            row = {"window": (float(lo_w), float(hi_w)),
                   "edge_widths": (wid.get(lo_w, float("nan")), wid.get(hi_w, float("nan"))),
                   "mean": float(wr[:, k].mean()), "q05": q05, "q95": q95, "q25": q25, "q75": q75}
            if wr_pos is not None:
                row = spanning(row, wr_pos[:, k], lev_r)
            bnd = ({"window": row["window"], **problem.range(reso.window(problem.om, lo_w, hi_w))}
                   if problem is not None else None)
            bnds.append(bnd)
            res_rows.append(close(row, bnd, f"the resolution-matched window {_window_name(lo_w, hi_w)}"))
        unsolved_warnings(bnds, len(res_rows), "resolution-matched windows")

    name = getattr(flow, "meta", {}).get("recipe", {}).get("name") if isinstance(
        getattr(flow, "meta", {}).get("recipe", None), dict) else None
    prior = ("the training prior of this checkpoint"
             + (f" ({name})" if name else "")
             + ": mixtures of pole features, smooth bands and exactly solvable models; "
               "positive, normalised, causal spectra with widths above the resolution floor")
    return PosteriorReport(
        poles=(PoleSet(sel.eps / beta, sel.gamma / beta, sel.a, sel.b) if held is None
               else PoleSet(held.eps / beta, held.gamma / beta, held.a, held.b)), omega=omega, band=band,
        chi2=(chi2_sel if held is None else held_c2).numpy(), chi2_target=float(chi2_target), n_samples=S,
        n_accepted=int(acc.sum()) if held is None else int(held.a.shape[0]),
        n_kept_raw=int((acc & kept_raw).sum()) if held is None else 0, windows=win,
        resolved=res_rows, resolution=reso,
        warnings=warnings, prior=prior,
        diagnostics={"accepted_fraction": 0.0 if no_fit else frac, "no_sample_fits": no_fit,
                     "bins": bin_stats, "raw_chi2_median": float(c_raw.median()),
                     "samples_given_a_pole": int((n_born[acc] > 0).sum()),
                     "samples_restarted": line_diag.get("samples_restarted", 0),
                     "n_poles_median": float(n_pres.float().median()),
                     "weight_at_width_floor": at_floor, "floor_factor": factor,
                     "floor_follow": bool(FLOOR_FOLLOW and factor != 1.0), **floor_diag,
                     "line_fit": bool(is_line.any()), "weight_on_lines": on_lines, **line_diag,
                     "window_interval_floor": rel_stat if bool(is_line.any()) else 0.0,
                     "relative_error_bar": rel_stat, "sigma_floor": sigma_floor,
                     "bootstrap_redraw": bins is not None, "band_calibrated": bool(table),
                     "band_table_withheld": withheld, "line_shape_readings": bool(line_shape),
                     "discrete_reading": bool(discrete),
                     "weight_on_narrow_poles": narrow_share,
                     "band_levels": lev, "resolved_band_levels": lev_r,
                     "resolved_band_calibrated": bool(rtable), "first_fit_accepted": int(acc.sum()),
                     **pos_diag, **firm_diag, **count_diag})


def check_measured(mg) -> None:
    """Raises ``ValueError`` when the bins cannot carry a report: fewer than :data:`MIN_BINS`, or
    time slices lost to rounding (:attr:`MeasuredGreens.rounded_slices`) that leave fewer than
    three, or fewer than a quarter of them, to fit."""
    if mg.n_bins < MIN_BINS:
        raise ValueError(f"{mg.n_bins} bins are too few for error bars: at least {MIN_BINS} are needed, "
                         "and 16 for the report to check them. Cut the run into more bins.")
    lost, left = int(mg.rounded_slices.numel()), int(mg.statistical_slices.numel())
    if lost and left < max(3.0, 0.25 * mg.n_independent):
        raise ValueError(f"only {left} of the {mg.n_independent} time slices can be fitted: at {lost} of "
                         "them more than half of the bins hold one and the same value. The bins were "
                         "written with too few digits; write them with more.")


def continue_measured(flow, mg, min_eigenvalue: float = 1e-10, cov_method: str = "structured",
                      **kw) -> PosteriorReport:
    r""":func:`continue_posterior` for measured bins.

    ``mg`` is a :class:`poleflow.data.real.MeasuredGreens` (bins of
    :math:`G(\tau)` as read by ``poleflow.data``).  The covariance of the bin
    mean is estimated from the bins (``cov_method``, eigenvalues of the
    correlation floored at ``min_eigenvalue``), slices pinned by a symmetry
    (zero variance) are left out of the fit, and the samples are redrawn
    against bootstrap resamples of the bins.  The misfit a sample may have and
    the box of the range from the data alone are those of a covariance
    estimated from this many bins (:meth:`MeasuredGreens.calibration`).
    Further keyword arguments go to :func:`continue_posterior`.
    """
    check_measured(mg)
    cov = mg.covariance(min_eigenvalue, method=cov_method)
    cal = mg.calibration(min_eigenvalue, method=cov_method)
    sl, n = cov["slices"], mg.n_bins
    sigma_enc = mg.sigma_encoder / math.sqrt(n)
    rounded = mg.rounded_slices
    if rounded.numel():
        kw["notes"] = list(kw.get("notes", ())) + [
            f"at {rounded.numel()} of the {mg.n_independent} time slices more than half of the bins hold "
            "one and the same value: the bins were written with too few digits for the size of G there. "
            "These slices are left out of the fit, so the report knows less than the run measured. "
            "Write the bins with more digits."]
        # their scatter is that of the last digit, not of the measurement: what the model is shown
        # as their error bar, and what counts as the error bar of the run, is taken from the
        # slices that are fitted
        x64 = mg.x.double().numpy()
        log_s = np.interp(x64[rounded.numpy()], x64[sl.numpy()],
                          np.log((cov["sigma"].double() / math.sqrt(n)).numpy()))
        sigma_enc = sigma_enc.clone()
        sigma_enc[rounded] = torch.as_tensor(np.exp(log_s), dtype=sigma_enc.dtype)
    kw.setdefault("chi2_target", cal["chi2_target"])
    kw.setdefault("chi2_spread", cal["chi2_spread"])
    kw.setdefault("box_sigma", max(cal["box_sigma"] or 0.0, box_half_width(int(sl.numel()))))
    return continue_posterior(flow, mg.mean, mg.x, mg.beta, sigma_enc,
                              cov["inv_sqrt_R"], bins=mg.bins[:, sl],
                              x_fit=mg.x[sl], G_fit=mg.mean[sl], sigma_fit=cov["sigma"] / math.sqrt(n), **kw)
