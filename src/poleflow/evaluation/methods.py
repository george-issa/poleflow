r"""MaxEnt on the synthetic test data of :mod:`.cases`, for the judges.

Every judge runs the report and MaxEnt on the same noisy :math:`G(\tau)` and
scores both against the exact spectrum with its own code.
"""

from __future__ import annotations

import contextlib
import io
import time
from dataclasses import dataclass

import numpy as np

from .cases import Instance

__all__ = ["Output", "MaxEnt", "make_method"]


@dataclass
class Output:
    """A spectrum on a frequency grid, in physical units."""

    method: str
    omega: np.ndarray
    A: np.ndarray
    internal_chi2: float = float("nan")
    runtime: float = float("nan")


def _ana_cont_maxent(tau, G, beta, stdev=None, cov=None, omega=None):
    """Bare ana_cont MaxEnt call with the package's standard settings."""
    import poleflow._vendor.ana_cont.continuation as cont
    omega = np.linspace(-15.0, 15.0, 1001) if omega is None else omega
    model = np.ones_like(omega)
    model /= np.trapezoid(model, omega)
    problem = cont.AnalyticContinuationProblem(
        im_axis=tau, re_axis=omega, im_data=G, kernel_mode="time_fermionic", beta=beta)
    kw = dict(method="maxent_svd", alpha_determination="chi2kink", optimizer="newton",
              model=model, interactive=False, alpha_start=1e12, alpha_end=1e-2,
              preblur=False, blur_width=0.5)
    if cov is not None:
        kw["cov"] = cov
    else:
        kw["stdev"] = stdev
    with contextlib.redirect_stdout(io.StringIO()):
        sol, _ = problem.solve(**kw)
    return omega, np.asarray(sol.A_opt, float), float(sol.chi2)


class MaxEnt:
    """Maximum entropy (vendored ana_cont, flat default model, chi2-kink alpha).

    It is given the *exact* noise model the data were drawn with (full
    covariance sigma_i R_ij sigma_j), the same information the report has.
    Measured data go through :func:`poleflow.benchmark.run_maxent`.
    """

    name = "maxent"

    def synthetic(self, inst: Instance) -> Output:
        tr = inst.truth
        tau = (tr.x * tr.beta).double().numpy()
        G = inst.G[0].double().numpy()
        s = inst.sigma[0].double().numpy()
        cov = s[:, None] * inst.R.double().numpy() * s[None, :]
        t0 = time.perf_counter()
        omega, A, chi2 = _ana_cont_maxent(tau, G, tr.beta, cov=cov)
        return Output(self.name, omega=omega, A=A, internal_chi2=chi2,
                      runtime=time.perf_counter() - t0)


def make_method(spec: str):
    """``make_method("maxent")``: the only comparator that runs on synthetic data here."""
    if spec == "maxent":
        return MaxEnt()
    raise ValueError(f"unknown method {spec!r}")
